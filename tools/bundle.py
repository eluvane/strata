"""Assemble the source ZIP or a platform-specific validation kit without publishing it."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

from portable import BINARIES
from run import (
    CARGO_JSON,
    CONSUMER,
    CUDA,
    ROOT,
    cargo_executables,
    optional_output,
    source_files,
    source_revision,
    write_json,
)

# Official PSF embeddable distribution, downloaded separately by the packager.
# https://www.python.org/downloads/release/python-3153/
PYTHON_SHA256 = "7a81e95e5d28752c0a22b3eb6511738ce22749c78d58785bcd41678477b1be50"


def cargo_build(target):
    binaries = {}
    base = ["--locked", "--release", "--target", target, *CUDA, CARGO_JSON]
    for cmd in [
        ["cargo", "build", *base, "--examples"],
        ["cargo", "test", *base, "--no-run", "--tests"],
        ["cargo", "build", *base, *CONSUMER],
    ]:
        output = subprocess.check_output(cmd, encoding="utf-8")
        for name, path in cargo_executables(output).items():
            if name in BINARIES:
                binaries[name] = path
    if set(binaries) != BINARIES:
        raise ValueError(f"missing targets {BINARIES - set(binaries)}")
    return binaries


def notices(root, target, zig):
    dest = root / "notices"
    info = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--all-features",
                "--filter-platform",
                target,
            ]
        )
    )
    for pkg in info["packages"]:
        if not pkg["source"]:
            continue
        folder = dest / (pkg["name"] + "-" + pkg["version"])
        folder.mkdir(parents=True, exist_ok=True)
        for path in Path(pkg["manifest_path"]).parent.iterdir():
            if path.is_file() and path.name.upper().startswith(
                ("LICENSE", "COPYING", "COPYRIGHT", "NOTICE")
            ):
                shutil.copyfile(path, folder / path.name)
    rust = (
        Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
        / "share/doc/rust"
    )
    if (rust / "COPYRIGHT-library.html").exists():
        shutil.copyfile(rust / "COPYRIGHT-library.html", dest / "COPYRIGHT-library.html")
    if (rust / "licenses").exists():
        shutil.copytree(rust / "licenses", dest / "licenses")
    if zig:
        for name, src in [
            ("Zig-LICENSE", "LICENSE"),
            ("mingw-COPYING", "lib/libc/mingw/COPYING"),
            ("libunwind-LICENSE.txt", "lib/libunwind/LICENSE.TXT"),
        ]:
            shutil.copyfile(zig / src, dest / name)


def kit(root, target, python_embed, zig):
    revision = source_revision(root)
    if revision != source_revision():
        raise ValueError("packaged sources differ from the build inputs")
    windows = "-windows-" in target
    if not windows and "linux" not in target:
        raise ValueError("use a Windows or Linux x64 target")
    dest = root / "bin"
    dest.mkdir()
    hashes = {}
    for name, path in cargo_build(target).items():
        filename = name + (".exe" if windows else "")
        data = path.read_bytes()
        if not data.startswith(b"MZ" if windows else b"\x7fELF"):
            raise ValueError(f"unexpected executable format in {filename}")
        (dest / filename).write_bytes(data)
        (dest / filename).chmod(0o755)
        hashes[filename] = hashlib.sha256(data).hexdigest()
    manifest = {
        "target": target,
        "platform": "win32" if windows else "linux",
        "binaries": hashes,
        "source_sha256": revision,
        "rustc": optional_output("rustc", "-Vv"),
        "cargo": optional_output("cargo", "-V"),
    }
    if python_embed:
        if not windows or hashlib.sha256(python_embed.read_bytes()).hexdigest() != PYTHON_SHA256:
            raise ValueError("expected the official Python 3.15.3 Windows x64 embeddable ZIP")
        with zipfile.ZipFile(python_embed) as z:
            z.extractall(root / "runtime")
        # Enable only the bundled scripts, no site-packages or user path.
        with (root / "runtime/python315._pth").open("ab") as pth:
            pth.write(b"\r\n..\\tools\r\n")
        manifest["embedded_python"] = "3.15.3"
        manifest["python_zip_sha256"] = PYTHON_SHA256
    if zig:
        manifest["zig"] = optional_output(str(zig / "zig"), "version")
    notices(root, target, zig)
    if revision != source_revision():
        raise ValueError("sources changed while building")
    write_json(dest / "bundle.json", manifest)


def pack(root, output):
    # Stable paths, permissions and timestamps for reproducible source archives.
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            archive_name = path.relative_to(root.parent).as_posix()
            header = zipfile.ZipInfo(archive_name, date_time=(2026, 12, 22, 0, 0, 0))
            header.create_system = 3
            mode = (
                0o755
                if path.suffix == ".sh" or path.parent.name == "bin" and path.suffix != ".json"
                else 0o644
            )
            header.external_attr = (stat.S_IFREG | mode) << 16
            z.writestr(
                header, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP verification failed")
    print(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu", "x86_64-unknown-linux-gnu"],
    )
    parser.add_argument("--python-embed", type=Path, help="optional python-3.15.3-embed-amd64.zip")
    parser.add_argument("--zig", type=Path, help="Zig root, when used as the Windows cross-linker")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    python_embed = args.python_embed.resolve() if args.python_embed else None
    zig = args.zig.resolve() if args.zig else None
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(prefix="vram-bundle-") as folder:
        root = Path(folder) / "vram-mvcc"
        for path in (*source_files(ROOT), ROOT / ".gitignore", ROOT / ".gitattributes"):
            dest = root / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        if args.target:
            kit(root, args.target, python_embed, zig)
        pack(root, output)


if __name__ == "__main__":
    main()
