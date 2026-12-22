"""Verify packaged binaries and archive local run results."""

import ctypes
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

BINARIES = {
    "cuda-tests",
    "versions-tests",
    "branches-tests",
    "histories-tests",
    "unit-tests",
    "mvcc-consumer",
    "lab",
    "cuda",
    "share",
    "host",
    "tables",
}


def wine_version():
    if os.name == "nt":
        try:
            version = ctypes.CDLL("ntdll").wine_get_version
            version.restype = ctypes.c_char_p
            return version().decode()
        except (OSError, AttributeError):
            return None
    return None


def verify(root, revision):
    directory = root / "bin"
    manifest = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    extension = ".exe" if os.name == "nt" else ""
    if manifest["platform"] != sys.platform:
        raise ValueError(f"wrong platform for {manifest['target']}")
    if manifest["source_sha256"] != revision:
        raise ValueError("the sources changed since compilation. Rebuild before measuring.")
    if set(manifest["binaries"]) != {name + extension for name in BINARIES}:
        raise ValueError("wrong binary inventory")
    for name, expected in manifest["binaries"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"binary checksum mismatch for {name}")
    return manifest


def archive(out: Path):
    target = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file() and not path.is_symlink():
                z.write(path, path.relative_to(out.parent))
    return target
