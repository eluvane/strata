"""Run one validation lane. Use lint for static checks and lint-model for the Linux C fixture."""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import analyze
import portable
import telemetry

ROOT = Path(__file__).resolve().parents[1]
LINT = Path("tools/lint")
CONSUMER = ["--manifest-path", "tests/consumer/Cargo.toml"]
CUDA = ["--features", "cuda"]
CARGO_JSON = "--message-format=json-render-diagnostics"
EXE = ".exe" if os.name == "nt" else ""


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def optional_output(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cargo_executables(output):
    binaries = {}
    for line in output.splitlines():
        obj = json.loads(line)
        if obj.get("reason") != "compiler-artifact" or not obj.get("executable"):
            continue
        name = obj["target"]["name"]
        if obj["profile"]["test"]:
            name = ("unit" if name == "vram_mvcc" else name) + "-tests"
        path = Path(obj["executable"])
        if name in binaries and binaries[name] != path:
            raise ValueError(f"multiple Cargo executables for {name}")
        binaries[name] = path
    return binaries


def lint_tool(name):
    executable = shutil.which(name)
    if executable:
        return executable
    directory = ROOT / "target" / "lint-tools"
    if sys.platform == "linux":
        directory /= "bin"
    return directory / (name + EXE)


def source_files(root):
    for name in ("Cargo.toml", "Cargo.lock", "LICENSE", ".clippy.toml", LINT / "shellcheckrc"):
        yield root / name
    extensions = {".rs", ".toml", ".lock", ".cu", ".ptx", ".c", ".sh", ".py", ".yml", ".yaml"}
    for folder in ("src", "tests", "examples", "tools", ".github"):
        for directory, subdirs, files in os.walk(root / folder):
            subdirs[:] = [d for d in subdirs if d not in {"target", "__pycache__", ".ruff_cache"}]
            for name in files:
                path = Path(directory) / name
                if path.suffix in extensions:
                    yield path


def source_revision(root=ROOT):
    """Hash the build and validation inputs with portable paths and line endings."""
    digest = hashlib.sha256()
    for path in sorted(source_files(root), key=lambda x: x.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def individual_tests(output):
    return [
        {"name": name, "status": {"ok": "passed", "ignored": "skipped", "FAILED": "failed"}[result]}
        for name, result in re.findall(
            r"^test (.+?) \.\.\. (ok|ignored|FAILED)\b", output, re.MULTILINE
        )
    ]


def verify_demo(output, pages, page_bytes, probe):
    analyze.read_device(output, probe["backend"], probe)
    lines = output.splitlines()
    verified = [analyze.decode(s) for s in lines if s.startswith("VERIFIED\t")]
    expected = {
        "pages": pages,
        "page_bytes": page_bytes,
        "changed": pages // 2,
        "shared": pages - 1,
        "words_checked": pages * page_bytes // 2,
        "launches": 2,
    }
    if verified != [expected]:
        raise ValueError("incomplete kernel verification")
    stages = [
        ("before_context", 0, 0, 0),
        ("context", 0, 0, 0),
        ("jit_and_scratch", 0, 0, 0),
        ("initial_unmapped_view", pages, 1, 0),
        ("initial", pages, 1, 1),
        ("committed", pages + 1, 2, 1),
        ("both_pinned", pages + 1, 2, 2),
        ("new_only", pages, 1, 1),
        ("released", 0, 0, 0),
    ]
    checkpoints = [line.split("\t", 2) for line in lines if line.startswith("POINT\t")]
    if [point[1] for point in checkpoints] != [stage[0] for stage in stages]:
        raise ValueError("missing, duplicate or out-of-order demo checkpoints")
    for (_, _, raw), (name, live_pages, snapshots, views) in zip(checkpoints, stages, strict=True):
        row = analyze.decode("data\t" + raw)
        mappings = live_pages + pages * views
        counters = {
            "live_pages": live_pages,
            "data_bytes": live_pages * page_bytes,
            "snapshots": snapshots,
            "views": views,
            "mappings": mappings,
            "mapped_bytes": mappings * page_bytes,
            "reserved_bytes": mappings * page_bytes,
            "d2d_bytes": 0,
            "cleanup_errors": 0,
        }
        for field, value in counters.items():
            if row.get(field) != value:
                raise ValueError(f"{name} {field} expected {value}, observed {row.get(field)}")
    return expected


def benchmark_log(cmd, env, timeout, log):
    """Preserve completed samples even if a later call fails or is interrupted."""
    lines = []
    with (
        log.open("w", encoding="utf-8") as file,
        subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc,
    ):
        watchdog = threading.Timer(timeout, proc.kill)
        watchdog.start()
        previous = None
        try:
            for line in proc.stdout:
                file.write(line)
                file.flush()
                lines.append(line)
                if line.startswith("SAMPLE\t"):
                    row = analyze.decode(line)
                    case = (row["page_bytes"], row["order"], row["percent"])
                    if case != previous:
                        print(
                            f"  benchmark - {case[0]} bytes/page, {case[1]}, {case[2]}%", flush=True
                        )
                        previous = case
            code = proc.wait()
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
    return code, "".join(lines)


class Run:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        if any(self.out.iterdir()):
            raise ValueError(
                f"choose an empty output directory to preserve previous runs ({self.out})"
            )
        self.env = dict(
            os.environ, CARGO_TERM_COLOR="never", MVCC_REPRO_DIR=str(self.out / "repro")
        )
        self.env.pop("MVCC_CHECKPOINT_ACK", None)
        self.env.pop("MVCC_HISTORY_REPLAY", None)
        self.report = {
            "schema": 1,
            "lane": args.lane,
            "started_utc": utc(),
            "outcome": "running",
            "source_sha256": source_revision(),
            "git_revision": optional_output("git", "rev-parse", "HEAD")
            if (ROOT / ".git").exists()
            else None,
            "os": platform.platform(),
            "architecture": platform.machine(),
            "rustc": None if args.prebuilt else optional_output("rustc", "-Vv"),
            "cargo": None if args.prebuilt else optional_output("cargo", "-V"),
            "wine": portable.wine_version(),
            "python": platform.python_version(),
            "device": None,
            "driver_package": None,
            "hardware_pass": False,
            "checks": [],
        }
        self.save()

    def save(self):
        write_json(self.out / "report.json", self.report)

    def record(self, name, status, **data):
        item = {"name": name, "status": status, **data}
        self.report["checks"].append(item)
        self.save()
        details = (
            data.get("reason", "")
            if status != "skipped" or name == "probe" or "exit_code" in data
            else ""
        )
        print(f"{status:8} {name} {details}", flush=True)
        return item

    def execute(self, name, cmd, *, allow_skip=False, sampler=None, env=None, timeout=3600):
        cmd = [str(x) for x in cmd]
        start = time.monotonic()
        effective = env if env is not None else self.env
        diagnostics = ""
        try:
            if name == "benchmark":
                code, output = benchmark_log(cmd, effective, timeout, self.out / "benchmark.log")
            elif sampler is not None:
                code, output, raw, stats = telemetry.demo(cmd, effective, sampler)
                write_json(self.out / f"{name}-telemetry.json", raw)
                write_json(self.out / f"{name}-memory.json", stats)
            else:
                result = subprocess.run(
                    cmd,
                    check=False,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    env=effective,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE if CARGO_JSON in cmd else subprocess.STDOUT,
                )
                code, output = result.returncode, result.stdout
                diagnostics = result.stderr or ""
        except (OSError, subprocess.SubprocessError) as e:
            code, output = -1, str(e)
        elapsed = round(time.monotonic() - start, 4)
        path = self.out / f"{name}.log"
        log = output + diagnostics
        path.write_text(log, encoding="utf-8")
        status = "passed" if code == 0 else "skipped" if allow_skip and code == 77 else "failed"
        info = {
            "command": cmd,
            "exit_code": code,
            "elapsed_s": elapsed,
            "log": path.name,
            "tests": individual_tests(output),
        }
        if status != "passed":
            info["reason"] = (log.rstrip().splitlines() or ["unknown error"])[-1]
        item = self.record(name, status, **info)
        if status == "failed":
            print(log[-3000:], file=sys.stderr)
        return item, output

    def cargo(self, name, action, *options):
        return self.execute(name, ["cargo", action, "--locked", *options])

    def consumer(self, cuda=False):
        suffix = "cuda" if cuda else "host"
        if self.args.prebuilt:
            self.execute(
                "external-" + suffix,
                [ROOT / "bin" / ("mvcc-consumer" + EXE), *(["--cuda"] if cuda else [])],
            )
            return
        options = [*CONSUMER, "--release"]
        if cuda:
            options.extend([*CUDA, "--", "--cuda"])
        self.cargo("external-" + suffix, "run", *options)

    def cpu(self):
        if self.args.lane == "windows" and (sys.platform != "win32" or self.report["wine"]):
            raise ValueError("native Windows lane requires a Windows runner")
        if self.args.lane == "windows":
            self.cargo("windows-native-build", "build", "--all-features", "--all-targets")
        self.cargo("host-tests", "test")
        self.cargo("feature-tests", "test", "--all-features")
        self.cargo("lab-tests", "test", *CUDA, "--example", "lab")
        self.cargo("host-example", "run", "--example", "host")
        self.cargo("os-transport", "run", *CUDA, "--example", "share", "--", "--transport-test")
        self.consumer()
        self.cargo("external-tests", "test", *CONSUMER)
        self.cargo("external-cuda-build", "build", *CONSUMER, *CUDA)
        step, log = self.cargo("table-sweep", "run", "--example", "tables", "--release")
        if step["status"] == "passed":
            self.report["host_tables"] = analyze.tables(log, self.out)
        self.execute(
            "report-tests", [sys.executable, "-m", "unittest", "discover", "-s", "tools", "-v"]
        )
        if self.args.lint:
            self.rust_lints()

    def rust_lints(self):
        for name, target in [("library", []), ("consumer", CONSUMER)]:
            self.execute(f"fmt-{name}", ["cargo", "fmt", *target, "--check"])
            for mode, features in [("host", "--no-default-features"), ("cuda", "--all-features")]:
                self.cargo(
                    f"clippy-{name}-{mode}",
                    "clippy",
                    *target,
                    features,
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                )
        self.env["RUSTDOCFLAGS"] = "-D warnings"
        self.cargo("rustdoc-host", "doc", "--no-default-features", "--no-deps")
        self.cargo("rustdoc", "doc", "--all-features", "--no-deps")

    def lint(self):
        self.rust_lints()
        for name, manifest in [("library", []), ("consumer", CONSUMER)]:
            for target in ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu"):
                self.cargo(
                    f"deny-{name}-{target}",
                    "deny",
                    *manifest,
                    "--config",
                    LINT / "deny.toml",
                    "--target",
                    target,
                    "check",
                    "-D",
                    "warnings",
                    "bans",
                    "licenses",
                    "sources",
                )
        ruff = ["--config", LINT / "ruff.toml", "tools"]
        self.execute("ruff", ["ruff", "check", *ruff])
        self.execute("ruff-format", ["ruff", "format", "--check", *ruff])
        taplo = lint_tool("taplo")
        inputs = sorted(path.relative_to(ROOT) for path in source_files(ROOT))
        toml = ["--config", LINT / "taplo.toml", *(p for p in inputs if p.suffix == ".toml")]
        self.execute("toml", [taplo, "lint", "--no-schema", *toml])
        self.execute("toml-format", [taplo, "fmt", "--check", *toml])
        self.execute(
            "yaml", ["yamllint", "--strict", "-c", LINT / "yamllint.yaml", ".github", LINT]
        )
        scripts = [p for p in inputs if p.suffix == ".sh"]
        self.execute("shellcheck", ["shellcheck", f"--rcfile={LINT / 'shellcheckrc'}", *scripts])
        self.execute("shfmt", ["shfmt", "-d", "-i", "2", "-ci", "-sr", *scripts])
        workflows = sorted((ROOT / ".github/workflows").glob("*.y*ml"))
        self.execute(
            "actionlint", ["actionlint", "-config-file", ".github/actionlint.yaml", *workflows]
        )
        self.execute(
            "zizmor",
            [
                lint_tool("zizmor"),
                "--offline",
                "--strict-collection",
                "--persona=pedantic",
                "--no-ignores",
                "--format=plain",
                ".github/workflows",
            ],
        )

    def lint_model(self):
        if sys.platform != "linux":
            raise ValueError("the driver model requires Linux")
        headers = os.environ.get("CUDA_INCLUDE_DIR", "/usr/local/cuda/include")
        common = [
            f"--config-file={LINT / 'clang-tidy.yaml'}",
            "tests/model/driver.c",
            "--",
            "-std=c11",
            "-O2",
            "-fPIC",
            "-isystem",
            headers,
        ]
        tidy = lint_tool("clang-tidy")
        self.execute("clang-tidy-config", [tidy, "--verify-config", *common])
        self.execute("clang-tidy", [tidy, *common])

    def cross(self):
        for target, action in [
            ("x86_64-pc-windows-msvc", "check"),
            ("x86_64-pc-windows-gnu", "build"),
        ]:
            for project, manifest in [("library", []), ("consumer", CONSUMER)]:
                self.cargo(
                    f"{target}-{project}",
                    action,
                    *manifest,
                    "--target",
                    target,
                    "--all-features",
                    "--all-targets",
                )

    def model(self):
        if sys.platform != "linux":
            raise ValueError("the driver model requires Linux")
        headers = Path(os.environ.get("CUDA_INCLUDE_DIR", "/usr/local/cuda/include"))
        self.report["model_headers"] = str(headers)
        self.report["model_compiler"] = optional_output("cc", "--version")
        with tempfile.TemporaryDirectory(prefix="mvcc-model-") as directory:
            step, _ = self.execute(
                "build-model",
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fPIC",
                    "-shared",
                    f"-I{headers}",
                    "tests/model/driver.c",
                    "-o",
                    Path(directory) / "libcuda.so.1",
                ],
            )
            if step["status"] != "passed":
                return
            old = self.env.get("LD_LIBRARY_PATH")
            self.env["LD_LIBRARY_PATH"] = directory + (":" + old if old else "")
            self.env["MVCC_TEST_MODEL"] = "1"
            self.env.pop("MVCC_MODEL_LARGE_LAYOUT", None)
            self.device("model")

    def device(self, backend):
        hardware = backend == "hardware"
        if hardware and any(k in self.env for k in ("MVCC_TEST_MODEL", "MVCC_MODEL_LARGE_LAYOUT")):
            raise ValueError("remove model variables before a hardware run")
        self.env["MVCC_EXPECT_BACKEND"] = backend
        if self.args.prebuilt:
            manifest = portable.verify(ROOT, self.report["source_sha256"])
            self.report["build"] = manifest
            self.report["rustc"] = manifest["rustc"]
            self.report["cargo"] = manifest["cargo"]
            self.record("binary-checksums", "passed")
            binaries = {name: ROOT / "bin" / (name + EXE) for name in portable.BINARIES}
            test_cmd = [binaries["cuda-tests"]]
            for name in ("unit", "versions", "branches", "histories"):
                self.execute(name + "-tests", [binaries[name + "-tests"], "--test-threads=1"])
            self.execute("os-transport", [binaries["share"], "--transport-test"])
            self.consumer()
            step, log = self.execute("table-sweep", [binaries["tables"]])
            if step["status"] == "passed":
                self.report["host_tables"] = analyze.tables(log, self.out)
        else:
            step, output = self.cargo(
                "build-examples", "build", "--release", *CUDA, "--examples", CARGO_JSON
            )
            if step["status"] != "passed":
                return
            binaries = cargo_executables(output)
            missing = {"lab", "cuda", "share"} - binaries.keys()
            if missing:
                raise ValueError(f"missing Cargo examples {sorted(missing)}")
            test_cmd = ["cargo", "test", "--locked", "--release", *CUDA, "--test", "cuda", "--"]
        lab = binaries["lab"]
        filters = ["--ignored", "--skip", "model_faults"] if hardware else ["--include-ignored"]
        probe, log = self.execute("probe", [lab, "probe"], allow_skip=hardware)
        if probe["status"] == "skipped":
            self.report["skip_reason"] = reason = probe["reason"]
            step, listed = self.execute("list-device-tests", [*test_cmd, *filters, "--list"])
            if step["status"] == "passed":
                tests = [
                    {"name": t, "status": "skipped"}
                    for t in re.findall(r"^(.+): test$", listed, re.MULTILINE)
                ]
                self.record("device-tests", "skipped", reason=reason, tests=tests)
            for name in [
                "four-page",
                "six-gib",
                "smaller",
                "experiment",
                "two-readers",
                "external-cuda",
                "benchmark",
            ]:
                self.record(name, "skipped", reason=reason)
            return
        if probe["status"] != "passed":
            return
        info = self.report["device"] = analyze.read_device(log, backend)
        device = telemetry.Device(info)
        self.report["driver_package"] = device.driver
        try:
            if not hardware:
                cleanup, _ = self.cargo(
                    "kernel-cleanup", "test", *CUDA, "--example", "lab", "--", "--ignored"
                )
                if cleanup["status"] == "passed" and not cleanup["tests"]:
                    raise ValueError("empty kernel cleanup test selection")
            extra = [] if hardware else ["--show-output"]
            tests, test_log = self.execute(
                "device-tests", [*test_cmd, *filters, "--test-threads=1", *extra]
            )
            if not hardware and tests["status"] == "passed":
                faults = [
                    analyze.decode(s) for s in test_log.splitlines() if s.startswith("FAULTS\t")
                ]
                if (
                    len(faults) != 1
                    or faults[0]["cycles"] < 1000
                    or faults[0]["resource_delta"]
                    or faults[0]["fd_delta"]
                ):
                    raise ValueError("incomplete driver fault coverage")
                self.report["injected_faults"] = faults[0]
            if tests["status"] == "passed" and not tests["tests"]:
                raise ValueError("empty device test selection")
            if hardware and any("model_faults" in t["name"] for t in tests["tests"]):
                raise ValueError("a model test ran in the hardware lane")
            self.execute("four-page", [binaries["cuda"]])
            if hardware or self.args.large_layout:
                environment = self.env.copy()
                if not hardware:
                    environment["MVCC_MODEL_LARGE_LAYOUT"] = "1"
                step, output = self.execute(
                    "six-gib",
                    [lab, "demo", "96", str(64 << 20)],
                    allow_skip=True,
                    sampler=device,
                    env=environment,
                )
                if step["status"] == "passed":
                    step["verification"] = verify_demo(output, 96, 64 << 20, info)
            # Always keep a distinct smaller control, including when the full run cannot fit.
            step, output = self.execute(
                "smaller", [lab, "demo", "8", "0"], allow_skip=hardware, sampler=device
            )
            if step["status"] == "passed":
                step["verification"] = verify_demo(output, 8, info["granularity"], info)
            experiment, output = self.execute("experiment", [lab, "experiment"])
            if experiment["status"] == "passed":
                analyze.read_device(output, backend, info)
            self.execute("two-readers", [binaries["share"]])
            self.consumer(cuda=True)
            if not self.args.no_bench:
                count = self.args.samples or (20 if hardware else 2)
                warmup = self.args.warmup or (3 if hardware else 1)
                step, output = self.execute(
                    "benchmark", [lab, "bench", count, warmup], timeout=14400
                )
                if step["status"] == "passed":
                    self.report["benchmark"] = analyze.benchmark(
                        output, self.out, backend, probe=info, samples=count, warmup=warmup
                    )
            else:
                self.record("benchmark", "skipped", reason="explicit --no-bench")
        finally:
            device.close()

    def finish(self):
        checks = self.report["checks"]
        states = {row["name"]: row["status"] for row in checks}
        if "failed" in states.values() or not checks:
            outcome = "failed"
        elif "skip_reason" in self.report:
            outcome = "skipped"
        elif "skipped" in states.values():
            outcome = "passed_with_skips"
        else:
            outcome = "passed"
        self.report["outcome"] = outcome
        self.report["finished_utc"] = utc()
        self.report["hardware_pass"] = (
            self.args.lane == "hardware"
            and outcome in ("passed", "passed_with_skips")
            and (self.report["device"] or {}).get("backend") == "hardware"
            and self.report["wine"] is None
            and all(
                states.get(k) == "passed"
                for k in [
                    "probe",
                    "device-tests",
                    "four-page",
                    "experiment",
                    "two-readers",
                    "external-cuda",
                ]
            )
            and any(states.get(k) == "passed" for k in ["six-gib", "smaller"])
        )
        self.save()
        if self.args.lane == "hardware":
            print(f"Hardware checks passed: {self.report['hardware_pass']}")
        print(f"{outcome} ({self.out / 'report.json'})")
        if self.args.archive:
            print(f"Local results saved in {portable.archive(self.out)}")
        return int(outcome == "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lane", choices=["lint", "lint-model", "cpu", "model", "windows", "cross", "hardware"]
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--prebuilt", action="store_true", help="verify the packaged binaries and run without Cargo"
    )
    parser.add_argument("--archive", action="store_true", help="also save a local ZIP of this run")
    parser.add_argument(
        "--lint", action="store_true", help="include formatting, Clippy and rustdoc"
    )
    parser.add_argument(
        "--large-layout", action="store_true", help="exercise the 6 GiB host model layout"
    )
    parser.add_argument("--samples", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument(
        "--no-bench", action="store_true", help="skip the performance suite explicitly"
    )
    args = parser.parse_args()
    if args.prebuilt and args.lane != "hardware":
        parser.error("--prebuilt is for the hardware lane")
    if args.large_layout and args.lane != "model":
        parser.error("--large-layout belongs only to the Linux model lane")
    if args.lint and args.lane not in ("cpu", "windows"):
        parser.error(
            "--lint applies to cpu and windows. Use the lint lane for static checks alone."
        )
    counts_requested = args.samples is not None or args.warmup is not None
    if (args.no_bench or counts_requested) and args.lane not in ("hardware", "model"):
        parser.error("benchmark options apply only to hardware and model")
    if args.no_bench and counts_requested:
        parser.error("--no-bench conflicts with --samples and --warmup")
    if any(n is not None and n < 1 for n in (args.samples, args.warmup)):
        parser.error("samples and warmup must be positive")
    if args.out:
        args.out = args.out.resolve()
    else:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
        args.out = ROOT / "reports" / f"{args.lane}-{sys.platform}-{stamp}"
    os.chdir(ROOT)
    run = Run(args)
    try:
        if args.lane in ("cpu", "windows"):
            run.cpu()
        elif args.lane == "lint":
            run.lint()
        elif args.lane == "lint-model":
            run.lint_model()
        elif args.lane == "cross":
            run.cross()
        elif args.lane == "model":
            run.model()
        else:
            run.device("hardware")
        if source_revision() != run.report["source_sha256"]:
            raise ValueError("source changed during the run, repeat for an attributable result")
    except Exception as error:
        (run.out / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        run.record("runner", "failed", reason=str(error), log="failure.log")
    return run.finish()


if __name__ == "__main__":
    sys.exit(main())
