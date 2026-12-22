"""Select checks and verify GitHub Actions results for the tested commit."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import run

HOST_ONLY = {
    "tests/versions.rs",
    "tests/branches.rs",
    "tests/histories.rs",
    "tests/support/orders.rs",
    "examples/host.rs",
    "examples/tables.rs",
    "tools/test_validation.py",
}
MODEL_ONLY = {"examples/kernels/queries.cu", "tools/build_ptx.py", "tools/lint/clang-tidy.yaml"}
LINT_ONLY = {
    ".github/actionlint.yaml",
    "tools/lint/deny.toml",
    "tools/lint/ruff.toml",
    "tools/lint/shellcheckrc",
    "tools/lint/taplo.toml",
    "tools/lint/yamllint.yaml",
}


def changed_paths(base, head):
    if not re.fullmatch(r"[a-fA-F0-9]{40}", base) or base == "0" * 40:
        return []
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, head, "--"],
        capture_output=True,
        check=False,
    )
    if diff.returncode:
        print("::warning::Cannot compare commits. Selecting all hosted checks.")
        return []
    return [os.fsdecode(p) for p in diff.stdout.split(b"\0") if p]


def select(paths):
    if not paths:
        return True, True
    host = model = False
    for path in paths:
        if path in LINT_ONLY:
            continue
        if path in HOST_ONLY:
            host = True
        elif path in MODEL_ONLY or path.startswith("tests/model/"):
            model = True
        else:
            return True, True
    return host, model


def summary(lines):
    text = "\n".join(lines)
    print(text)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as file:
        print(text, file=file)


def plan():
    event = os.environ["GITHUB_EVENT_NAME"]
    sha = os.environ["GITHUB_SHA"]
    paths = []
    if event == "push":
        paths = changed_paths(os.environ.get("BASE_SHA", ""), sha)
    elif event != "workflow_dispatch":
        raise SystemExit(f"Unexpected CI event {event}")
    host, model = select(paths)
    hardware = event == "workflow_dispatch" and os.environ["GPU_RUNNER"] != "none"
    jobs = {"host": host, "model": model, "hardware": hardware}
    plan_path = Path("reports/plan.json")
    plan_path.parent.mkdir(exist_ok=True)
    selected = ["lint", *(name for name, enabled in jobs.items() if enabled)]
    run.write_json(plan_path, {"sha": sha, "event": event, "changed": len(paths), "jobs": selected})
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as file:
        for name, enabled in jobs.items():
            print(f"{name}={json.dumps(enabled)}", file=file)
    summary(["## Paths", "", f"Commit `{sha}`", "", "Selected " + ", ".join(selected)])


def verify(needs):
    outputs = needs["paths"]["outputs"]
    lines = ["## CI results", "", "| Job | Expected | Result |", "| --- | --- | --- |"]
    failed = []
    for name in ("paths", "lint", "host", "model", "hardware"):
        required = "true" if name in {"paths", "lint"} else outputs.get(name)
        expected = {"true": "success", "false": "skipped"}.get(required, "unknown")
        actual = needs[name]["result"]
        lines.append(f"| {name} | {expected} | {actual} |")
        if expected != actual:
            failed.append(name)
    summary(lines)
    if failed:
        raise SystemExit("Unexpected job results for " + ", ".join(failed))


def verify_reports(directory, sha, digest):
    expected = {
        "lint": "lint",
        "model/lint-model": "lint-model",
        "model/model": "model",
        **{f"{lane}-{rust}": lane for lane in ("cpu", "windows") for rust in ("1.88.0", "stable")},
    }
    for artifact, lane in expected.items():
        path = directory / f"strata-check-{artifact}" / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["git_revision"] != sha or report["source_sha256"] != digest:
            raise ValueError(f"{path} belongs to a different revision")
        if (
            report["lane"] != lane
            or report["outcome"] != "passed"
            or not report["checks"]
            or any(row["status"] != "passed" for row in report["checks"])
        ):
            raise ValueError(f"incomplete validation in {path}")
        platform = "Windows" if lane == "windows" else "Linux"
        if not report["os"].startswith(platform + "-"):
            raise ValueError(f"wrong platform in {path}")
        if lane == "model" and report["device"]["backend"] != "model":
            raise ValueError(f"wrong CUDA backend in {path}")
        if artifact.endswith("-1.88.0") and not report["rustc"].startswith("rustc 1.88.0 "):
            raise ValueError(f"wrong minimum Rust version in {path}")
    return list(expected)


def full():
    sha = os.environ["GITHUB_SHA"]
    digest = run.source_revision()
    reports = verify_reports(Path("reports"), sha, digest)
    summary(
        ["## Full", "", f"Commit `{sha}`", f"Source `{digest}`", "", *[f"- {r}" for r in reports]]
    )


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "plan":
        plan()
    elif command == "verify":
        verify(json.loads(os.environ["CI_NEEDS"]))
    elif command == "full":
        full()
    else:
        raise SystemExit("expected plan, verify or full")
