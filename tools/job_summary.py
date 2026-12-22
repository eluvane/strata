"""Show the hardware outcome separately from a successful CI invocation."""

import json
import os
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
state = report["outcome"]
lines = [
    f"## Hardware validation — {state}",
    "",
    f"Real device checks passed: {report['hardware_pass']}",
    "",
    f"Source digest `{report['source_sha256']}`",
    "",
]
for row in report["checks"]:
    lines.append(f"- {row['name']} — {row['status']}")
text = "\n".join(lines)
print(text)
if "GITHUB_STEP_SUMMARY" in os.environ:
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
        print(text, file=file)
if not report["hardware_pass"]:
    raise SystemExit("Requested NVIDIA checks did not pass. See report.json for the reason.")
