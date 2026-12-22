#!/usr/bin/env bash
# The Python harness locates headers, builds the model in a temporary
# directory, verifies its marker and records each test and example.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python3 tools/run.py model "$@"
