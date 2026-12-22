"""Protocol tests use invented numbers in temporary directories, never device reports."""

import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import analyze
import ci
import run
import telemetry


def synthetic():
    lines = [
        "DEVICE\tbackend=model\tgranularity=65536",
        "OMITTED\tpage_bytes=262144\tfree=0\treason=alignment_or_capacity",
    ]
    for page in [65536, 131072]:
        for order in ["sequential", "random"]:
            for pct in [1, 10, 50, 100]:
                for strategy in analyze.STRATEGIES:
                    full = strategy.startswith("full")
                    for i in range(3):
                        row = {m: (10000 if i == 0 else i) for m in analyze.METRICS}
                        row.update(
                            page_bytes=page,
                            strategy=strategy,
                            order=order,
                            percent=pct,
                            iteration=i,
                            phase="sample" if i else "warmup",
                            pages=100,
                        )
                        copied = page * (100 if full else pct)
                        row.update(
                            d2d_bytes=copied,
                            peak_bytes=page * 100 + copied,
                            peak_mapped_bytes=page * 300 + copied,
                            h2d_bytes=16 * pct,
                            table_refs=1 if full else 100,
                            query_readback_bytes=96,
                            stream_launches=4,
                            waits=(1 if full else pct)
                            + (4 if strategy.endswith("fields") else 1) * pct
                            + 6,
                        )
                        lines.append("SAMPLE\t" + "\t".join(f"{k}={v}" for k, v in row.items()))
    return "\n".join(lines)


class Workflow(unittest.TestCase):
    def test_select_affected_jobs(self):
        self.assertEqual(ci.select(["tools/lint/deny.toml"]), (False, False))
        self.assertEqual(ci.select(["tests/model/driver.c"]), (False, True))
        self.assertEqual(ci.select(["tests/versions.rs"]), (True, False))
        for paths in ([], ["unknown"], ["src/lib.rs"], ["tests/model/run.sh", "tests/versions.rs"]):
            self.assertEqual(ci.select(paths), (True, True))

    def test_diff_includes_both_sides_of_renames_and_falls_back_on_failure(self):
        result = subprocess.CompletedProcess([], 0, stdout=b"tests/model/old\0new name\0")
        with (
            patch("ci.subprocess.run", return_value=result) as diff,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(ci.changed_paths("a" * 40, "b" * 40), ["tests/model/old", "new name"])
            self.assertIn("--no-renames", diff.call_args.args[0])
            result.returncode = 1
            self.assertEqual(ci.select(ci.changed_paths("a" * 40, "b" * 40)), (True, True))

    def test_kernel_distinguishes_planned_skips_from_missing_jobs(self):
        needs = {
            "paths": {
                "result": "success",
                "outputs": {"host": "true", "model": "false", "hardware": "false"},
            },
            "lint": {"result": "success"},
            "host": {"result": "success"},
            "model": {"result": "skipped"},
            "hardware": {"result": "skipped"},
        }
        with patch("ci.summary"):
            ci.verify(needs)
            for name in ("paths", "host", "lint"):
                with self.subTest(job=name), self.assertRaises(SystemExit):
                    ci.verify({**needs, name: {"result": "skipped", "outputs": {}}})
            needs["paths"]["outputs"]["hardware"] = "true"
            with self.assertRaisesRegex(SystemExit, "hardware"):
                ci.verify(needs)

    def test_full_requires_seven_matching_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, lane in (
                ("lint", "lint"),
                ("model/lint-model", "lint-model"),
                ("model/model", "model"),
                ("cpu-stable", "cpu"),
                ("cpu-1.88.0", "cpu"),
                ("windows-stable", "windows"),
                ("windows-1.88.0", "windows"),
            ):
                path = root / f"strata-check-{name}" / "report.json"
                path.parent.mkdir(parents=True)
                report = {
                    "git_revision": "commit",
                    "source_sha256": "digest",
                    "lane": lane,
                    "os": "Windows-x64" if lane == "windows" else "Linux-x64",
                    "rustc": "rustc 1.88.0 (build)" if name.endswith("1.88.0") else "rustc 1.100.1",
                    "outcome": "passed",
                    "device": {"backend": "model"},
                    "checks": [{"status": "passed"}],
                }
                run.write_json(path, report)
            self.assertEqual(len(ci.verify_reports(root, "commit", "digest")), 7)
            msrv = root / "strata-check-windows-1.88.0" / "report.json"
            original = json.loads(msrv.read_text(encoding="utf-8"))
            for change in (
                {"git_revision": "stale"},
                {"source_sha256": "different"},
                {"checks": [{"status": "skipped"}]},
                {"rustc": "rustc 1.100.1"},
                {"os": "Linux-x64"},
            ):
                run.write_json(msrv, {**original, **change})
                with self.subTest(change=change), self.assertRaises(ValueError):
                    ci.verify_reports(root, "commit", "digest")


class Reports(unittest.TestCase):
    def test_cargo_paths_follow_the_selected_target(self):
        def artifact(name, path, *, test=False):
            return json.dumps(
                {
                    "reason": "compiler-artifact",
                    "target": {"name": name},
                    "profile": {"test": test},
                    "executable": path,
                }
            )

        output = "\n".join(
            [
                artifact("cuda", "target/triple/examples/cuda"),
                artifact("cuda", "other-dir/tests/cuda", test=True),
                artifact("vram_mvcc", None),
                artifact("vram_mvcc", "other-dir/unit", test=True),
                '{"reason":"build-finished","success":true}',
            ]
        )
        self.assertEqual(
            run.cargo_executables(output),
            {
                "cuda": Path("target/triple/examples/cuda"),
                "cuda-tests": Path("other-dir/tests/cuda"),
                "unit-tests": Path("other-dir/unit"),
            },
        )
        with self.assertRaisesRegex(ValueError, "multiple Cargo executables"):
            run.cargo_executables(output + "\n" + artifact("cuda", "different-target/cuda"))

    def test_lint_failure_blocks_the_report_without_running_tests(self):
        def execute(cmd, **kwargs):
            if cmd[0] == "ruff" and cmd[1] == "check":
                raise FileNotFoundError("ruff")
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        with (
            tempfile.TemporaryDirectory() as temp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            lane = run.Run(Namespace(out=Path(temp), lane="lint", prebuilt=False, archive=False))
            with patch("run.subprocess.run", side_effect=execute):
                lane.lint()
            self.assertEqual(lane.finish(), 1)
            checks = lane.report["checks"]
            failures = [row["name"] for row in checks if row["status"] == "failed"]
            self.assertEqual(failures, ["ruff"])
            for row in checks:
                self.assertNotIn(row["command"][:2], [["cargo", "test"], ["cargo", "run"]])

    def test_percentiles_exclude_warmup_and_model_has_no_winners(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            result = analyze.benchmark(synthetic(), path, "model")
            self.assertEqual(result["groups"], 64)
            self.assertFalse((path / "comparisons.csv").exists())
            with (path / "percentiles.csv").open() as file:
                record = next(csv.DictReader(file))
            self.assertEqual((record["write_ns_p50"], record["write_ns_p95"]), ("1", "2"))

    def test_no_model_as_hardware_or_silent_loss_of_samples(self):
        log = synthetic()
        with tempfile.TemporaryDirectory() as temp:
            omitted = log.splitlines()[1]
            for backend, data in [
                ("model", log.replace(omitted, "")),
                ("model", log + "\n" + omitted),
                ("model", log.replace(omitted, omitted.replace("262144", "65536"))),
                ("model", log + "\nFAIL\tcleanup error"),
                ("model", log + "\nSKIP\tdevice unavailable"),
                ("hardware", log),
                ("model", log.rsplit("\n", 1)[0]),
                ("model", log.replace("d2d_bytes=65536\t", "d2d_bytes=0\t", 1)),
                ("model", log.replace("phase=warmup", "phase=sample", 1)),
                ("model", log.replace("order=random", "order=sequential")),
            ]:
                with self.assertRaises(ValueError):
                    analyze.benchmark(data, Path(temp), backend)
            for counts in ({"samples": 3}, {"warmup": 2}):
                with self.assertRaises(ValueError):
                    analyze.benchmark(log, Path(temp), "model", **counts)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_analysis_refuses_a_directory_with_old_hardware_results(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            log = path / "model.log"
            log.write_text(synthetic(), encoding="utf-8")
            output = path / "results"
            output.mkdir()
            existing = output / "comparisons.csv"
            existing.write_bytes(b"previous run")
            result = subprocess.run(
                [sys.executable, analyze.__file__, "model", log, "--out", output],
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"empty output directory", result.stderr)
            self.assertEqual(list(output.iterdir()), [existing])
            self.assertEqual(existing.read_bytes(), b"previous run")

    def test_winners_and_no_crossover_text(self):
        rows = []
        for pct in [1, 10, 50, 100]:
            record = {"page_bytes": 65536, "order": "random", "percent": pct}
            for p in (50, 95):
                record[f"winner_total_ns_p{p}"] = "paged" if pct < 50 else "full"
                record[f"winner_update_ns_p{p}"] = "full"
                for strat in ("paged", "full"):
                    record[f"{strat}_fields_over_record_p{p}"] = 1.1
                    record[f"{strat}_fresh_over_grouped_p{p}"] = 0.9
            rows.append(record)
        description = analyze.describe(rows)
        self.assertIn("no crossover observed", description)
        self.assertIn("winner changes", description)

    def test_rust_outcomes_include_ignored_and_failed(self):
        data = "test x ... ok\ntest y ... ignored, device\ntest z ... FAILED\n"
        self.assertEqual(
            [row["status"] for row in run.individual_tests(data)], ["passed", "skipped", "failed"]
        )

    def test_no_dedicated_memory_claim_from_a_model(self):
        device = telemetry.Device({"backend": "model"})
        self.assertIsNone(device.used())
        result = telemetry.summary([], device)
        self.assertEqual(result["residency"], "unknown")
        self.assertIsNone(result["sampled_peak_dedicated_device_bytes"])
        self.assertIsNone(result["context_delta"]["dedicated_device_used_bytes"])

    def test_nvml_process_sample_does_not_include_other_pids(self):
        class Fake:
            value = 1024

            def nvmlDeviceGetComputeRunningProcesses_v3(self, handle, count, rows):
                rows[0].pid, rows[0].used = 17, self.value
                rows[1].pid, rows[1].used = 77, 32
                return 0

            def nvmlShutdown(self):
                pass

        device = telemetry.Device({"backend": "model"})
        device.method = "NVML test"
        device.name = "test"
        device.nv = Fake()
        self.assertEqual(device.process_used(17), 1024)
        self.assertIsNone(device.process_used(45))
        device.nv.value = 2**64 - 1
        self.assertIsNone(device.process_used(17))
        device.close()

    def test_current_process_has_system_memory_readings(self):
        import os
        import sys

        if sys.platform == "win32":
            memory = telemetry.windows_memory
        elif sys.platform == "linux":
            memory = telemetry.linux_memory
        else:
            self.skipTest("no supported OS telemetry")
        rss, peak, used = memory(os.getpid())
        self.assertGreater(rss, 0)
        self.assertGreaterEqual(peak, rss)
        self.assertGreater(used, 0)

    def test_wrong_demo_backend_rejected(self):
        with self.assertRaises(ValueError):
            run.verify_demo("DEVICE\tbackend=model\n", 96, 64 << 20, {"backend": "hardware"})

    def test_probe_identity_and_checkpoint_order(self):
        device = "DEVICE\tbackend=model\tuuid=abc\tgranularity=16\tdriver_api=12090"
        probe = analyze.decode(device)
        lines = [
            device,
            "VERIFIED\tpages=2\tpage_bytes=16\tchanged=1\tshared=1\twords_checked=16\tlaunches=2",
        ]
        for name, pages, snapshots, views, mappings in [
            ("before_context", 0, 0, 0, 0),
            ("context", 0, 0, 0, 0),
            ("jit_and_scratch", 0, 0, 0, 0),
            ("initial_unmapped_view", 2, 1, 0, 2),
            ("initial", 2, 1, 1, 4),
            ("committed", 3, 2, 1, 5),
            ("both_pinned", 3, 2, 2, 7),
            ("new_only", 2, 1, 1, 4),
            ("released", 0, 0, 0, 0),
        ]:
            lines.append(
                f"POINT\t{name}\tlive_pages={pages}\tdata_bytes={16 * pages}\tsnapshots={snapshots}"
                f"\tviews={views}\tmappings={mappings}\tmapped_bytes={16 * mappings}"
                f"\treserved_bytes={16 * mappings}\td2d_bytes=0\tcleanup_errors=0"
            )
        log = "\n".join(lines)
        self.assertEqual(run.verify_demo(log, 2, 16, probe)["words_checked"], 16)
        for invalid in (
            log.replace("uuid=abc", "uuid=def"),
            log.replace(lines[3], ""),
            log + "\n" + lines[-1],
            log.replace("mapped_bytes=112", "mapped_bytes=16"),
            "\n".join([*lines[:-2], lines[-1], lines[-2]]),
        ):
            with self.assertRaises(ValueError):
                run.verify_demo(invalid, 2, 16, probe)


if __name__ == "__main__":
    unittest.main()
