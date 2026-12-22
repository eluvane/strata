"""Validate and summarize raw benchmark logs. Python 3.10+, standard library."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def decode(line):
    fields = line.rstrip().split("\t")
    result = {}
    for value in fields[1:]:
        key, sep, data = value.partition("=")
        if not sep or not key or key in result:
            raise ValueError(f"invalid field in {line!r}")
        result[key] = int(data) if data.isdecimal() and key != "uuid" else data
    return result


def percentile(values, percent):
    """Nearest rank, including a one-sample group."""
    if not values:
        raise ValueError("empty sample")
    return sorted(values)[math.ceil(len(values) * percent / 100) - 1]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, dimensions, metrics):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[d] for d in dimensions)
        groups[key].append(row)
    result = []
    for key, group in sorted(groups.items()):
        group.sort(key=lambda r: r["iteration"])
        if [r["iteration"] for r in group] != list(range(len(group))):
            raise ValueError(f"missing or duplicate iteration in {key}")
        measured = [r for r in group if r["phase"] == "sample"]
        warmup = len(group) - len(measured)
        if (
            not warmup
            or not measured
            or [r["phase"] for r in group] != (["warmup"] * warmup + ["sample"] * len(measured))
        ):
            raise ValueError(f"missing or unordered warmup/samples in {key}")
        record = dict(zip(dimensions, key, strict=True))
        record.update(samples=len(measured), warmup=warmup)
        for metric in metrics:
            values = [r[metric] for r in measured]
            for p in (50, 95):
                record[f"{metric}_p{p}"] = percentile(values, p)
        result.append(record)
    if not result or len({(r["samples"], r["warmup"]) for r in result}) != 1:
        raise ValueError("missing or uneven samples")
    return result


def tables(log, out):
    rows = [decode(s) for s in log.splitlines() if s.startswith("TABLE\t")]
    summary = summarize(rows, ["pages"], ["commit_ns", "restore_ns", "snapshot_ns"])
    if [r["pages"] for r in summary] != [1, 100, 1000, 10000, 65536]:
        raise ValueError("missing page-table scale")
    write_csv(out / "tables-raw.csv", rows)
    write_csv(out / "tables-summary.csv", summary)
    return summary


STRATEGIES = ("paged", "full", "paged_fields", "full_fields")
METRICS = [
    "write_ns",
    "publish_ns",
    "update_ns",
    "map_ns",
    "first_query_ns",
    "reuse_query_ns",
    "old_query_ns",
    "total_ns",
    "peak_bytes",
    "peak_mapped_bytes",
    "d2d_bytes",
    "h2d_bytes",
    "query_readback_bytes",
    "waits",
    "wait_ns",
    "table_refs",
    "stream_fresh_ns",
    "stream_grouped_ns",
]


def validate_sample(row):
    size, n, pct = row["page_bytes"], row["pages"], row["percent"]
    if n != 100 or size <= 0 or pct not in (1, 10, 50, 100):
        raise ValueError("unexpected workload")
    if row["strategy"] not in STRATEGIES or row["order"] not in ("sequential", "random"):
        raise ValueError("unknown strategy or order")
    full = row["strategy"].startswith("full")
    copied = size * (n if full else pct)
    expected = {
        "d2d_bytes": copied,
        "peak_bytes": n * size + copied,
        "peak_mapped_bytes": 3 * n * size + copied,
        "h2d_bytes": 16 * pct,
        "table_refs": 1 if full else n,
        "query_readback_bytes": 96,
        "stream_launches": 4,
        # Copy waits, host write waits, scratch resets and callback waits.
        "waits": (1 if full else pct) + pct * (4 if row["strategy"].endswith("fields") else 1) + 6,
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"{key} expected {value}, observed {row[key]}")
    for key in METRICS:
        if not isinstance(row[key], int) or row[key] < 0:
            raise ValueError(f"invalid measurement {key}")


def compare(summary):
    items = {(r["page_bytes"], r["order"], r["percent"], r["strategy"]): r for r in summary}
    sizes = sorted({r["page_bytes"] for r in summary})
    if len(sizes) < 2:
        raise ValueError("at least two valid sizes must fit both strategies")
    results = []
    for size in sizes:
        for order in ["sequential", "random"]:
            for pct in [1, 10, 50, 100]:
                key = size, order, pct
                if any((*key, name) not in items for name in STRATEGIES):
                    raise ValueError(f"incomplete comparison matrix at {key}")
                paged, full, pf, ff = (items[(*key, name)] for name in STRATEGIES)
                row = {"page_bytes": size, "order": order, "percent": pct}
                for metric in ["update_ns", "total_ns"]:
                    for p in [50, 95]:
                        name = f"{metric}_p{p}"
                        a, b = paged[name], full[name]
                        row[f"paged_{name}"] = a
                        row[f"full_{name}"] = b
                        row[f"winner_{name}"] = "paged" if a < b else "full" if b < a else "tie"
                # Ratios above 1 mean coalescing or grouping was faster.
                for name, a, b in [("paged", paged, pf), ("full", full, ff)]:
                    for p in [50, 95]:
                        row[f"{name}_fields_over_record_p{p}"] = round(
                            b[f"write_ns_p{p}"] / max(1, a[f"write_ns_p{p}"]), 4
                        )
                        row[f"{name}_fresh_over_grouped_p{p}"] = round(
                            a[f"stream_fresh_ns_p{p}"] / max(1, a[f"stream_grouped_ns_p{p}"]), 4
                        )
                results.append(row)
    return results


def describe(rows):
    lines = [
        "Observed GPU comparisons",
        "",
        (
            "Rows give the faster strategy at each tested fraction. Total includes writing, "
            "publication, the first mapping and a complete four-query search. Only the "
            "measured points are compared. These measurements do not establish a continuous threshold."
        ),
        "",
        "| Page bytes | Access | Metric | 1% | 10% | 50% | 100% | Observation |",
    ]
    for size, order in sorted({(x["page_bytes"], x["order"]) for x in rows}):
        group = [r for r in rows if (r["page_bytes"], r["order"]) == (size, order)]
        for metric in ("update_ns_p50", "update_ns_p95", "total_ns_p50", "total_ns_p95"):
            winners = [r[f"winner_{metric}"] for r in group]
            changed = {"paged", "full"} <= set(winners)
            note = "winner changes" if changed else "no crossover observed at 1–100%"
            lines.append(f"| {size} | {order} | {metric} | " + " | ".join(winners) + f" | {note} |")
    lines += [
        "",
        "Batching and streams",
        "",
        (
            "Each ratio compares the same work. Above 1 favors a single record write "
            "or grouped launches. Per-case p50 and p95 ratios are in comparisons.csv."
        ),
        "",
    ]
    for strategy in ("paged", "full"):
        for metric in ("fields_over_record", "fresh_over_grouped"):
            p50 = [x[f"{strategy}_{metric}_p50"] for x in rows]
            p95 = [x[f"{strategy}_{metric}_p95"] for x in rows]
            wins = sum(a > 1 and b > 1 for a, b in zip(p50, p95, strict=True))
            lines.append(
                f"- {strategy} {metric} had median ratios {median(p50):.3f} "
                f"and {median(p95):.3f} at p50 and p95. Both favored grouping "
                f"in {wins} of {len(rows)} cases."
            )
    lines += [
        "",
        (
            "Compare table_refs and publish_ns with the separate host table sweep. "
            "Repeat on the same configuration before changing production behavior."
        ),
    ]
    return "\n".join(lines) + "\n"


def read_device(log, expected_backend, probe=None):
    devices = [decode(s) for s in log.splitlines() if s.startswith("DEVICE\t")]
    if len(devices) != 1 or devices[0].get("backend") != expected_backend:
        raise ValueError(f"expected one {expected_backend} device")
    device = devices[0]
    granularity = device.get("granularity")
    if not isinstance(granularity, int) or granularity <= 0:
        raise ValueError("invalid device granularity")
    if probe is not None:
        for field in ("uuid", "driver_api", "granularity"):
            if field not in probe or device.get(field) != probe[field]:
                raise ValueError(f"device {field} differs from the probe")
    return device


def benchmark(log, out, expected, *, probe=None, samples=None, warmup=None):
    if expected not in ("hardware", "model"):
        raise ValueError("unknown benchmark backend")
    device = read_device(log, expected, probe)
    lines = log.splitlines()
    if any(line.startswith(("FAIL\t", "SKIP\t")) for line in lines):
        raise ValueError("benchmark reported a failure or skip")
    rows = [decode(s) for s in lines if s.startswith("SAMPLE\t")]
    for row in rows:
        validate_sample(row)
        row["backend"] = expected
    omitted = [decode(s) for s in lines if s.startswith("OMITTED\t")]
    measured = {row["page_bytes"] for row in rows}
    omitted_sizes = {row.get("page_bytes") for row in omitted}
    planned = {device["granularity"] * multiple for multiple in (1, 2, 4)}
    if (
        len(omitted_sizes) != len(omitted)
        or measured & omitted_sizes
        or measured | omitted_sizes != planned
    ):
        raise ValueError("each planned page size must be measured or explicitly omitted once")
    summary = summarize(
        rows, ["backend", "page_bytes", "pages", "order", "percent", "strategy"], METRICS
    )
    if samples is not None and summary[0]["samples"] != samples:
        raise ValueError("measurement count differs from the requested sample count")
    if warmup is not None and summary[0]["warmup"] != warmup:
        raise ValueError("warmup count differs from the request")
    comparisons = compare(summary)
    write_csv(out / "samples.csv", rows)
    write_csv(out / "percentiles.csv", summary)
    if expected == "hardware":
        write_csv(out / "comparisons.csv", comparisons)
        print(describe(comparisons), file=sys.stderr)
    return {
        "backend": expected,
        "cases": len(comparisons),
        "groups": len(summary),
        "samples_per_group": summary[0]["samples"],
        "warmups_per_group": summary[0]["warmup"],
        "omitted": omitted,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["model", "hardware", "tables"])
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"choose an empty output directory to preserve previous results ({args.out})")
    text = args.log.read_text(encoding="utf-8")
    data = (
        tables(text, args.out)
        if args.backend == "tables"
        else benchmark(text, args.out, args.backend)
    )
    print(json.dumps(data, indent=2))
