#!/usr/bin/env python3
"""Summarize encoded token lengths across verified FineART outputs."""

import argparse
import json
from bisect import bisect_left
from collections import Counter
from itertools import accumulate
from pathlib import Path

TOKEN_FIELDS = (
    "total_tokens",
    "assistant_json_tokens",
    "image_tokens",
    "supervised_tokens",
)


def token_stats(histogram):
    if not histogram:
        return {}
    lengths = sorted(histogram)
    cumulative = list(accumulate(histogram[length] for length in lengths))
    count = cumulative[-1]

    def value_at(rank):
        return lengths[bisect_left(cumulative, rank)]

    return {
        "count": count,
        "min": lengths[0],
        "median": (value_at((count + 1) // 2) + value_at((count + 2) // 2)) / 2,
        "p95": value_at((95 * count + 99) // 100),
        "p99": value_at((99 * count + 99) // 100),
        "max": lengths[-1],
        "histogram": {length: histogram[length] for length in lengths},
    }


def summarize_indexes(indexes):
    counts = {field: Counter() for field in TOKEN_FIELDS}
    sources = set()
    verified_rows = measured_rows = unfinished = 0
    missing_indexes = []
    for index in indexes:
        if not index.is_file():
            missing_indexes.append(str(index))
            continue
        data = json.loads(index.read_text())
        unfinished += len(data["unfinished"])
        for source, entry in data["files"].items():
            if source in sources:
                raise ValueError(f"Source appears in more than one index: {source}")
            sources.add(source)
            rows = entry["rows"]
            verified_rows += rows
            if not rows:
                continue
            report_path = Path(entry["jsonl"]).with_name("template_check.json")
            report = json.loads(report_path.read_text())
            tokens = report["files"][0]["tokens"]
            if any("histogram" not in tokens.get(field, {}) for field in TOKEN_FIELDS):
                continue
            for field, histogram in counts.items():
                lengths = {
                    int(length): n for length, n in tokens[field]["histogram"].items()
                }
                if sum(lengths.values()) != rows:
                    raise ValueError(
                        f"Histogram row count differs from index: {report_path}"
                    )
                histogram.update(lengths)
            measured_rows += rows
    return {
        "verified_files": len(sources),
        "unfinished_files": unfinished,
        "missing_indexes": missing_indexes,
        "verified_rows": verified_rows,
        "rows_with_token_lengths": measured_rows,
        "tokens": {
            field: token_stats(histogram) for field, histogram in counts.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Batch output or group plan directory")
    root = parser.parse_args().root.resolve()
    plan = root / "groups.json"
    if plan.is_file():
        groups = json.loads(plan.read_text())["groups"]
        indexes = [
            root / "runs" / f"group-{group['group']}" / "fast/index.json"
            for group in groups
        ]
    else:
        indexes = [root / "fast/index.json"]
    if not any(index.is_file() for index in indexes):
        parser.error(f"No batch indexes under {root}")
    report = summarize_indexes(indexes)
    output = root / "token_lengths.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{report['rows_with_token_lengths']:,} of {report['verified_rows']:,} verified rows measured"
    )
    print(f"Token length report: {output}")


if __name__ == "__main__":
    main()
