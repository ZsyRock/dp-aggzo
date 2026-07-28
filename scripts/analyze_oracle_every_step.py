#!/usr/bin/env python3
"""Summarize owner-only every-step oracle-MSE shadow JSONL records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dp_aggzo.oracle_every_step import analyze_compact_records, load_compact_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = analyze_compact_records(load_compact_records(args.source))
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
