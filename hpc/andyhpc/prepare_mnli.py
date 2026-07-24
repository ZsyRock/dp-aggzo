#!/usr/bin/env python3
"""Build the exact MNLI split shape consumed by the LM-BFF frontend.

The source is the official Hugging Face GLUE/MNLI Parquet snapshot.  Only the
columns read by ``roberta/src/processors.py`` are materialized in the TSVs;
sampling matches ``roberta/tools/generate_k_shot_data.py`` in its random-seed
and per-label selection order.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
HEADER = (
    "index",
    "promptID",
    "pairID",
    "genre",
    "sentence1_binary_parse",
    "sentence2_binary_parse",
    "sentence1_parse",
    "sentence2_parse",
    "sentence1",
    "sentence2",
    "label1",
    "gold_label",
)
Row = Tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean(value: object) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _read_rows(path: Path, *, require_labels: bool = True) -> List[Row]:
    frame = pd.read_parquet(path)
    expected = {"idx", "premise", "hypothesis", "label"}
    if set(frame.columns) != expected:
        raise ValueError(
            "{} columns are {}; expected {}".format(
                path, sorted(frame.columns), sorted(expected)
            )
        )
    if not frame["idx"].is_unique:
        raise ValueError("{} contains duplicate idx values".format(path))

    rows: List[Row] = []
    for item in frame.itertuples(index=False):
        label_number = int(item.label)
        if require_labels and label_number not in LABELS:
            raise ValueError("{} contains invalid label {}".format(path, label_number))
        label = LABELS.get(label_number, "")
        idx = str(int(item.idx))
        rows.append(
            (
                idx,
                "",
                idx,
                "",
                "",
                "",
                "",
                "",
                _clean(item.premise),
                _clean(item.hypothesis),
                label,
                label,
            )
        )
    return rows


def _write_tsv(path: Path, rows: Iterable[Row]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}".format(path.name, os.getpid()))
    count = 0
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        for row in rows:
            if len(row) != len(HEADER):
                raise ValueError("TSV row has {} columns".format(len(row)))
            writer.writerow(row)
            count += 1
    os.replace(str(temporary), str(path))
    return count


def _git_commit(directory: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(directory),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def build(source: Path, output: Path, k: int, seed: int) -> Dict[str, object]:
    source_files = {
        "train": source / "train-00000-of-00001.parquet",
        "matched": source / "validation_matched-00000-of-00001.parquet",
        "mismatched": source / "validation_mismatched-00000-of-00001.parquet",
    }
    for path in source_files.values():
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError("missing materialized Parquet source: {}".format(path))

    train_rows = _read_rows(source_files["train"])
    np.random.seed(seed)
    np.random.shuffle(train_rows)

    by_label: Dict[str, List[Row]] = defaultdict(list)
    label_order: List[str] = []
    for row in train_rows:
        label = row[-1]
        if label not in by_label:
            label_order.append(label)
        by_label[label].append(row)
    if set(by_label) != set(LABELS.values()):
        raise ValueError("unexpected MNLI labels: {}".format(sorted(by_label)))
    for label, rows in by_label.items():
        if len(rows) < 2 * k:
            raise ValueError("label {} has only {} examples".format(label, len(rows)))

    train_selected = [
        row for label in label_order for row in by_label[label][:k]
    ]
    dev_selected = [
        row for label in label_order for row in by_label[label][k : 2 * k]
    ]

    output.mkdir(parents=True, exist_ok=True)
    counts = {
        "train.tsv": _write_tsv(output / "train.tsv", train_selected),
        "dev_matched.tsv": _write_tsv(output / "dev_matched.tsv", dev_selected),
    }
    for split_name in ("matched", "mismatched"):
        test_rows = _read_rows(source_files[split_name])
        np.random.seed(42)
        np.random.shuffle(test_rows)
        test_rows = test_rows[:1000]
        filename = "test_{}.tsv".format(split_name)
        counts[filename] = _write_tsv(output / filename, test_rows)

    metadata = {
        "format_version": 1,
        "source": "https://huggingface.co/datasets/nyu-mll/glue",
        "source_commit": _git_commit(source.parent),
        "source_sha256": {
            key: _sha256(path) for key, path in sorted(source_files.items())
        },
        "task": "MNLI",
        "mode": "k-shot-1k-test",
        "k_per_label": k,
        "sampling_seed": seed,
        "test_sampling_seed": 42,
        "label_order_after_shuffle": label_order,
        "row_counts_without_header": counts,
        "output_sha256": {
            name: _sha256(output / name) for name in sorted(counts)
        },
        "note": (
            "Unused GLUE parse/genre columns are blank; sentence1, sentence2, "
            "gold label, source row order, and LM-BFF sampling semantics are retained."
        ),
    }
    metadata_path = output / "source_manifest.json"
    temporary = metadata_path.with_name(
        ".{}.tmp-{}".format(metadata_path.name, os.getpid())
    )
    temporary.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(str(temporary), str(metadata_path))
    return metadata


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.k <= 0:
        parser.error("--k must be positive")
    metadata = build(args.source.resolve(), args.output.resolve(), args.k, args.seed)
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
