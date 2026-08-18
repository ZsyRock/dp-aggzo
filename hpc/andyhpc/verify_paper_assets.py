#!/usr/bin/env python3
"""Verify the two-model paper reproduction assets without loading model weights."""

from __future__ import annotations

import os
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoConfig, AutoTokenizer


def require_file(path: Path, minimum_size: int) -> None:
    if not path.is_file() or path.stat().st_size < minimum_size:
        raise SystemExit(f"missing or truncated asset: {path}")


def main() -> int:
    opt_root = Path(os.environ["DPAGGZO_OPT_MODEL_ROOT"]).resolve()
    squad_root = Path(os.environ["DPAGGZO_SQUAD_DATASET"]).resolve()

    require_file(opt_root / "pytorch_model.bin", 2_000_000_000)
    require_file(opt_root / "config.json", 100)
    require_file(opt_root / "vocab.json", 100_000)
    require_file(opt_root / "merges.txt", 100_000)

    config = AutoConfig.from_pretrained(str(opt_root), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(opt_root), local_files_only=True, use_fast=False
    )
    if config.model_type != "opt":
        raise SystemExit(f"expected an OPT model, found {config.model_type!r}")

    dataset = load_from_disk(str(squad_root))
    sizes = {name: len(split) for name, split in dataset.items()}
    if sizes != {"train": 87599, "validation": 10570}:
        raise SystemExit(f"unexpected SQuAD split sizes: {sizes}")

    print(
        "OPT/SQuAD assets ready: model={} layers={} vocab={} weight_bytes={} "
        "dataset={} splits={}".format(
            opt_root,
            config.num_hidden_layers,
            len(tokenizer),
            (opt_root / "pytorch_model.bin").stat().st_size,
            squad_root,
            sizes,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
