#!/usr/bin/env python3
"""Run a Python entry point in-process and persist PyTorch CUDA peak usage."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


def _exit_code(error: BaseException | None) -> int:
    if error is None:
        return 0
    if isinstance(error, SystemExit):
        if error.code is None:
            return 0
        if isinstance(error.code, int):
            return error.code
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a Python script and its arguments are required")

    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite runtime metrics: {output}")
    target = Path(command[0]).resolve()
    if not target.is_file():
        raise SystemExit(f"Python entry point does not exist: {target}")

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    caught: BaseException | None = None
    original_argv = sys.argv
    original_path = list(sys.path)
    try:
        sys.argv = [str(target), *command[1:]]
        sys.path.insert(0, str(target.parent))
        runpy.run_path(str(target), run_name="__main__")
    except BaseException as exc:
        caught = exc
        raise
    finally:
        sys.argv = original_argv
        sys.path[:] = original_path
        synchronization_error = None
        if cuda_available:
            try:
                torch.cuda.synchronize(0)
            except Exception as exc:  # retain metrics even after a CUDA failure
                synchronization_error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        properties = torch.cuda.get_device_properties(0) if cuda_available else None
        payload = {
            "schema_version": 1,
            "measurement_scope": "in_process_full_opt_entrypoint",
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "exit_code": _exit_code(caught),
            "error_type": None if caught is None else type(caught).__name__,
            "cuda_available": cuda_available,
            "cuda_device_name": (
                None if properties is None else str(properties.name)
            ),
            "cuda_total_memory_bytes": (
                None if properties is None else int(properties.total_memory)
            ),
            "torch_cuda_max_memory_allocated_bytes": (
                None
                if not cuda_available
                else int(torch.cuda.max_memory_allocated(0))
            ),
            "torch_cuda_max_memory_reserved_bytes": (
                None
                if not cuda_available
                else int(torch.cuda.max_memory_reserved(0))
            ),
            "cuda_synchronization_error": synchronization_error,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with output.open("x", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        print(
            "ORACLE_SMOKE_RUNTIME_METRICS "
            f"elapsed_seconds={elapsed:.6f} "
            f"max_allocated_bytes={payload['torch_cuda_max_memory_allocated_bytes']} "
            f"max_reserved_bytes={payload['torch_cuda_max_memory_reserved_bytes']} "
            f"file={output}",
            file=sys.stderr,
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
