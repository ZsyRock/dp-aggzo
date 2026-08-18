#!/usr/bin/env python3
"""Run a Python entry point in-process and persist PyTorch CUDA peak usage."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import signal
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


def _cuda_device_uuid(properties: object | None) -> tuple[str | None, str | None]:
    """Resolve the current CUDA device UUID with an auditable source label."""

    if properties is None:
        return None, None
    native = getattr(properties, "uuid", None)
    if native is not None and str(native).strip() not in {"", "None"}:
        return str(native), "torch.cuda.get_device_properties"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0].strip()
    if visible.startswith(("GPU-", "MIG-")):
        return visible, "CUDA_VISIBLE_DEVICES"
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None, None
    try:
        applications = subprocess.run(
            [
                executable,
                "--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        for line in applications.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 2 and fields[0] == str(os.getpid()) and fields[1]:
                return fields[1], "nvidia-smi compute-app PID mapping"
        inventory = subprocess.run(
            [
                executable,
                "--query-gpu=index,uuid",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        rows = [
            [field.strip() for field in line.split(",")]
            for line in inventory.stdout.splitlines()
            if line.strip()
        ]
        rows = [row for row in rows if len(row) == 2 and row[1]]
        if len(rows) == 1:
            return rows[0][1], "nvidia-smi single-visible-device inventory"
        physical = os.environ.get("SLURM_STEP_GPUS", "").split(",", 1)[0].strip()
        selected_index = physical if physical.isdigit() else visible
        for index, uuid in rows:
            if selected_index and index == selected_index:
                return uuid, "nvidia-smi Slurm/visible index mapping"
    except (OSError, subprocess.SubprocessError):
        pass
    return None, None


def _write_owner_text_atomic(path: Path, value: str) -> None:
    """Publish one owner-only text file without exposing a partial payload."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(descriptor, value.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    try:
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _claim_signal_relay(path: Path, stop_marker: Path) -> bool:
    """Atomically claim the one permitted marker-to-USR1 relay."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = {
        "schema_version": 1,
        "claimed_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "signal": "SIGUSR1",
        "source": "atomic_shared_stop_marker",
        "stop_marker": str(stop_marker),
        "forward_count": 1,
    }
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True


def _start_deferred_usr1_relay() -> tuple[threading.Event | None, threading.Thread | None]:
    """Relay a shared stop request once the in-process trainer is signal-ready.

    The Slurm batch shell creates ``DPAGGZO_SHARED_STOP_MARKER`` atomically.
    This wrapper and the trainer share a PID because the target is executed via
    ``runpy``.  The watchdog therefore waits until the target replaces the
    process' initial SIGUSR1 disposition (the Trainer callback registration),
    atomically claims the per-lane relay marker, and signals this PID exactly
    once.  An early wall-time signal can no longer kill Python before the
    checkpoint callback exists.
    """

    stop_raw = os.environ.get("DPAGGZO_SHARED_STOP_MARKER")
    relay_raw = os.environ.get("DPAGGZO_SIGNAL_RELAY_MARKER")
    if stop_raw is None and relay_raw is None:
        return None, None
    if not stop_raw or not relay_raw:
        raise RuntimeError(
            "DPAGGZO_SHARED_STOP_MARKER and DPAGGZO_SIGNAL_RELAY_MARKER "
            "must either both be set or both be absent"
        )
    stop_marker = Path(stop_raw).resolve()
    relay_marker = Path(relay_raw).resolve()
    initial_handler = signal.getsignal(signal.SIGUSR1)
    finished = threading.Event()

    def watch() -> None:
        while not finished.wait(0.1):
            if not stop_marker.exists():
                continue
            # signal.signal() may only be called by the main thread, but
            # getsignal() is safe here.  A changed handler is the readiness
            # handshake supplied by SIGUSR1Callback.
            while not finished.wait(0.05):
                if signal.getsignal(signal.SIGUSR1) == initial_handler:
                    continue
                if not _claim_signal_relay(relay_marker, stop_marker):
                    return
                try:
                    os.kill(os.getpid(), signal.SIGUSR1)
                except ProcessLookupError:
                    pass
                return

    thread = threading.Thread(
        target=watch,
        name="dpaggzo-deferred-usr1-relay",
        daemon=True,
    )
    thread.start()
    return finished, thread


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

    pid_path_raw = os.environ.get("DPAGGZO_TRAINER_PID_FILE")
    if pid_path_raw:
        pid_path = Path(pid_path_raw).resolve()
        if pid_path.exists():
            raise SystemExit(f"refusing to overwrite trainer PID file: {pid_path}")
        _write_owner_text_atomic(pid_path, f"{os.getpid()}\n")
    relay_finished, relay_thread = _start_deferred_usr1_relay()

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
        if relay_finished is not None:
            relay_finished.set()
        if relay_thread is not None:
            relay_thread.join(timeout=1.0)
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
        device_uuid, device_uuid_source = _cuda_device_uuid(properties)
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
            "cuda_device_uuid": device_uuid,
            "cuda_device_uuid_source": device_uuid_source,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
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
            "slurm_local_id": os.environ.get("SLURM_LOCALID"),
            "slurm_process_id": os.environ.get("SLURM_PROCID"),
            "trajectory_id": os.environ.get("DPAGGZO_TRAJECTORY_ID"),
            "shared_stop_marker": os.environ.get("DPAGGZO_SHARED_STOP_MARKER"),
            "signal_relay_marker": os.environ.get("DPAGGZO_SIGNAL_RELAY_MARKER"),
            "signal_relay_sent": bool(
                os.environ.get("DPAGGZO_SIGNAL_RELAY_MARKER")
                and Path(os.environ["DPAGGZO_SIGNAL_RELAY_MARKER"]).is_file()
            ),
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
