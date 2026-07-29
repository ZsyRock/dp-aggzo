import json
import importlib.util
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
WRAPPER = SITE / "run_with_cuda_metrics.py"
SBATCH = SITE / "signed-oracle-opt-full.sbatch"
LANE = SITE / "run_opt_signed_oracle_full_lane.sh"


def _wrapper_module():
    spec = importlib.util.spec_from_file_location("cuda_metrics_wrapper", WRAPPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_signal_topology_is_batch_marker_then_single_wrapper_relay() -> None:
    batch = SBATCH.read_text(encoding="utf-8")
    lane = LANE.read_text(encoding="utf-8")
    wrapper = WRAPPER.read_text(encoding="utf-8")
    assert "#SBATCH --signal=B:USR1@64800" in batch
    assert "publish_shared_stop_marker" in batch
    assert 'mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER"' in batch
    assert "kill -USR1" not in batch
    assert "DPAGGZO_SHARED_STOP_MARKER" in lane
    assert "DPAGGZO_SIGNAL_RELAY_MARKER" in lane
    assert "DPAGGZO_TRAINER_PID_FILE" in lane
    assert "pgrep" not in lane
    assert "kill -USR1" not in lane
    assert "_start_deferred_usr1_relay" in wrapper
    assert "os.kill(os.getpid(), signal.SIGUSR1)" in wrapper
    assert "os.O_EXCL" in wrapper


def test_cuda_uuid_accepts_uuid_visible_device(monkeypatch) -> None:
    module = _wrapper_module()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-fault-injection-uuid")
    value, source = module._cuda_device_uuid(object())
    assert value == "GPU-fault-injection-uuid"
    assert source == "CUDA_VISIBLE_DEVICES"


def test_wrapper_defers_early_marker_until_handler_and_relays_once(tmp_path) -> None:
    target = tmp_path / "delayed_trainer.py"
    event = tmp_path / "trainer_signal_events.txt"
    output = tmp_path / "runtime_metrics.json"
    stop_marker = tmp_path / "STOP_REQUESTED"
    relay_marker = tmp_path / "SIGNAL_RELAY_SENT.json"
    pid_file = tmp_path / "trainer.pid"
    target.write_text(
        """
import os
import signal
import sys
import time
from pathlib import Path

os.umask(0o077)
event = Path(sys.argv[1])

# The shared marker deliberately exists before callback registration.  The
# wrapper must not deliver SIGUSR1 during this vulnerable startup window.
time.sleep(0.35)

def handle_usr1(_signum, _frame):
    with event.open("a", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\\n")
        handle.flush()
        os.fsync(handle.fileno())
    raise SystemExit(0)

signal.signal(signal.SIGUSR1, handle_usr1)
deadline = time.monotonic() + 10.0
while time.monotonic() < deadline:
    time.sleep(0.05)
raise SystemExit(91)
""".lstrip(),
        encoding="utf-8",
    )
    publisher_ready = tmp_path / "batch-publisher.ready"
    publisher = subprocess.Popen(
        [
            "bash",
            "-c",
            """
set -euo pipefail
marker=$1
ready=$2
publish_marker() { mkdir -m 700 "$marker" 2>/dev/null || true; }
trap publish_marker USR1
printf '%s\n' "$$" >"$ready"
while [[ ! -d "$marker" ]]; do sleep 0.05; done
""",
            "batch-signal-harness",
            str(stop_marker),
            str(publisher_ready),
        ],
        text=True,
    )
    deadline = time.monotonic() + 5.0
    while not publisher_ready.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert publisher_ready.is_file()
    environment = dict(os.environ)
    environment.update(
        {
            "DPAGGZO_SHARED_STOP_MARKER": str(stop_marker),
            "DPAGGZO_SIGNAL_RELAY_MARKER": str(relay_marker),
            "DPAGGZO_TRAINER_PID_FILE": str(pid_file),
            "CUDA_VISIBLE_DEVICES": "fault-injection-visible-device",
            "SLURM_LOCALID": "2",
            "SLURM_PROCID": "2",
            "DPAGGZO_TRAJECTORY_ID": "lane-2-trainseed-2",
        }
    )
    process = subprocess.Popen(
        [
            sys.executable,
            str(WRAPPER),
            "--output",
            str(output),
            "--",
            str(target),
            str(event),
        ],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    # Wait for wrapper startup, then inject the same batch-only USR1 that Slurm
    # sends.  The target deliberately registers its handler 350 ms later.
    deadline = time.monotonic() + 15.0
    while not pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pid_file.is_file()
    os.kill(publisher.pid, signal.SIGUSR1)
    assert publisher.wait(timeout=5) == 0
    stdout, stderr = process.communicate(timeout=30)
    assert process.returncode == 0, (stdout, stderr)
    assert event.read_text(encoding="utf-8").splitlines() == [
        pid_file.read_text(encoding="utf-8").strip()
    ]
    relay = json.loads(relay_marker.read_text(encoding="utf-8"))
    assert relay["forward_count"] == 1
    assert relay["pid"] == int(pid_file.read_text(encoding="utf-8"))
    metrics = json.loads(output.read_text(encoding="utf-8"))
    assert metrics["exit_code"] == 0
    assert metrics["error_type"] == "SystemExit"
    assert metrics["signal_relay_sent"] is True
    assert metrics["cuda_visible_devices"] == "fault-injection-visible-device"
    assert metrics["slurm_local_id"] == "2"
    assert metrics["slurm_process_id"] == "2"
    assert metrics["trajectory_id"] == "lane-2-trainseed-2"
    for artifact in (event, output, relay_marker, pid_file):
        assert stat.S_IMODE(artifact.stat().st_mode) & 0o077 == 0
