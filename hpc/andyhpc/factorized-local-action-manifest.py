#!/usr/bin/env python3
"""Create and verify the immutable factorized local-action experiment manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROFILE = "opt1.3b-squad-k1-fresh-factorized-local-action-v1"
TRAINER_SIGNED_RELEASE_REPEATS = 2


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path, *, root: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved.relative_to(root.resolve(strict=True))),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha(resolved),
    }


def _tree_digest(root: Path, paths: Iterable[Path]) -> dict[str, Any]:
    root = root.resolve(strict=True)
    records = [_file_record(path, root=root) for path in sorted(set(paths))]
    digest = hashlib.sha256()
    total = 0
    for row in records:
        total += int(row["size_bytes"])
        digest.update(row["path"].encode())
        digest.update(b"\0")
        digest.update(str(row["size_bytes"]).encode())
        digest.update(b"\0")
        digest.update(row["sha256"].encode())
        digest.update(b"\n")
    return {
        "path": str(root),
        "file_count": len(records),
        "total_bytes": total,
        "tree_sha256": digest.hexdigest(),
        "files": records,
    }


def _git_files(repo: Path) -> list[Path]:
    value = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "-co", "--exclude-standard", "-z"]
    )
    names = [item for item in value.decode().split("\0") if item]
    return [repo / name for name in names if (repo / name).is_file()]


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def _asset_files(root: Path, names: Sequence[str]) -> list[Path]:
    files = [root / name for name in names]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required assets: {missing}")
    return files


def _prior_files(root: Path) -> list[Path]:
    files = [
        root / "completion_status.json",
        root / "stages/01-frozen-oracle-gold/GATE.json",
    ]
    files.extend(root.rglob("signed_oracle_report.json"))
    files.extend(root.rglob("raw_per_example_scales.pt"))
    files = sorted(set(files))
    if len([path for path in files if path.name == "signed_oracle_report.json"]) != 12:
        raise ValueError("prior evidence must contain exactly 12 Signed reports")
    if any(not path.is_file() for path in files):
        raise FileNotFoundError("prior evidence is incomplete")
    return files


def _lanes() -> list[dict[str, Any]]:
    lanes = []
    for index in range(9):
        lanes.append(
            {
                "index": index,
                "name": f"fresh-seed-{index:02d}",
                "run_relative_dir": f"stages/01-fresh-frozen-states/lanes/seed-{index:02d}",
                "mode": "fixed",
                "training_C": 10.0,
                "training_eta": 2e-6,
                "steps": 6,
                "state_steps": [5],
                "seeds": {
                    "train_seed": 9100 + index,
                    "direction_seed": 19100 + index,
                    "sampler_seed": 29100 + index,
                    "dp_noise_seed": 39100 + index,
                    "oracle_seed": 49100 + index,
                },
            }
        )
    return lanes


def _payload(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.resolve(strict=True)
    output = args.output_root.resolve()
    model = args.opt_model.resolve(strict=True)
    squad = args.squad.resolve(strict=True)
    environment = args.python_environment.resolve(strict=True)
    prior = args.prior_root.resolve(strict=True)
    source = _tree_digest(repo, _git_files(repo))
    model_tree = _tree_digest(
        model,
        _asset_files(model, ("config.json", "pytorch_model.bin", "vocab.json", "merges.txt")),
    )
    squad_tree = _tree_digest(
        squad,
        _asset_files(
            squad,
            (
                "dataset_dict.json",
                "train/data-00000-of-00001.arrow",
                "train/dataset_info.json",
                "validation/data-00000-of-00001.arrow",
                "validation/dataset_info.json",
            ),
        ),
    )
    python = environment / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"missing pinned Python: {python}")
    history = environment / "conda-meta/history"
    environment_files = [python]
    if history.is_file():
        environment_files.append(history)
    environment_tree = _tree_digest(environment, environment_files)
    prior_tree = _tree_digest(prior, _prior_files(prior))
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "run_id": args.run_id,
        "created_utc": _utc(),
        "artifact_classification": "owner_only_non_private_oracle_diagnostic",
        "privacy_claim_allowed": False,
        "repository": {
            "path": str(repo),
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": _git(repo, "status", "--porcelain"),
            "source_tree": source,
        },
        "assets": {
            "opt_1_3b": model_tree,
            "squad": squad_tree,
            "python_environment": environment_tree,
        },
        "prior_calibration_evidence": {
            **prior_tree,
            "role": "development/calibration only; excluded from confirmatory gate",
            "expected_state_count": 12,
        },
        "design": {
            "scientific_question": (
                "whether direct local one-step loss actions are retained by raw, "
                "noiseless Signed, and one actual-noise Signed joint release"
            ),
            "num_directions": 1,
            "num_bins": 40,
            "expected_batch_size_B0": 64.0,
            "noise_multiplier": 4.47265625,
            "fresh_physical_state_count": 9,
            "state_independence": "nine distinct seeded trajectories; one frozen state each",
            "frozen_state_steps": [5],
            "automatic_checkpoint_fractions": [],
            "reports_per_lane": 1,
            "expected_report_count": 9,
            "anchors": [
                {"name": "default", "C": 10.0, "eta": 2e-6},
                {"name": "wide", "C": 40.0, "eta": 8e-6},
                {"name": "high_eta", "C": 40.0, "eta": 6.4e-5},
                {"name": "high_c", "C": 160.0, "eta": 3.2e-5},
            ],
            "anchor_role": (
                "preregistered counterfactual controls evaluated at each fresh theta; "
                "not additional independent physical states"
            ),
            "C_action_factor": 1.25,
            "eta_action_factor": 2.0,
            "normalized_loss_deadband": 0.00025,
            "surface_C_multipliers": [0.8, 1.0, 1.25, 3.2, 4.0, 5.0, 12.8, 16.0, 20.0],
            "surface_eta_multipliers": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
            "surface_cell_count": 72,
            "loss_noise_repeats": 32,
            "trainer_antithetic_noise": True,
            "trainer_signed_release_repeats": TRAINER_SIGNED_RELEASE_REPEATS,
            "loss_probe_batches": 2,
            "confirmatory_noise_repeats": 8,
            "confirmatory_probe_batches": 2,
            "analysis_noise_fractions": [0.0, 1.0],
            "analysis_release_repeats": 256,
            "primary_estimator": "noisy_raw_debiased",
            "primary_estimator_detail": (
                "raw affine A_hat with max(A_hat^2-Var(A_hat),0); analytic "
                "variance correction plus documented positive-part truncation bias"
            ),
            "projection_sensitivity_estimator": "noisy_pava_plugin",
            "single_release_contract": (
                "each decision consumes one 1+2K joint release; Monte Carlo repeats "
                "estimate its action distribution and are never averaged"
            ),
            "objective_scope": "fixed_frozen_batch_gaussian_only",
            "pilot_scope": (
                "fresh screening pilot; local-cell oracle labels are not a held-out "
                "confirmation and cannot by themselves establish a final claim"
            ),
            "eta_limitation": (
                "rolling kappa anchor structurally holds eta at fixed C; eta and "
                "joint claims require their separate gates"
            ),
            "gate_thresholds": {
                "minimum_states": 9,
                "minimum_states_per_C_action": 3,
                "minimum_states_per_joint_eta_move": 3,
                "minimum_headroom": 0.0005,
                "minimum_valid_rate": 0.9,
                "minimum_balanced_accuracy": 0.6,
                "minimum_accuracy": 0.55,
                "minimum_joint_exact_pair_accuracy": 0.55,
                "minimum_majority_margin": 0.1,
                "maximum_regret_fraction": 0.5,
                "maximum_mean_loss_delta_vs_hold": 0.0,
                "minimum_nonworse_rate": 0.6,
                "minimum_improve_when_move_rate": 0.55,
            },
        },
        "execution": {
            "single_slurm_job": True,
            "single_allocation": True,
            "nested_sbatch_forbidden": True,
            "partition": "a100",
            "qos": "ecsgpu",
            "preemptible": False,
            "preempt_mode": "OFF",
            "gpu_type": "A100",
            "gres_type": "a100",
            "gpus": 1,
            "cpus_per_task": 4,
            "memory_mib": 32768,
            "time_limit": "16:00:00",
            "signal_seconds": 3600,
            "lane_concurrency": 1,
            "output_root": str(output),
        },
        "lanes": _lanes(),
        "stages": [
            {"name": "preflight", "relative_dir": "stages/00-preflight"},
            {"name": "fresh_frozen_states", "relative_dir": "stages/01-fresh-frozen-states"},
            {"name": "factorized_analysis", "relative_dir": "stages/02-factorized-analysis"},
            {"name": "scientific_gate", "relative_dir": "stages/03-scientific-gate"},
        ],
        "resume_environment": {
            "DPAGGZO_ENV": str(environment),
            "DPAGGZO_OPT_MODEL_ROOT": str(model),
            "DPAGGZO_SQUAD_DATASET": str(squad),
            "FACTOR_AUDIT_PRIOR_ROOT": str(prior),
            "PYTHON_BIN": str(python),
        },
    }


def _manifest_path(output: Path) -> Path:
    return output / "submission_manifest.json"


def _load(path: Path) -> Mapping[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, Mapping):
        raise ValueError("manifest root must be an object")
    return value


def _atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _get(value: Any, dotted: str) -> Any:
    current = value
    for token in dotted.split("."):
        if isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            current = current[int(token)]
        elif isinstance(current, Mapping):
            current = current[token]
        else:
            raise KeyError(dotted)
    return current


def _verify(payload: Mapping[str, Any], repo: Path) -> None:
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise ValueError("unexpected manifest profile or schema")
    expected = payload["repository"]["source_tree"]["tree_sha256"]
    observed = _tree_digest(repo, _git_files(repo))["tree_sha256"]
    if observed != expected:
        raise ValueError("source snapshot tree hash changed")
    prior = payload["prior_calibration_evidence"]
    prior_root = Path(prior["path"])
    if _tree_digest(prior_root, _prior_files(prior_root))["tree_sha256"] != prior["tree_sha256"]:
        raise ValueError("prior calibration evidence changed")
    for key in ("opt_1_3b", "squad", "python_environment"):
        record = payload["assets"][key]
        root = Path(record["path"])
        files = [root / row["path"] for row in record["files"]]
        if _tree_digest(root, files)["tree_sha256"] != record["tree_sha256"]:
            raise ValueError(f"asset tree changed: {key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--python-environment", type=Path)
    parser.add_argument("--prior-root", type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--get")
    parser.add_argument("--write-resume-env", type=Path)
    args = parser.parse_args()
    path = _manifest_path(args.output_root)
    if path.exists():
        payload = _load(path)
    else:
        required = (
            args.run_id,
            args.opt_model,
            args.squad,
            args.python_environment,
            args.prior_root,
        )
        if any(value is None for value in required):
            raise ValueError("new manifest requires run/assets/environment/prior arguments")
        if _git(args.repo, "status", "--porcelain"):
            raise ValueError("source snapshot must be a clean committed checkout")
        payload = _payload(args)
        _atomic(path, payload)
    if args.verify_existing:
        _verify(payload, args.repo.resolve(strict=True))
    if args.get:
        value = _get(payload, args.get)
        print(json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value)
    if args.write_resume_env:
        lines = [
            f"export {key}={json.dumps(str(value))}"
            for key, value in payload["resume_environment"].items()
        ]
        lines.extend(
            [
                f"export DPAGGZO_RUN_ID={json.dumps(str(payload['run_id']))}",
                f"export OUTPUT_ROOT={json.dumps(str(payload['execution']['output_root']))}",
            ]
        )
        args.write_resume_env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.chmod(args.write_resume_env, 0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
