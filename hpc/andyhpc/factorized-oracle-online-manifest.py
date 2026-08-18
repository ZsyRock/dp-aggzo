#!/usr/bin/env python3
"""Create and verify the immutable paired factorized oracle-online manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROFILE = "opt1.3b-squad-k1-factorized-oracle-online-v1"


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
    return [
        repo / name
        for name in value.decode().split("\0")
        if name and (repo / name).is_file()
    ]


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


def _seed_row(index: int, *, held_out: bool) -> dict[str, int]:
    base = (73000 if held_out else 63000) + index
    return {
        "train_seed": base,
        "direction_seed": base + 10000,
        "sampler_seed": base + 20000,
        "dp_noise_seed": base + 30000,
        "oracle_seed": base + 40000,
    }


def discovery_anchors() -> list[dict[str, Any]]:
    return [
        {"name": "c10_eta2e-6", "C": 10.0, "eta": 2e-6},
        {"name": "c10_eta8e-6", "C": 10.0, "eta": 8e-6},
        {"name": "c40_eta2e-6", "C": 40.0, "eta": 2e-6},
        {"name": "c40_eta8e-6", "C": 40.0, "eta": 8e-6},
    ]


def discovery_pairs() -> list[dict[str, Any]]:
    pairs = []
    for anchor in discovery_anchors():
        for seed_index in range(2):
            pairs.append(
                {
                    "anchor": anchor["name"],
                    "initial_C": anchor["C"],
                    "initial_eta": anchor["eta"],
                    "seed_index": seed_index,
                    "relative_dir": (
                        "stages/01-discovery/lanes/"
                        f"{anchor['name']}/seed-{seed_index:02d}"
                    ),
                    "steps": 20,
                    "seeds": _seed_row(seed_index, held_out=False),
                }
            )
    return pairs


def confirmation_pairs() -> list[dict[str, Any]]:
    return [
        {
            "seed_index": seed_index,
            "relative_dir": f"stages/04-confirmation/lanes/seed-{seed_index:02d}",
            "steps": 60,
            "seeds": _seed_row(seed_index, held_out=True),
        }
        for seed_index in range(3)
    ]


def _payload(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.resolve(strict=True)
    output = args.output_root.resolve()
    model = args.opt_model.resolve(strict=True)
    squad = args.squad.resolve(strict=True)
    environment = args.python_environment.resolve(strict=True)
    source = _tree_digest(repo, _git_files(repo))
    model_tree = _tree_digest(
        model,
        _asset_files(
            model,
            ("config.json", "pytorch_model.bin", "vocab.json", "merges.txt"),
        ),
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
    environment_files = [python]
    history = environment / "conda-meta/history"
    if history.is_file():
        environment_files.append(history)
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "run_id": args.run_id,
        "created_utc": _utc(),
        "artifact_classification": "owner_only_non_private_raw_oracle_online_pilot",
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
            "python_environment": _tree_digest(environment, environment_files),
        },
        "design": {
            "scientific_question": (
                "whether lag-one raw-oracle C-only or joint C/eta adaptation can "
                "improve paired local loss and held-out 60-step SQuAD utility over "
                "fixed DP-MeZO, and whether the outcome is initialization-sensitive"
            ),
            "model": "OPT-1.3B",
            "task": "SQuAD",
            "num_directions": 1,
            "dp_epsilon": 2.0,
            "dp_delta": 1e-5,
            "dp_sample_rate": 0.064,
            "accounting_horizon_steps": 1000,
            "num_bins": 40,
            "discovery_anchors": discovery_anchors(),
            "discovery_seed_count": 2,
            "discovery_steps": 20,
            "discovery_adaptive_modes": ["c_only", "joint"],
            "discovery_arm_count": 24,
            "discovery_pairs": discovery_pairs(),
            "factorized_C_action_factor": 1.25,
            "factorized_eta_action_factor": 2.0,
            "factorized_action_semantics": (
                "identified C actions compare C_t/1.25 with C_t; expansion to "
                "1.25*C_t is an explicitly labelled left-boundary exploration "
                "heuristic; eta actions are {eta_t/2, eta_t, 2*eta_t}"
            ),
            "controller": {
                "selection_policy": "factorized_local",
                "factorized_live": {
                    "C_action_factor": 1.25,
                    "eta_action_factor": 2.0,
                    "deadband": 0.01,
                    "anchor_tolerance": 1e-12,
                    "log_C_ema_rate": 0.5,
                    "log_eta_ema_rate": 0.5,
                    "max_C_relative_change": 0.3,
                    "max_eta_relative_change": 0.5,
                    "warmup_steps": 2,
                    "update_frequency": 1,
                },
                "legacy_curve_shadow_only": {
                    "candidate_C_multipliers": [0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 4.0],
                    "minimum_relative_improvement": 0.01,
                    "flat_objective_tolerance": 0.01,
                    "does_not_control_live_factorized_arm": True,
                },
                "C_min": 0.25,
                "C_max": 320.0,
                "eta_min": 0.0,
                "eta_max": 1e-3,
            },
            "discovery_gate": {
                "primary_endpoint": "paired normalized post-update loss AUC",
                "minimum_mean_normalized_loss_auc_improvement": 0.001,
                "minimum_paired_loss_auc_win_rate": 1.0,
                "selection_scope": "best of 8 anchor-by-policy cells on two discovery seeds",
                "fail_closed": True,
            },
            "discovery_signed_screen": {
                "minimum_both_valid_coverage": 0.7,
                "minimum_exact_action_pair_agreement": 0.55,
                "minimum_validity_agreement": 0.7,
                "expected_seed_count": 2,
                "minimum_seed_pass_rate": 1.0,
                "role": (
                    "descriptive 2-of-2-seed screen at the raw-oracle-selected cell; "
                    "does not authorize confirmation and is not a decisive Signed claim"
                ),
            },
            "confirmation_pairs": confirmation_pairs(),
            "confirmation_seed_count": 3,
            "confirmation_steps": 60,
            "confirmation_gate": {
                "minimum_mean_normalized_loss_auc_improvement": 0.001,
                "minimum_paired_loss_auc_win_rate": 2.0 / 3.0,
                "minimum_mean_f1_improvement": 0.0,
                "minimum_f1_win_rate": 2.0 / 3.0,
            },
            "confirmation_signed_gate": {
                "minimum_both_valid_coverage": 0.8,
                "minimum_exact_action_pair_agreement": 0.6,
                "minimum_validity_agreement": 0.8,
                "expected_seed_count": 3,
                "minimum_seed_pass_rate": 2.0 / 3.0,
                "role": (
                    "decisive held-out one-noisy-release Signed action-sufficiency "
                    "gate requiring both pooled thresholds and at least 2-of-3 "
                    "seed trajectories for this 60-step pilot"
                ),
            },
            "common_random_numbers": (
                "within each pair fixed and adaptive arms share model/train seed, "
                "sampler seed, random-direction seed, and DP-noise seed"
            ),
            "discovery_factorial_blocking": (
                "the same two seed-stream blocks are reused across all four anchors"
            ),
            "signed_shadow_role": (
                "noiseless and one-noisy-release Signed selections are logged every "
                "step for fidelity analysis; only raw oracle controls the live arm"
            ),
            "claim_scope": (
                "discovery and conditional 60-step held-out pilot; not a full-training "
                "accuracy-superiority claim"
            ),
            "terminal_model_metric_semantics": (
                "load_best_model_at_end is disabled for every lane, so task metrics "
                "evaluate the terminal committed model at step 20 or step 60 rather "
                "than a retrospectively selected best checkpoint"
            ),
            "checkpoint": {
                "save_steps": 10,
                "eval_steps": 10,
                "save_total_limit": 2,
                "load_best_model_at_end": False,
                "model_optimizer_controller_accountant_and_rng_state": True,
            },
            "maximum_lane_count": 30,
            "maximum_total_committed_lane_steps": 840,
            "runtime_estimate_hours": "8-14",
            "runtime_basis": (
                "job 1349517 spent most wall time in heavyweight frozen Signed "
                "oracle snapshots; this profile disables that subsystem and keeps "
                "only per-step factorized moment shadows plus final evaluation"
            ),
        },
        "execution": {
            "single_slurm_job": True,
            "single_allocation": True,
            "nested_sbatch_forbidden": True,
            "job_array_forbidden": True,
            "partition": "a100",
            "qos": "ecsgpu",
            "preemptible": False,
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
        "stages": [
            {"name": "preflight", "relative_dir": "stages/00-preflight"},
            {"name": "discovery", "relative_dir": "stages/01-discovery"},
            {"name": "discovery_analysis", "relative_dir": "stages/02-discovery-analysis"},
            {"name": "conditional_gate", "relative_dir": "stages/03-conditional-gate"},
            {"name": "held_out_confirmation", "relative_dir": "stages/04-confirmation"},
            {"name": "confirmation_analysis", "relative_dir": "stages/05-confirmation-analysis"},
        ],
        "resume_environment": {
            "DPAGGZO_ENV": str(environment),
            "DPAGGZO_OPT_MODEL_ROOT": str(model),
            "DPAGGZO_SQUAD_DATASET": str(squad),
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


def _verify_tree(record: Mapping[str, Any]) -> None:
    root = Path(record["path"])
    files = [root / row["path"] for row in record["files"]]
    if _tree_digest(root, files)["tree_sha256"] != record["tree_sha256"]:
        raise ValueError(f"asset tree changed: {root}")


def _verify(payload: Mapping[str, Any], repo: Path) -> None:
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise ValueError("unexpected manifest profile or schema")
    expected = payload["repository"]["source_tree"]["tree_sha256"]
    observed = _tree_digest(repo, _git_files(repo))["tree_sha256"]
    if observed != expected:
        raise ValueError("source snapshot tree hash changed")
    design = payload["design"]
    if design.get("discovery_anchors") != discovery_anchors():
        raise ValueError("discovery anchors changed")
    if design.get("discovery_pairs") != discovery_pairs():
        raise ValueError("discovery pairs/seeds changed")
    if design.get("confirmation_pairs") != confirmation_pairs():
        raise ValueError("held-out confirmation pairs/seeds changed")
    if design.get("discovery_adaptive_modes") != ["c_only", "joint"]:
        raise ValueError("discovery adaptive modes changed")
    execution = payload["execution"]
    expected_execution = {
        "single_slurm_job": True,
        "single_allocation": True,
        "nested_sbatch_forbidden": True,
        "job_array_forbidden": True,
        "partition": "a100",
        "gpus": 1,
        "cpus_per_task": 4,
        "memory_mib": 32768,
        "time_limit": "16:00:00",
        "signal_seconds": 3600,
        "lane_concurrency": 1,
    }
    for key, value in expected_execution.items():
        if execution.get(key) != value:
            raise ValueError(f"execution contract changed: {key}")
    for key in ("opt_1_3b", "squad", "python_environment"):
        _verify_tree(payload["assets"][key])


def _emit_lanes(payload: Mapping[str, Any], phase: str) -> None:
    if phase == "discovery":
        modes = ("fixed", *payload["design"]["discovery_adaptive_modes"])
        pairs = payload["design"]["discovery_pairs"]
        for pair in pairs:
            for mode in modes:
                seeds = pair["seeds"]
                print(
                    "\t".join(
                        str(value)
                        for value in (
                            f"{pair['relative_dir']}/{mode}",
                            mode,
                            pair["initial_C"],
                            pair["initial_eta"],
                            pair["steps"],
                            seeds["train_seed"],
                            seeds["direction_seed"],
                            seeds["sampler_seed"],
                            seeds["dp_noise_seed"],
                            seeds["oracle_seed"],
                        )
                    )
                )
    elif phase == "confirmation":
        raise ValueError("confirmation lanes require the discovery-selected control")
    else:
        raise ValueError("--emit-lanes must be discovery")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--python-environment", type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--get")
    parser.add_argument("--emit-lanes")
    parser.add_argument("--write-resume-env", type=Path)
    args = parser.parse_args()
    path = _manifest_path(args.output_root)
    if path.exists():
        payload = _load(path)
    else:
        required = (args.run_id, args.opt_model, args.squad, args.python_environment)
        if any(value is None for value in required):
            raise ValueError("new manifest requires run/assets/environment arguments")
        if _git(args.repo, "status", "--porcelain"):
            raise ValueError("source snapshot must be a clean committed checkout")
        payload = _payload(args)
        _atomic(path, payload)
    if args.verify_existing:
        _verify(payload, args.repo.resolve(strict=True))
    if args.get:
        value = _get(payload, args.get)
        print(
            json.dumps(value, separators=(",", ":"))
            if isinstance(value, (list, dict))
            else value
        )
    if args.emit_lanes:
        _emit_lanes(payload, args.emit_lanes)
    if args.write_resume_env:
        lines = [
            f"export {key}={json.dumps(str(value))}"
            for key, value in payload["resume_environment"].items()
        ]
        lines.extend(
            (
                f"export DPAGGZO_RUN_ID={json.dumps(str(payload['run_id']))}",
                f"export OUTPUT_ROOT={json.dumps(str(payload['execution']['output_root']))}",
            )
        )
        args.write_resume_env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.chmod(args.write_resume_env, 0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
