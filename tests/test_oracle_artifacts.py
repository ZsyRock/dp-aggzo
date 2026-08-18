import json
import stat
from pathlib import Path

import pytest
import torch

from dp_aggzo.oracle_artifacts import (
    PRIVACY_CLASSIFICATION,
    SnapshotVerificationError,
    save_oracle_snapshot,
    verify_snapshot,
)


def test_snapshot_is_published_atomically_with_complete_inventory(tmp_path) -> None:
    expected_target = (
        tmp_path / "oracle_checkpoints" / "state-step-000125-early"
    )

    def save_model(model_dir: Path) -> None:
        assert not expected_target.exists()
        (model_dir / "weights.bin").write_bytes(b"model-weights")
        (model_dir / "trainer_state.json").write_text(
            '{"global_step": 125}\n', encoding="utf-8"
        )

    snapshot = save_oracle_snapshot(
        tmp_path,
        state_step=125,
        label="early",
        state_semantics="pre_update_parameters_after_124_committed_steps",
        reuse_mode="frozen_counterfactual_evaluation_only",
        metadata={"run_id": "pilot-001", "git_commit": "abc123"},
        model_saver=save_model,
        tensors={
            "coefficients.pt": torch.tensor([[1.0, -2.0]]),
            "nested/noises": {"standard_normal": torch.tensor([0.25, -0.5])},
        },
        json_artifacts={"analysis/candidates": {"multipliers": [0.25, 0.5, 1, 1.5, 2]}},
        text_artifacts={"NOTES.md": "Frozen oracle checkpoint.\n"},
    )

    assert snapshot == expected_target
    assert (snapshot / "COMPLETE").is_file()
    report = verify_snapshot(snapshot)
    assert report["ok"] is True
    assert report["state_step"] == 125
    assert report["reuse_mode"] == "frozen_counterfactual_evaluation_only"

    metadata = json.loads((snapshot / "METADATA.json").read_text(encoding="utf-8"))
    assert metadata["privacy_classification"] == PRIVACY_CLASSIFICATION
    assert metadata["state_step"] == 125
    assert metadata["state_semantics"].startswith("pre_update")
    assert metadata["contains_exact_private_training_statistics"] is True

    manifest = json.loads((snapshot / "MANIFEST.json").read_text(encoding="utf-8"))
    recorded_files = {item["path"] for item in manifest["files"]}
    assert {
        "METADATA.json",
        "NOTES.md",
        "analysis/candidates.json",
        "coefficients.pt",
        "model/trainer_state.json",
        "model/weights.bin",
        "nested/noises.pt",
    } == recorded_files
    assert len(manifest["inventory_sha256"]) == 64
    completion = json.loads((snapshot / "COMPLETE").read_text(encoding="utf-8"))
    assert len(completion["manifest_sha256"]) == 64


def test_snapshot_recursively_enforces_owner_only_permissions(tmp_path) -> None:
    def save_model(model_dir: Path) -> None:
        nested = model_dir / "shard"
        nested.mkdir(mode=0o755)
        weights = nested / "weights.bin"
        weights.write_bytes(b"weights")
        weights.chmod(0o644)

    snapshot = save_oracle_snapshot(
        tmp_path,
        state_step=1,
        label="permissions",
        state_semantics="post_update",
        model_saver=save_model,
        json_artifacts={"reports/summary": {"mse": 1.0}},
    )

    for path in [snapshot, *snapshot.rglob("*")]:
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode == (0o700 if path.is_dir() else 0o600)
    assert verify_snapshot(snapshot)["ok"] is True


def test_existing_snapshot_is_never_overwritten(tmp_path) -> None:
    arguments = {
        "state_step": 10,
        "label": "middle",
        "state_semantics": "pre_update",
    }
    snapshot = save_oracle_snapshot(tmp_path, **arguments)
    original_manifest = (snapshot / "MANIFEST.json").read_bytes()
    callback_called = False

    def should_not_run(_model_dir: Path) -> None:
        nonlocal callback_called
        callback_called = True

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        save_oracle_snapshot(tmp_path, model_saver=should_not_run, **arguments)

    assert callback_called is False
    assert (snapshot / "MANIFEST.json").read_bytes() == original_manifest
    assert verify_snapshot(snapshot)["ok"] is True


def test_verify_snapshot_detects_payload_tampering_and_incompletion(tmp_path) -> None:
    snapshot = save_oracle_snapshot(
        tmp_path,
        state_step=50,
        label="tamper",
        state_semantics="post_update",
        text_artifacts={"notes.txt": "original"},
    )
    (snapshot / "notes.txt").write_text("modified", encoding="utf-8")
    (snapshot / "notes.txt").chmod(0o600)

    with pytest.raises(SnapshotVerificationError, match="payload (size|sha256)"):
        verify_snapshot(snapshot)

    incomplete = save_oracle_snapshot(
        tmp_path,
        state_step=51,
        label="incomplete",
        state_semantics="post_update",
    )
    (incomplete / "COMPLETE").unlink()
    with pytest.raises(SnapshotVerificationError, match="incomplete"):
        verify_snapshot(incomplete)


def test_callback_failure_leaves_no_target_or_temporary_directory(tmp_path) -> None:
    def fail_after_partial_write(model_dir: Path) -> None:
        (model_dir / "partial.bin").write_bytes(b"partial")
        raise RuntimeError("simulated saver failure")

    with pytest.raises(RuntimeError, match="simulated saver failure"):
        save_oracle_snapshot(
            tmp_path,
            state_step=75,
            label="failure",
            state_semantics="pre_update",
            model_saver=fail_after_partial_write,
        )

    checkpoint_root = tmp_path / "oracle_checkpoints"
    assert not (checkpoint_root / "state-step-000075-failure").exists()
    assert list(checkpoint_root.glob(".state-step-000075-failure.tmp-*")) == []


def test_reserved_metadata_cannot_hide_analysis_only_semantics(tmp_path) -> None:
    with pytest.raises(ValueError, match="privacy_classification"):
        save_oracle_snapshot(
            tmp_path,
            state_step=1,
            label="unsafe",
            state_semantics="pre_update",
            metadata={"privacy_classification": "dp_safe"},
        )
