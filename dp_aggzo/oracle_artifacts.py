"""Immutable, owner-only snapshots for non-private oracle experiments.

These snapshots may contain exact, unclipped training statistics.  They are
therefore deliberately separate from normal DP-safe run artifacts and are
always labelled as analysis-only.  A snapshot is assembled in a sibling
temporary directory and only becomes visible at its final name after its
payload, integrity manifest, and completion marker have all been written.

The helper records model files, but it does not infer that they are sufficient
for a faithful training resume.  Callers must state the snapshot semantics and
may use ``reuse_mode`` to describe the supported use (for example, frozen
counterfactual evaluation only).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Union

import torch


PRIVACY_CLASSIFICATION = (
    "analysis_only_contains_exact_private_training_statistics"
)
DEFAULT_REUSE_MODE = "frozen_analysis_only_not_resume_certified"

_LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RESERVED_PAYLOAD_NAMES = {"METADATA.json", "MANIFEST.json", "COMPLETE"}


class SnapshotVerificationError(RuntimeError):
    """Raised when an oracle snapshot is incomplete or fails integrity checks."""


PathLike = Union[str, os.PathLike[str]]
ModelSaver = Callable[[Path], None]


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        rendered = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("snapshot JSON values must be finite and serializable") from exc
    return rendered.encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    payload = _canonical_json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("xb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(payload)
        handle.write(b"\n")


def _write_text(path: Path, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError("text artifact values must be strings")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_real_directory(path: Path, *, create: bool = False) -> None:
    if create:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        raise ValueError(f"directory does not exist: {path}") from None
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        raise ValueError(f"expected a real directory, not a symlink: {path}")
    path.chmod(0o700)


def _normalize_artifact_name(name: str, *, suffix: Optional[str]) -> Path:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact names must be non-empty strings")
    candidate = Path(name)
    if suffix is not None and candidate.suffix == "":
        candidate = candidate.with_suffix(suffix)
    if candidate.is_absolute() or any(
        part in {"", ".", ".."} for part in candidate.parts
    ):
        raise ValueError(f"artifact path must be a safe relative path: {name!r}")
    if candidate.parts[0] == "model" or candidate.as_posix() in _RESERVED_PAYLOAD_NAMES:
        raise ValueError(f"artifact path is reserved: {candidate.as_posix()}")
    return candidate


def _payload_path(root: Path, name: str, *, suffix: Optional[str]) -> Path:
    relative = _normalize_artifact_name(name, suffix=suffix)
    destination = root.joinpath(*relative.parts)
    if destination.exists() or os.path.lexists(destination):
        raise FileExistsError(f"duplicate snapshot artifact: {relative.as_posix()}")
    return destination


def _enforce_owner_only(root: Path) -> None:
    """Reject links/special files and recursively set directory/file modes."""

    root_mode = root.lstat().st_mode
    if stat.S_ISLNK(root_mode) or not stat.S_ISDIR(root_mode):
        raise ValueError("snapshot root must be a real directory")
    for current, directory_names, file_names in os.walk(root, followlinks=False):
        current_path = Path(current)
        current_path.chmod(0o700)
        for directory_name in directory_names:
            directory = current_path / directory_name
            mode = directory.lstat().st_mode
            if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                raise ValueError(
                    f"snapshot contains a linked or special directory: {directory}"
                )
            directory.chmod(0o700)
        for file_name in file_names:
            file_path = current_path / file_name
            mode = file_path.lstat().st_mode
            if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                raise ValueError(
                    f"snapshot contains a linked or special file: {file_path}"
                )
            file_path.chmod(0o600)


def _inventory(root: Path) -> tuple[list[Dict[str, Any]], list[str]]:
    files = []
    directories = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ValueError(f"snapshot contains a symbolic link: {relative}")
        if stat.S_ISDIR(mode):
            directories.append(relative)
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"snapshot contains a special file: {relative}")
        if relative in {"MANIFEST.json", "COMPLETE"}:
            continue
        files.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return files, directories


def _remove_partial_tree(path: Path) -> None:
    if not os.path.lexists(path):
        return

    def _repair_permissions_and_retry(function, target, _error_info) -> None:
        os.chmod(target, 0o700)
        function(target)

    shutil.rmtree(path, onerror=_repair_permissions_and_retry)


def save_oracle_snapshot(
    output_dir: PathLike,
    *,
    state_step: int,
    label: str,
    state_semantics: str,
    metadata: Optional[Mapping[str, Any]] = None,
    reuse_mode: str = DEFAULT_REUSE_MODE,
    model_saver: Optional[ModelSaver] = None,
    tensors: Optional[Mapping[str, Any]] = None,
    json_artifacts: Optional[Mapping[str, Any]] = None,
    text_artifacts: Optional[Mapping[str, str]] = None,
) -> Path:
    """Atomically save an immutable analysis snapshot.

    ``output_dir`` is the run directory.  The returned path is
    ``output_dir/oracle_checkpoints/state-step-NNNNNN-label``.  ``model_saver``
    receives a freshly-created ``model`` directory and may write model weights,
    trainer state, RNG state, or other backend-specific state beneath it.

    Tensor, JSON, and text mappings use safe relative filenames as keys.  A
    missing ``.pt`` or ``.json`` suffix is added for tensor and JSON entries;
    text paths are used verbatim.  The callback and all artifact writers finish
    before the directory is atomically renamed to its final path.  Existing
    snapshot names are never intentionally overwritten.
    """

    if isinstance(state_step, bool) or not isinstance(state_step, int):
        raise TypeError("state_step must be an integer")
    if state_step < 0:
        raise ValueError("state_step must be non-negative")
    if not isinstance(label, str) or not _LABEL_PATTERN.fullmatch(label):
        raise ValueError(
            "label must start with an alphanumeric character and contain only "
            "letters, digits, '.', '_', or '-'"
        )
    if not isinstance(state_semantics, str) or not state_semantics.strip():
        raise ValueError("state_semantics must be a non-empty string")
    if not isinstance(reuse_mode, str) or not reuse_mode.strip():
        raise ValueError("reuse_mode must be a non-empty string")
    if model_saver is not None and not callable(model_saver):
        raise TypeError("model_saver must be callable")

    supplied_metadata = dict(metadata or {})
    enforced_metadata = {
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "state_semantics": state_semantics,
        "state_step": state_step,
        "reuse_mode": reuse_mode,
    }
    for key, required_value in enforced_metadata.items():
        if key in supplied_metadata and supplied_metadata[key] != required_value:
            raise ValueError(
                f"metadata.{key} conflicts with the required value {required_value!r}"
            )
    if "created_at_utc" in supplied_metadata:
        raise ValueError("metadata.created_at_utc is managed by the snapshot writer")

    run_dir = Path(output_dir)
    _ensure_real_directory(run_dir, create=True)
    checkpoint_root = run_dir / "oracle_checkpoints"
    _ensure_real_directory(checkpoint_root, create=True)

    snapshot_name = f"state-step-{state_step:06d}-{label}"
    target = checkpoint_root / snapshot_name
    if os.path.lexists(target):
        raise FileExistsError(f"refusing to overwrite existing snapshot: {target}")

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{snapshot_name}.tmp-", dir=checkpoint_root)
    )
    temporary.chmod(0o700)

    try:
        resolved_metadata = dict(supplied_metadata)
        resolved_metadata.update(enforced_metadata)
        resolved_metadata.update(
            {
                "schema_version": 1,
                "snapshot_name": snapshot_name,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "contains_exact_private_training_statistics": True,
            }
        )
        _write_json(temporary / "METADATA.json", resolved_metadata)

        if model_saver is not None:
            model_directory = temporary / "model"
            model_directory.mkdir(mode=0o700)
            model_saver(model_directory)

        if tensors is not None:
            if not isinstance(tensors, Mapping):
                raise TypeError("tensors must be a mapping from filenames to values")
            for name, value in tensors.items():
                destination = _payload_path(temporary, name, suffix=".pt")
                destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                torch.save(value, destination)
                destination.chmod(0o600)

        if json_artifacts is not None:
            if not isinstance(json_artifacts, Mapping):
                raise TypeError(
                    "json_artifacts must be a mapping from filenames to JSON values"
                )
            for name, value in json_artifacts.items():
                destination = _payload_path(temporary, name, suffix=".json")
                _write_json(destination, value)

        if text_artifacts is not None:
            if not isinstance(text_artifacts, Mapping):
                raise TypeError(
                    "text_artifacts must be a mapping from filenames to strings"
                )
            for name, value in text_artifacts.items():
                destination = _payload_path(temporary, name, suffix=None)
                _write_text(destination, value)

        _enforce_owner_only(temporary)
        file_inventory, directory_inventory = _inventory(temporary)
        inventory_sha256 = hashlib.sha256(
            _canonical_json_bytes(file_inventory)
        ).hexdigest()
        manifest = {
            "schema_version": 1,
            "snapshot_name": snapshot_name,
            "privacy_classification": PRIVACY_CLASSIFICATION,
            "metadata_file": "METADATA.json",
            "files": file_inventory,
            "directories": directory_inventory,
            "inventory_sha256": inventory_sha256,
        }
        manifest_path = temporary / "MANIFEST.json"
        _write_json(manifest_path, manifest)
        manifest_sha256 = _sha256_file(manifest_path)

        # COMPLETE is deliberately the final file created inside the snapshot.
        _write_json(
            temporary / "COMPLETE",
            {
                "schema_version": 1,
                "snapshot_name": snapshot_name,
                "manifest_file": "MANIFEST.json",
                "manifest_sha256": manifest_sha256,
            },
        )
        _enforce_owner_only(temporary)

        # Recheck immediately before the atomic publication.  os.rename is
        # atomic for sibling directories on the same filesystem.
        if os.path.lexists(target):
            raise FileExistsError(f"refusing to overwrite existing snapshot: {target}")
        os.rename(temporary, target)
        return target
    except BaseException:
        _remove_partial_tree(temporary)
        raise


def verify_snapshot(snapshot_dir: PathLike) -> Dict[str, Any]:
    """Verify completion, owner-only modes, inventory, and content hashes.

    Returns a compact verification report on success and raises
    :class:`SnapshotVerificationError` for incomplete or modified snapshots.
    This protects against accidental corruption; it is not a cryptographic
    signature against an attacker who can rewrite both payload and manifest.
    """

    root = Path(snapshot_dir)

    def fail(message: str) -> None:
        raise SnapshotVerificationError(message)

    try:
        root_mode = root.lstat().st_mode
    except FileNotFoundError:
        fail(f"snapshot does not exist: {root}")
    if stat.S_ISLNK(root_mode) or not stat.S_ISDIR(root_mode):
        fail("snapshot path is not a real directory")
    if stat.S_IMODE(root_mode) != 0o700:
        fail("snapshot directory is not owner-only mode 0700")

    complete_path = root / "COMPLETE"
    manifest_path = root / "MANIFEST.json"
    metadata_path = root / "METADATA.json"
    for required in (complete_path, manifest_path, metadata_path):
        if not required.is_file() or required.is_symlink():
            fail(f"snapshot is incomplete: missing {required.name}")

    try:
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SnapshotVerificationError("snapshot control JSON is unreadable") from exc

    if complete.get("schema_version") != 1 or manifest.get("schema_version") != 1:
        fail("unsupported snapshot schema version")
    if complete.get("manifest_file") != "MANIFEST.json":
        fail("completion marker names an unexpected manifest")
    actual_manifest_sha256 = _sha256_file(manifest_path)
    if complete.get("manifest_sha256") != actual_manifest_sha256:
        fail("manifest sha256 does not match the completion marker")
    if complete.get("snapshot_name") != root.name:
        fail("completion marker snapshot name does not match directory name")
    if manifest.get("snapshot_name") != root.name:
        fail("manifest snapshot name does not match directory name")
    if manifest.get("privacy_classification") != PRIVACY_CLASSIFICATION:
        fail("manifest has an invalid privacy classification")

    expected_files = manifest.get("files")
    expected_directories = manifest.get("directories")
    if not isinstance(expected_files, list) or not isinstance(
        expected_directories, list
    ):
        fail("manifest inventory is malformed")
    try:
        expected_inventory_sha256 = hashlib.sha256(
            _canonical_json_bytes(expected_files)
        ).hexdigest()
    except TypeError as exc:
        raise SnapshotVerificationError("manifest inventory is malformed") from exc
    if manifest.get("inventory_sha256") != expected_inventory_sha256:
        fail("manifest inventory sha256 is invalid")

    actual_file_names = set()
    actual_directory_names = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            fail(f"snapshot contains a symbolic link: {relative}")
        if stat.S_ISDIR(mode):
            if stat.S_IMODE(mode) != 0o700:
                fail(f"directory is not owner-only mode 0700: {relative}")
            actual_directory_names.add(relative)
        elif stat.S_ISREG(mode):
            if stat.S_IMODE(mode) != 0o600:
                fail(f"file is not owner-only mode 0600: {relative}")
            if relative not in {"MANIFEST.json", "COMPLETE"}:
                actual_file_names.add(relative)
        else:
            fail(f"snapshot contains a special file: {relative}")

    if actual_directory_names != set(expected_directories):
        fail("snapshot directory inventory does not match the manifest")

    indexed_paths = set()
    total_bytes = 0
    for record in expected_files:
        if not isinstance(record, dict):
            fail("manifest file record is malformed")
        relative = record.get("path")
        size_bytes = record.get("size_bytes")
        digest = record.get("sha256")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or any(part in {"", ".", ".."} for part in Path(relative).parts)
            or isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes < 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or relative in indexed_paths
        ):
            fail("manifest file record is malformed")
        indexed_paths.add(relative)
        path = root.joinpath(*Path(relative).parts)
        if not path.is_file() or path.is_symlink():
            fail(f"manifest payload is missing: {relative}")
        actual_size = path.stat().st_size
        if actual_size != size_bytes:
            fail(f"payload size does not match manifest: {relative}")
        if _sha256_file(path) != digest:
            fail(f"payload sha256 does not match manifest: {relative}")
        total_bytes += actual_size

    if actual_file_names != indexed_paths:
        fail("snapshot file inventory does not match the manifest")

    if metadata.get("privacy_classification") != PRIVACY_CLASSIFICATION:
        fail("metadata has an invalid privacy classification")
    if metadata.get("contains_exact_private_training_statistics") is not True:
        fail("metadata does not acknowledge exact private training statistics")
    if not isinstance(metadata.get("state_semantics"), str) or not metadata[
        "state_semantics"
    ].strip():
        fail("metadata state_semantics is missing")
    state_step = metadata.get("state_step")
    if (
        isinstance(state_step, bool)
        or not isinstance(state_step, int)
        or state_step < 0
    ):
        fail("metadata state_step is invalid")
    expected_prefix = f"state-step-{state_step:06d}-"
    if not root.name.startswith(expected_prefix):
        fail("metadata state_step does not match the snapshot directory")
    if not isinstance(metadata.get("reuse_mode"), str) or not metadata[
        "reuse_mode"
    ].strip():
        fail("metadata reuse_mode is missing")

    return {
        "ok": True,
        "snapshot_path": str(root),
        "snapshot_name": root.name,
        "state_step": state_step,
        "state_semantics": metadata["state_semantics"],
        "reuse_mode": metadata["reuse_mode"],
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "file_count": len(indexed_paths),
        "total_bytes": total_bytes,
        "manifest_sha256": actual_manifest_sha256,
        "metadata": metadata,
    }


__all__ = [
    "DEFAULT_REUSE_MODE",
    "PRIVACY_CLASSIFICATION",
    "SnapshotVerificationError",
    "save_oracle_snapshot",
    "verify_snapshot",
]
