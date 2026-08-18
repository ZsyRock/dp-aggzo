#!/usr/bin/env python3
"""Offline, read-only readiness checks for DP-AggZO HPC runs.

The preflight intentionally does not download models or datasets, create cache
directories, or write resolved manifests.  It exits non-zero when a required
check fails; warnings are informational unless promoted with a ``--require-*``
flag.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Importing repository modules must not create __pycache__ in a fresh checkout.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# These are the experiment-critical pins in environments.yml.  Keeping the
# small list explicit makes an unexpected environment drift visible before a
# long allocation is consumed.
EXPECTED_PYTHON = "3.9.18"
CORE_DEPENDENCIES: Tuple[Tuple[str, str], ...] = (
    ("torch", "2.4.0+cu121"),
    ("transformers", "4.28.1"),
    ("datasets", "2.16.1"),
    ("accelerate", "0.17.1"),
    ("opacus", "1.4.0"),
    ("numpy", "1.26.3"),
    ("scipy", "1.11.4"),
    ("scikit-learn", "1.3.2"),
    ("PyYAML", "6.0.1"),
)
STATUS_PASS = "pass"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"


@dataclass(frozen=True)
class CheckResult:
    """One stable, JSON-serializable preflight result."""

    name: str
    status: str
    message: str
    details: Optional[Mapping[str, Any]] = None


def _result(
    name: str,
    status: str,
    message: str,
    details: Optional[Mapping[str, Any]] = None,
) -> CheckResult:
    if status not in {STATUS_PASS, STATUS_WARN, STATUS_FAIL}:
        raise ValueError("invalid preflight status: {}".format(status))
    return CheckResult(name=name, status=status, message=message, details=details)


def check_python_version(version: Optional[str] = None) -> CheckResult:
    """Require the exact Python pin used to build the experiment environment."""

    actual = version or platform.python_version()
    if actual == EXPECTED_PYTHON:
        return _result(
            "python_version",
            STATUS_PASS,
            "Python {} matches environments.yml".format(actual),
        )
    return _result(
        "python_version",
        STATUS_FAIL,
        "Python {} does not match required {}".format(actual, EXPECTED_PYTHON),
        {"expected": EXPECTED_PYTHON, "actual": actual},
    )


def check_dependency_versions(version_getter=None) -> List[CheckResult]:
    """Check exact installed distribution versions without importing them."""

    getter = version_getter or importlib.metadata.version
    results: List[CheckResult] = []
    for distribution, expected in CORE_DEPENDENCIES:
        check_name = "dependency:{}".format(distribution)
        try:
            actual = getter(distribution)
        except importlib.metadata.PackageNotFoundError:
            results.append(
                _result(
                    check_name,
                    STATUS_FAIL,
                    "{} is not installed (required {})".format(distribution, expected),
                    {"expected": expected, "actual": None},
                )
            )
            continue
        except Exception as exc:  # pragma: no cover - defensive metadata boundary
            results.append(
                _result(
                    check_name,
                    STATUS_FAIL,
                    "could not inspect {}: {}".format(distribution, exc),
                    {"expected": expected, "actual": None},
                )
            )
            continue

        if actual == expected:
            results.append(
                _result(
                    check_name,
                    STATUS_PASS,
                    "{}=={}".format(distribution, actual),
                )
            )
        else:
            results.append(
                _result(
                    check_name,
                    STATUS_FAIL,
                    "{}=={}; required {}".format(distribution, actual, expected),
                    {"expected": expected, "actual": actual},
                )
            )
    return results


def check_dp_aggzo_import(repo_root: Path = REPO_ROOT) -> CheckResult:
    """Import the repository package and reject a stale external installation."""

    try:
        module = importlib.import_module("dp_aggzo")
        module_path = Path(module.__file__ or "").resolve()
        module_path.relative_to(repo_root.resolve())
    except (ImportError, OSError, ValueError) as exc:
        return _result(
            "dp_aggzo_import",
            STATUS_FAIL,
            "could not import dp_aggzo from this checkout: {}".format(exc),
        )
    return _result(
        "dp_aggzo_import",
        STATUS_PASS,
        "loaded {}".format(module_path),
        {"module_path": str(module_path)},
    )


def check_roberta_frontend_import(
    repo_root: Path = REPO_ROOT, module_importer=None
) -> CheckResult:
    """Import the actual RoBERTa entry point and custom Trainer without downloads.

    The legacy frontend imports ``src`` as a top-level package, so its launch
    directory must be at the front of ``sys.path`` for this smoke check to
    exercise the same module graph as ``python run_aggzo.py``.
    """

    root = repo_root.resolve()
    roberta_root = (root / "roberta").resolve()
    expected_paths = {
        "run_aggzo": roberta_root / "run_aggzo.py",
        "src.dptrainer_aggzo": roberta_root / "src" / "dptrainer_aggzo.py",
    }
    for module_name, expected_path in expected_paths.items():
        if not expected_path.is_file():
            return _result(
                "roberta_frontend_import",
                STATUS_FAIL,
                "missing {} at {}".format(module_name, expected_path),
                {"module": module_name, "expected_path": str(expected_path)},
            )

    importer = module_importer or importlib.import_module
    path_text = str(roberta_root)
    inserted_path = not sys.path or sys.path[0] != path_text
    if inserted_path:
        sys.path.insert(0, path_text)
    loaded_paths: Dict[str, str] = {}
    try:
        for module_name, expected_path in expected_paths.items():
            module = importer(module_name)
            module_path = Path(getattr(module, "__file__", "") or "").resolve()
            if module_path != expected_path.resolve():
                raise ImportError(
                    "{} resolved to {}, expected {}".format(
                        module_name, module_path, expected_path
                    )
                )
            loaded_paths[module_name] = str(module_path)
    except Exception as exc:
        return _result(
            "roberta_frontend_import",
            STATUS_FAIL,
            "could not import the RoBERTa frontend/custom Trainer: {}: {}".format(
                type(exc).__name__, exc
            ),
            {
                "roberta_root": str(roberta_root),
                "exception_type": type(exc).__name__,
            },
        )
    finally:
        if inserted_path:
            try:
                sys.path.remove(path_text)
            except ValueError:  # pragma: no cover - defensive against import hooks
                pass

    return _result(
        "roberta_frontend_import",
        STATUS_PASS,
        "loaded RoBERTa entry point and custom Trainer from this checkout",
        {"module_paths": loaded_paths},
    )


def _resolve_config_paths(config_paths: Sequence[Path], repo_root: Path) -> List[Path]:
    if config_paths:
        candidates: Iterable[Path] = config_paths
    else:
        config_root = repo_root / "configs" / "roberta"
        candidates = sorted(
            list(config_root.glob("*.yaml")) + list(config_root.glob("*.yml"))
        )

    resolved: List[Path] = []
    seen = set()
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else repo_root / candidate
        path = path.resolve()
        if path not in seen:
            resolved.append(path)
            seen.add(path)
    return resolved


def check_configs(
    config_paths: Sequence[Path], repo_root: Path = REPO_ROOT
) -> Tuple[List[CheckResult], List[Tuple[Path, Mapping[str, Any]]]]:
    """Strictly parse configs without creating manifests or output directories."""

    paths = _resolve_config_paths(config_paths, repo_root)
    if not paths:
        return (
            [
                _result(
                    "paired_configs",
                    STATUS_FAIL,
                    "no paired YAML configs were found",
                )
            ],
            [],
        )

    try:
        from dp_aggzo.paired import PairConfigError, load_pair_config
    except ImportError as exc:
        return (
            [
                _result(
                    "paired_configs",
                    STATUS_FAIL,
                    "config parser import failed: {}".format(exc),
                )
            ],
            [],
        )

    results: List[CheckResult] = []
    parsed: List[Tuple[Path, Mapping[str, Any]]] = []
    for path in paths:
        check_name = "config:{}".format(path.name)
        try:
            config = load_pair_config(path)
            workdir = (repo_root / config["launcher"]["workdir"]).resolve()
            wrapper = (workdir / config["launcher"]["wrapper"]).resolve()
            workdir.relative_to(repo_root.resolve())
            wrapper.relative_to(workdir)
            if not workdir.is_dir():
                raise PairConfigError(
                    "launcher workdir does not exist: {}".format(workdir)
                )
            if not wrapper.is_file():
                raise PairConfigError(
                    "launcher wrapper does not exist: {}".format(wrapper)
                )
        except (OSError, PairConfigError, KeyError, ValueError) as exc:
            results.append(
                _result(check_name, STATUS_FAIL, "invalid config: {}".format(exc))
            )
            continue

        parsed.append((path, config))
        results.append(
            _result(
                check_name,
                STATUS_PASS,
                "valid {} pair (baseline, slaclip)".format(
                    config["experiment"]["base_algorithm"]
                ),
                {
                    "path": str(path),
                    "task": config["experiment"]["task"],
                    "num_directions": config["zeroth_order"]["num_directions"],
                    "logging_mode": config["runtime"]["logging_mode"],
                },
            )
        )
    return results, parsed


def check_cuda(require_cuda: bool, torch_module=None) -> CheckResult:
    """Inspect CUDA visibility; absence is optional unless explicitly required."""

    try:
        torch = torch_module or importlib.import_module("torch")
    except (ImportError, OSError) as exc:
        return _result(
            "cuda",
            STATUS_FAIL,
            "torch could not be imported for CUDA inspection: {}".format(exc),
        )

    try:
        available = bool(torch.cuda.is_available())
        compiled_cuda = getattr(getattr(torch, "version", None), "cuda", None)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not available:
            status = STATUS_FAIL if require_cuda else STATUS_WARN
            qualifier = "required" if require_cuda else "not required by this check"
            return _result(
                "cuda",
                status,
                "CUDA is not available ({})".format(qualifier),
                {
                    "torch_cuda": compiled_cuda,
                    "CUDA_VISIBLE_DEVICES": visible,
                    "device_count": 0,
                },
            )

        device_count = int(torch.cuda.device_count())
        device_names = [
            torch.cuda.get_device_name(index) for index in range(device_count)
        ]
    except Exception as exc:  # pragma: no cover - depends on driver failure modes
        return _result(
            "cuda",
            STATUS_FAIL,
            "CUDA inspection failed: {}".format(exc),
        )

    return _result(
        "cuda",
        STATUS_PASS,
        "CUDA {} available on {} visible device(s)".format(
            compiled_cuda or "runtime", device_count
        ),
        {
            "torch_cuda": compiled_cuda,
            "CUDA_VISIBLE_DEVICES": visible,
            "device_count": device_count,
            "device_names": device_names,
        },
    )


def _required_data_files(task: str, run_test: bool) -> Tuple[str, ...]:
    if task.upper() == "MNLI":
        names = ["train.tsv", "dev_matched.tsv"]
        if run_test:
            names.append("test_matched.tsv")
        return tuple(names)

    tabular_tsv_tasks = {
        "COLA",
        "MRPC",
        "QNLI",
        "QQP",
        "RTE",
        "SNLI",
        "SST-2",
        "STS-B",
        "WNLI",
    }
    extension = "tsv" if task.upper() in tabular_tsv_tasks else "csv"
    names = ["train.{}".format(extension), "dev.{}".format(extension)]
    if run_test:
        names.append("test.{}".format(extension))
    return tuple(names)


def check_roberta_data(
    parsed_configs: Sequence[Tuple[Path, Mapping[str, Any]]],
    repo_root: Path = REPO_ROOT,
    data_root: Optional[Path] = None,
    require_data: bool = False,
) -> List[CheckResult]:
    """Check each config's exact few-shot directory without reading examples."""

    root = (
        data_root.resolve()
        if data_root is not None
        else (repo_root / "roberta" / "data" / "k-shot-1k-test").resolve()
    )
    roberta_configs = [
        item for item in parsed_configs if item[1]["backend"] == "roberta"
    ]
    if not roberta_configs:
        return [
            _result(
                "roberta_data",
                STATUS_WARN,
                "no valid RoBERTa configs were available for a data check",
                {"data_root": str(root)},
            )
        ]

    missing_status = STATUS_FAIL if require_data else STATUS_WARN
    results: List[CheckResult] = []
    for config_path, config in roberta_configs:
        experiment = config["experiment"]
        seeds = config["seeds"]
        runtime = config["runtime"]
        expected_dir = (
            root
            / str(experiment["task"])
            / "{}-{}".format(experiment["num_k_shot"], seeds["model_and_data"])
        )
        required_files = _required_data_files(
            str(experiment["task"]), bool(runtime["run_test"])
        )
        check_name = "roberta_data:{}".format(config_path.name)
        if not expected_dir.is_dir():
            results.append(
                _result(
                    check_name,
                    missing_status,
                    "missing data directory {}".format(expected_dir),
                    {
                        "path": str(expected_dir),
                        "required": list(required_files),
                    },
                )
            )
            continue

        missing_files: List[str] = []
        for filename in required_files:
            path = expected_dir / filename
            try:
                present = path.is_file() and path.stat().st_size > 0
            except OSError:
                present = False
            if not present:
                missing_files.append(filename)

        if missing_files:
            results.append(
                _result(
                    check_name,
                    missing_status,
                    "data directory is missing non-empty files: {}".format(
                        ", ".join(missing_files)
                    ),
                    {
                        "path": str(expected_dir),
                        "required": list(required_files),
                        "missing": missing_files,
                    },
                )
            )
        else:
            results.append(
                _result(
                    check_name,
                    STATUS_PASS,
                    "found {} with required train/eval data".format(expected_dir),
                    {
                        "path": str(expected_dir),
                        "required": list(required_files),
                    },
                )
            )
    return results


def _nearest_existing_parent(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def check_cache_environment(env: Optional[Mapping[str, str]] = None) -> CheckResult:
    """Report Hugging Face/Torch cache placement without creating anything."""

    environ = dict(os.environ if env is None else env)
    cache_keys = (
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "HF_DATASETS_CACHE",
        "TORCH_HOME",
    )
    configured = {key: environ[key] for key in cache_keys if environ.get(key)}
    context = {
        "configured": configured,
        "HF_ENDPOINT": environ.get("HF_ENDPOINT"),
        "HF_HUB_OFFLINE": environ.get("HF_HUB_OFFLINE"),
        "TRANSFORMERS_OFFLINE": environ.get("TRANSFORMERS_OFFLINE"),
    }
    if not configured:
        return _result(
            "cache_environment",
            STATUS_WARN,
            "no explicit HF/Torch cache paths; set HF_HOME and "
            "HF_DATASETS_CACHE to persistent HPC storage",
            context,
        )

    problems: List[str] = []
    for key, raw_path in configured.items():
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            problems.append("{} is relative".format(key))
            continue
        if path.exists() and not path.is_dir():
            problems.append("{} is not a directory".format(key))
            continue
        parent = _nearest_existing_parent(path)
        if not parent.is_dir() or not os.access(str(parent), os.W_OK | os.X_OK):
            problems.append("{} has no writable existing parent".format(key))

    if problems:
        context["problems"] = problems
        return _result(
            "cache_environment",
            STATUS_FAIL,
            "; ".join(problems),
            context,
        )
    return _result(
        "cache_environment",
        STATUS_PASS,
        "explicit cache paths are configured: {}".format(", ".join(sorted(configured))),
        context,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run offline, read-only checks before allocating a full "
            "DP-AggZO experiment."
        )
    )
    parser.add_argument(
        "configs",
        nargs="*",
        type=Path,
        help=(
            "paired YAML configs to validate (default: every YAML file in "
            "configs/roberta)"
        ),
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="fail instead of warn when CUDA is unavailable",
    )
    parser.add_argument(
        "--require-roberta-data",
        action="store_true",
        help="fail instead of warn when configured RoBERTa data is absent",
    )
    parser.add_argument(
        "--roberta-data-root",
        type=Path,
        default=None,
        help=(
            "directory containing TASK/K-SEED data trees; this only changes "
            "the preflight lookup and does not rewrite launcher paths"
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit one machine-readable JSON document",
    )
    return parser


def run_preflight(args: argparse.Namespace) -> List[CheckResult]:
    repo_root = args.repo_root.resolve()
    results: List[CheckResult] = [check_python_version()]
    results.extend(check_dependency_versions())
    results.append(check_dp_aggzo_import(repo_root))
    results.append(check_roberta_frontend_import(repo_root))
    config_results, parsed_configs = check_configs(args.configs, repo_root)
    results.extend(config_results)
    results.append(check_cuda(args.require_cuda))
    data_root = (
        args.roberta_data_root.expanduser().resolve()
        if args.roberta_data_root is not None
        else None
    )
    results.extend(
        check_roberta_data(
            parsed_configs,
            repo_root=repo_root,
            data_root=data_root,
            require_data=args.require_roberta_data,
        )
    )
    results.append(check_cache_environment())
    return results


def _summary(results: Sequence[CheckResult]) -> Dict[str, int]:
    return {
        status: sum(result.status == status for result in results)
        for status in (STATUS_PASS, STATUS_WARN, STATUS_FAIL)
    }


def render_results(results: Sequence[CheckResult], as_json: bool) -> None:
    summary = _summary(results)
    if as_json:
        print(
            json.dumps(
                {
                    "ready": summary[STATUS_FAIL] == 0,
                    "summary": summary,
                    "checks": [asdict(result) for result in results],
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        return

    for result in results:
        print(
            "[{:<4}] {}: {}".format(result.status.upper(), result.name, result.message)
        )
    print(
        "SUMMARY pass={pass_count} warn={warn_count} fail={fail_count}".format(
            pass_count=summary[STATUS_PASS],
            warn_count=summary[STATUS_WARN],
            fail_count=summary[STATUS_FAIL],
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_preflight(args)
    render_results(results, as_json=args.json)
    return 1 if any(result.status == STATUS_FAIL for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
