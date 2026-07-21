import importlib.metadata
import importlib.util
import json
import sys
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "hpc_preflight.py"
SLURM_TEMPLATE = ROOT / "scripts" / "slurm" / "run_paired.sbatch"


def _load_preflight_module():
    spec = importlib.util.spec_from_file_location("hpc_preflight", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


preflight = _load_preflight_module()


def test_dependency_versions_require_exact_pins():
    expected = dict(preflight.CORE_DEPENDENCIES)

    matching = preflight.check_dependency_versions(expected.__getitem__)
    assert all(result.status == preflight.STATUS_PASS for result in matching)

    drifted = dict(expected)
    drifted["transformers"] = "99.0.0"
    results = preflight.check_dependency_versions(drifted.__getitem__)
    transformer = next(
        result for result in results if result.name == "dependency:transformers"
    )
    assert transformer.status == preflight.STATUS_FAIL
    assert transformer.details == {"expected": "4.28.1", "actual": "99.0.0"}


def test_missing_dependency_is_a_failure():
    def missing(_distribution):
        raise importlib.metadata.PackageNotFoundError

    results = preflight.check_dependency_versions(missing)
    assert all(result.status == preflight.STATUS_FAIL for result in results)


def test_roberta_frontend_import_checks_entrypoint_and_custom_trainer(tmp_path):
    roberta_root = tmp_path / "roberta"
    trainer_path = roberta_root / "src" / "dptrainer_aggzo.py"
    trainer_path.parent.mkdir(parents=True)
    entrypoint_path = roberta_root / "run_aggzo.py"
    entrypoint_path.write_text("# entrypoint\n", encoding="utf-8")
    trainer_path.write_text("# trainer\n", encoding="utf-8")
    modules = {
        "run_aggzo": SimpleNamespace(__file__=str(entrypoint_path)),
        "src.dptrainer_aggzo": SimpleNamespace(__file__=str(trainer_path)),
    }
    calls = []

    def import_module(name):
        calls.append(name)
        return modules[name]

    original_path = list(sys.path)
    result = preflight.check_roberta_frontend_import(
        tmp_path, module_importer=import_module
    )

    assert result.status == preflight.STATUS_PASS
    assert calls == ["run_aggzo", "src.dptrainer_aggzo"]
    assert result.details["module_paths"] == {
        name: str(Path(module.__file__).resolve()) for name, module in modules.items()
    }
    assert sys.path == original_path


def test_roberta_frontend_import_reports_dependency_or_api_failure(tmp_path):
    roberta_root = tmp_path / "roberta"
    trainer_path = roberta_root / "src" / "dptrainer_aggzo.py"
    trainer_path.parent.mkdir(parents=True)
    (roberta_root / "run_aggzo.py").write_text("# entrypoint\n", encoding="utf-8")
    trainer_path.write_text("# trainer\n", encoding="utf-8")

    def broken_import(_name):
        raise ImportError("incompatible transformers API")

    result = preflight.check_roberta_frontend_import(
        tmp_path, module_importer=broken_import
    )

    assert result.status == preflight.STATUS_FAIL
    assert result.name == "roberta_frontend_import"
    assert "incompatible transformers API" in result.message
    assert result.details["exception_type"] == "ImportError"


class _FakeCuda:
    def __init__(self, available):
        self.available = available

    def is_available(self):
        return self.available

    def device_count(self):
        return 1 if self.available else 0

    def get_device_name(self, _index):
        return "Fake GPU"


class _FakeTorch:
    class version:
        cuda = "12.1"

    def __init__(self, available):
        self.cuda = _FakeCuda(available)


def test_cuda_can_warn_or_fail_when_unavailable():
    warning = preflight.check_cuda(False, torch_module=_FakeTorch(False))
    failure = preflight.check_cuda(True, torch_module=_FakeTorch(False))
    available = preflight.check_cuda(True, torch_module=_FakeTorch(True))

    assert warning.status == preflight.STATUS_WARN
    assert failure.status == preflight.STATUS_FAIL
    assert available.status == preflight.STATUS_PASS
    assert available.details["device_names"] == ["Fake GPU"]


def _parsed_mnli_config(run_test=False):
    return (
        Path("example.yaml"),
        {
            "backend": "roberta",
            "experiment": {"task": "MNLI", "num_k_shot": 512},
            "seeds": {"model_and_data": 42},
            "runtime": {"run_test": run_test},
        },
    )


def test_roberta_data_can_warn_or_fail_without_writing(tmp_path):
    parsed = [_parsed_mnli_config()]
    warning = preflight.check_roberta_data(
        parsed, data_root=tmp_path, require_data=False
    )
    failure = preflight.check_roberta_data(
        parsed, data_root=tmp_path, require_data=True
    )

    assert warning[0].status == preflight.STATUS_WARN
    assert failure[0].status == preflight.STATUS_FAIL
    assert not (tmp_path / "MNLI").exists()


def test_roberta_data_requires_nonempty_files(tmp_path):
    data_dir = tmp_path / "MNLI" / "512-42"
    data_dir.mkdir(parents=True)
    (data_dir / "train.tsv").write_text("train\n", encoding="utf-8")
    (data_dir / "dev_matched.tsv").write_text("dev\n", encoding="utf-8")

    result = preflight.check_roberta_data(
        [_parsed_mnli_config()], data_root=tmp_path, require_data=True
    )[0]

    assert result.status == preflight.STATUS_PASS


def test_repository_configs_parse_read_only():
    paths = [ROOT / "configs" / "roberta" / "mnli_dpaggzo_n64.yaml"]
    results, parsed = preflight.check_configs(paths, ROOT)

    assert [result.status for result in results] == [preflight.STATUS_PASS]
    assert parsed[0][1]["experiment"]["base_algorithm"] == "dpaggzo"


def test_cache_environment_is_a_hint_and_json_is_batch_friendly(tmp_path, capsys):
    warning = preflight.check_cache_environment({})
    configured = preflight.check_cache_environment({"HF_HOME": str(tmp_path)})
    assert warning.status == preflight.STATUS_WARN
    assert configured.status == preflight.STATUS_PASS

    preflight.render_results([configured], as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is True
    assert payload["summary"] == {"pass": 1, "warn": 0, "fail": 0}


def test_slurm_template_runs_exact_pair_arms_without_cluster_modules():
    text = SLURM_TEMPLATE.read_text(encoding="utf-8")

    assert "#SBATCH --array=0-1" in text
    assert "METHODS=(baseline slaclip)" in text
    assert '--only "$METHOD"' in text
    assert "flock -x" in text
    assert "--dry-run" in text
    assert "conda activate" in text
    assert "--require-cuda" in text
    assert "--require-roberta-data" in text
    assert "module load" not in text
