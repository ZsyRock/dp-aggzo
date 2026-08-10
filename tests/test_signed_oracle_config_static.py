import ast
import math
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "opt" / "run_dpaggzo.py"
SHELL_PATH = ROOT / "opt" / "examples" / "dpaggzo.sh"


SIGNED_ORACLE_FIELDS = {
    "signed_oracle_enabled",
    "signed_oracle_steps",
    "signed_oracle_checkpoint_fractions",
    "signed_oracle_c_multipliers",
    "signed_oracle_loss_c_multipliers",
    "signed_oracle_eta_multipliers",
    "signed_oracle_num_noise_repeats",
    "signed_oracle_eval_num_batches",
    "signed_oracle_confirmatory_num_noise_repeats",
    "signed_oracle_confirmatory_eval_num_batches",
    "signed_oracle_confirmatory_seed",
    "signed_oracle_step_mode",
    "signed_oracle_num_bins",
    "signed_oracle_signed_release_repeats",
    "signed_oracle_finite_difference_radii",
    "signed_oracle_use_paired_noise",
    "signed_oracle_use_antithetic_noise",
    "signed_oracle_compute_quadratic_fit",
    "signed_oracle_simulate_noiseless_bins",
    "signed_oracle_simulate_noisy_release",
    "signed_oracle_compute_iid_proxy",
    "signed_oracle_output_dir",
    "signed_oracle_save_raw_scales",
    "signed_oracle_seed",
    "signed_oracle_cdf_projection",
    "signed_oracle_observation_sensitivity_multipliers",
}


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _argument_defaults() -> dict:
    tree = ast.parse(_source(RUN_PATH), filename=str(RUN_PATH))
    arguments = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OurArguments"
    )
    return {
        node.target.id: ast.literal_eval(node.value)
        for node in arguments.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in SIGNED_ORACLE_FIELDS
    }


def _config_helpers() -> dict:
    source = _source(RUN_PATH)
    tree = ast.parse(source, filename=str(RUN_PATH))
    names = {
        "_oracle_grid_values",
        "_signed_oracle_strict_positive_grid",
        "_signed_oracle_step_values",
        "_signed_oracle_fraction_values",
    }
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"math": math}
    exec(compile(module, str(RUN_PATH), "exec"), namespace)
    return namespace


def test_signed_oracle_defaults_are_complete_and_off() -> None:
    defaults = _argument_defaults()
    assert set(defaults) == SIGNED_ORACLE_FIELDS
    assert defaults["signed_oracle_enabled"] is False
    assert defaults["signed_oracle_save_raw_scales"] is False
    assert defaults["signed_oracle_num_bins"] == 40
    assert len(defaults["signed_oracle_loss_c_multipliers"].split(",")) == 14
    assert defaults["signed_oracle_confirmatory_num_noise_repeats"] == 400
    assert defaults["signed_oracle_confirmatory_eval_num_batches"] == 4
    assert defaults["signed_oracle_step_mode"] == "plain_directional_step"
    assert defaults["signed_oracle_use_paired_noise"] is True
    assert defaults["signed_oracle_use_antithetic_noise"] is True
    assert defaults["signed_oracle_cdf_projection"] is True


def test_signed_oracle_grid_parsers_reject_ambiguous_inputs() -> None:
    helpers = _config_helpers()
    positive_grid = helpers["_signed_oracle_strict_positive_grid"]
    step_values = helpers["_signed_oracle_step_values"]
    fraction_values = helpers["_signed_oracle_fraction_values"]

    assert positive_grid("grid", "0.25,1,4") == (0.25, 1.0, 4.0)
    assert step_values("0,10,99", 100) == (0, 10, 99)
    assert fraction_values("0,0.25,0.9") == (0.0, 0.25, 0.9)
    assert fraction_values("") == ()

    for invalid in ("", "0,1", "1,0.5", "1,1", "nan,1"):
        with pytest.raises((TypeError, ValueError)):
            positive_grid("grid", invalid)
    for invalid in ("1.5", "0,0", "10,2", "100"):
        with pytest.raises((TypeError, ValueError)):
            step_values(invalid, 100)
    for invalid in ("-0.1,0.5", "0,1", "0.5,0.25", "0.5,0.5", "nan"):
        with pytest.raises((TypeError, ValueError)):
            fraction_values(invalid)


def test_signed_oracle_enablement_has_non_private_and_scalar_guards() -> None:
    source = _source(RUN_PATH)
    start = source.index("if args.signed_oracle_enabled:")
    block = source[start : source.index("\n\ndef parse_args", start)]

    assert "not args.dpzero" in block
    assert 'args.trainer != "zo"' in block
    assert "args.n != 1" in block
    assert 'args.logging_mode != "diagnostic_non_private"' in block
    assert 'args.privacy_rng_mode != "reproducible_non_private"' in block
    assert "args.random_direction_seed < 0" in block
    assert "at least one explicit " in block
    assert "step or checkpoint fraction" in block
    assert "must be even with antithetic noise" in source
    assert "requires " in source
    assert "--signed_oracle_use_paired_noise" in source
    assert "Native-step results must be " in block
    assert "marked as learning-rate-dependent" in block
    assert "OWNER-ONLY " in block
    assert "NON-PRIVATE diagnostics" in block


def test_opt_shell_maps_every_signed_oracle_option_only_when_enabled() -> None:
    source = _source(SHELL_PATH)
    start = source.index('if [[ "$SIGNED_ORACLE_ENABLED" == "true" ]]')
    block = source[start : source.index('\necho "Tag:', start)]

    for field in sorted(SIGNED_ORACLE_FIELDS - {"signed_oracle_output_dir"}):
        cli = "--" + field
        assert cli in block
    assert '--signed_oracle_output_dir "$SIGNED_ORACLE_OUTPUT_DIR"' in block
    assert "SIGNED_ORACLE_ENABLED=${SIGNED_ORACLE_ENABLED:-false}" in source
    assert "SIGNED_ORACLE_NUM_BINS=${SIGNED_ORACLE_NUM_BINS:-40}" in source
    assert "SIGNED_ORACLE_SAVE_RAW_SCALES=${SIGNED_ORACLE_SAVE_RAW_SCALES:-false}" in source
    assert (
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS="
        "${SIGNED_ORACLE_CHECKPOINT_FRACTIONS-0,0.25,0.5,0.75,0.9}"
        in source
    )
    assert "${SIGNED_ORACLE_CHECKPOINT_FRACTIONS:-0,0.25" not in source


def test_opt_shell_preserves_an_explicitly_empty_checkpoint_fraction_value() -> None:
    assignment = next(
        line
        for line in _source(SHELL_PATH).splitlines()
        if line.startswith("SIGNED_ORACLE_CHECKPOINT_FRACTIONS=${")
    )

    def resolve(initializer: str) -> str:
        script = f"{initializer}\n{assignment}\nprintf '%s' \"$SIGNED_ORACLE_CHECKPOINT_FRACTIONS\""
        return subprocess.check_output(["bash", "-c", script], text=True)

    assert resolve("unset SIGNED_ORACLE_CHECKPOINT_FRACTIONS") == "0,0.25,0.5,0.75,0.9"
    assert resolve("SIGNED_ORACLE_CHECKPOINT_FRACTIONS=") == ""
    assert resolve("SIGNED_ORACLE_CHECKPOINT_FRACTIONS=0.5") == "0.5"
