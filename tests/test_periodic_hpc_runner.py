from pathlib import Path


RUNNER = (
    Path(__file__).resolve().parents[1]
    / "hpc"
    / "andyhpc"
    / "run_periodic_signed_oracle_lane.sh"
)
SBATCH = RUNNER.with_name("periodic-signed-oracle-a100.sbatch")


def test_ceta_mode_is_not_shadowed_by_finetuning_mode() -> None:
    """Keep fixed/joint controller mode distinct from dpaggzo.sh's MODE=ft."""

    source = RUNNER.read_text(encoding="utf-8")
    assert "CETA_MODE=${2:?missing mode}" in source
    assert 'MODE=ft \\\n' in source
    assert 'ORACLE_CETA_MODE="$CETA_MODE"' in source
    assert 'ORACLE_CETA_MODE="$MODE"' not in source


def test_each_srun_cannot_consume_the_remaining_lane_manifest() -> None:
    """The loop reads lanes from stdin, so every child must get /dev/null."""

    source = SBATCH.read_text(encoding="utf-8")
    loop_start = source.index("while IFS=$'\\t' read -r relative")
    loop_end = source.index('done <"$PLAN"', loop_start)
    loop = source[loop_start:loop_end]
    assert loop.count("srun ") == 1
    assert "--input=/dev/null" in loop


def test_single_allocation_walltime_matches_measured_lane_runtime() -> None:
    """Thirty measured 12.9-minute lanes fit in the 12-hour allocation."""

    source = SBATCH.read_text(encoding="utf-8")
    assert "#SBATCH --time=12:00:00" in source
