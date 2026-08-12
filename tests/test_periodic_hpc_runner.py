from pathlib import Path


RUNNER = (
    Path(__file__).resolve().parents[1]
    / "hpc"
    / "andyhpc"
    / "run_periodic_signed_oracle_lane.sh"
)


def test_ceta_mode_is_not_shadowed_by_finetuning_mode() -> None:
    """Keep fixed/joint controller mode distinct from dpaggzo.sh's MODE=ft."""

    source = RUNNER.read_text(encoding="utf-8")
    assert "CETA_MODE=${2:?missing mode}" in source
    assert 'MODE=ft \\\n' in source
    assert 'ORACLE_CETA_MODE="$CETA_MODE"' in source
    assert 'ORACLE_CETA_MODE="$MODE"' not in source
