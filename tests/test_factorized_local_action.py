import math

import pytest
import torch

from dp_aggzo.factorized_local_action import (
    EmpiricalLossSurface,
    empirical_factorized_decision,
    surrogate_factorized_decision,
)


def _surface(loss_function):
    return EmpiricalLossSurface(
        {
            "threshold": c,
            "learning_rate": eta,
            "mean_loss": loss_function(c, eta),
        }
        for c in (8.0, 10.0, 12.5)
        for eta in (0.5, 1.0, 2.0)
    )


def test_empirical_factorized_actions_use_direct_local_loss_cells():
    surface = _surface(lambda c, eta: (math.log(c / 12.5)) ** 2 + (math.log(eta / 2.0)) ** 2)
    result = empirical_factorized_decision(
        surface,
        current_c=10.0,
        current_eta=1.0,
        c_factor=1.25,
        eta_factor=2.0,
        deadband=0.0,
    )
    assert result.c_only.c_action == "expand"
    assert result.c_only.eta_action == "hold"
    assert result.eta_only.c_action == "hold"
    assert result.eta_only.eta_action == "increase"
    assert (result.joint.c_action, result.joint.eta_action) == ("expand", "increase")
    assert all(
        row["lookup"] == "exact_saved_grid_point"
        for row in result.joint.alternatives
    )


def test_empirical_surface_interpolates_in_log_coordinates_without_extrapolation():
    surface = _surface(lambda c, eta: math.log(c) + 2.0 * math.log(eta))
    value, mode = surface.evaluate(math.sqrt(80.0), math.sqrt(2.0))
    assert value == pytest.approx(math.log(math.sqrt(80.0)) + math.log(2.0))
    assert mode == "bilinear_log_C_log_eta_interpolation"
    with pytest.raises(ValueError, match="outside empirical surface"):
        surface.evaluate(20.0, 1.0)


def test_surrogate_anchor_structurally_holds_eta_at_fixed_c():
    candidates = torch.linspace(0.25, 10.0, 40, dtype=torch.float64)
    first = 2.0 * candidates
    q_curve = 3.0 + candidates.square()
    result = surrogate_factorized_decision(
        candidates,
        first,
        q_curve,
        current_c=10.0,
        current_eta=1e-4,
        c_factor=1.25,
        eta_factor=2.0,
        deadband=0.0,
        source="test",
    )
    assert result.valid
    assert result.eta_only.eta_action == "hold"
    eta_rows = result.eta_only.alternatives
    hold = next(row for row in eta_rows if row["eta_action"] == "hold")
    assert float(hold["objective"]) == pytest.approx(result.eta_only.best_objective)


def test_surrogate_decrease_and_expand_are_symmetric_log_actions():
    candidates = torch.linspace(0.25, 10.0, 40, dtype=torch.float64)
    # At the anchor, kappa is positive.  Larger A at C/f makes the lower C
    # preferable and therefore yields a directly identified decrease.
    first_decrease = torch.ones(40, dtype=torch.float64)
    first_decrease[-9] = 3.0  # C=8 for K=40 and C_t=10.
    q_curve = torch.ones(40, dtype=torch.float64)
    decrease = surrogate_factorized_decision(
        candidates,
        first_decrease,
        q_curve,
        current_c=10.0,
        current_eta=1.0,
        c_factor=1.25,
        eta_factor=2.0,
        deadband=0.0,
    )
    assert decrease.c_only.c_action == "decrease"
    assert decrease.c_only.target_c == pytest.approx(8.0)
    assert not decrease.c_only.expand_is_exploration_heuristic

    first_expand = torch.ones(40, dtype=torch.float64)
    first_expand[-1] = 3.0
    expand = surrogate_factorized_decision(
        candidates,
        first_expand,
        q_curve,
        current_c=10.0,
        current_eta=1.0,
        c_factor=1.25,
        eta_factor=2.0,
        deadband=0.0,
    )
    assert expand.c_only.c_action == "expand"
    assert expand.c_only.target_c == pytest.approx(12.5)
    assert expand.c_only.expand_is_exploration_heuristic


def test_surrogate_fails_closed_on_weak_anchor_or_invalid_required_bin():
    candidates = torch.linspace(0.25, 10.0, 40, dtype=torch.float64)
    first = torch.ones(40, dtype=torch.float64)
    first[-1] = 0.0
    q_curve = torch.ones(40, dtype=torch.float64)
    weak = surrogate_factorized_decision(
        candidates,
        first,
        q_curve,
        current_c=10.0,
        current_eta=1.0,
        c_factor=1.25,
        eta_factor=2.0,
    )
    assert not weak.valid
    assert weak.reason == "anchor_first_moment_too_small"
    assert weak.joint.c_action == "hold"

    first[-1] = 1.0
    valid = torch.ones(40, dtype=torch.bool)
    valid[-9] = False
    invalid = surrogate_factorized_decision(
        candidates,
        first,
        q_curve,
        current_c=10.0,
        current_eta=1.0,
        c_factor=1.25,
        eta_factor=2.0,
        valid_mask=valid,
    )
    assert not invalid.valid
    assert invalid.reason == "invalid_required_moment"


def test_strict_validation_of_bin_alignment_and_action_factors():
    candidates = torch.linspace(0.25, 10.0, 40, dtype=torch.float64)
    first = torch.ones_like(candidates)
    q_curve = torch.ones_like(candidates)
    with pytest.raises(ValueError, match="does not contain required"):
        surrogate_factorized_decision(
            candidates,
            first,
            q_curve,
            current_c=10.0,
            current_eta=1.0,
            c_factor=1.3,
            eta_factor=2.0,
        )
    with pytest.raises(ValueError, match="must exceed one"):
        surrogate_factorized_decision(
            candidates,
            first,
            q_curve,
            current_c=10.0,
            current_eta=1.0,
            c_factor=1.0,
            eta_factor=2.0,
        )
