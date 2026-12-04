import pytest

from battery_dispatch.mdp import (
    CHARGES,
    REGIMES,
    feasible_actions,
    immediate_reward,
    policy,
    solve,
    sweep,
)


def zero_table():
    return {(c, x): 0.0 for c in CHARGES for x in REGIMES}


def as_list(V):
    # Order: (0,L), (0,H), (1,L), (1,H), (2,L), (2,H)
    return [V[(c, x)] for c in CHARGES for x in REGIMES]


def test_feasible_actions_respect_charge_limits():
    assert feasible_actions(0) == ["idle", "charge"]
    assert feasible_actions(1) == ["idle", "charge", "discharge"]
    assert feasible_actions(2) == ["idle", "discharge"]


def test_immediate_rewards_use_regime_price():
    assert immediate_reward("L", "charge") == -50
    assert immediate_reward("H", "discharge") == 150
    assert immediate_reward("H", "idle") == 0


def test_sweep_one_matches_hand_calculation():
    V1 = sweep(zero_table())
    assert as_list(V1) == pytest.approx([0, 0, 50, 150, 50, 150])


def test_sweep_two_matches_hand_calculation():
    V2 = sweep(sweep(zero_table()))
    assert as_list(V2) == pytest.approx([22, 0, 72, 150, 122, 258])


def test_converged_values_and_policy():
    V, sweeps = solve()
    assert sweeps == 160
    assert V[(0, "L")] == pytest.approx(169.07, abs=0.01)
    assert V[(0, "H")] == pytest.approx(123.37, abs=0.01)
    assert V[(1, "L")] == pytest.approx(230.56, abs=0.01)
    assert V[(1, "H")] == pytest.approx(273.37, abs=0.01)
    assert V[(2, "L")] == pytest.approx(280.56, abs=0.01)
    assert V[(2, "H")] == pytest.approx(384.48, abs=0.01)
    assert policy(V) == {
        (0, "L"): "charge",
        (0, "H"): "idle",
        (1, "L"): "charge",
        (1, "H"): "discharge",
        (2, "L"): "idle",
        (2, "H"): "discharge",
    }