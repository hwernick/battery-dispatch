
"""Value iteration for the toy battery MDP.

State: (charge, regime). Charge is in MWh (0, 1 or 2). Regime is "L" or "H".
Actions: "idle", "charge" (+1 MWh), "discharge" (-1 MWh), within charge limits.
Reward: money earned by discharging, minus money spent charging.
Regime changes independently of the action: it stays put with probability p_stay.
"""

MAX_CHARGE = 2
CHARGES = list(range(MAX_CHARGE + 1))
REGIMES = ["L", "H"]
OTHER = {"L": "H", "H": "L"}

DEFAULT_GAMMA = 0.9
DEFAULT_P_STAY = 0.7
DEFAULT_PRICES = {"L": 50.0, "H": 150.0}


def feasible_actions(charge):
    """Actions allowed at this charge level."""
    actions = ["idle"]
    if charge < MAX_CHARGE:
        actions.append("charge")
    if charge > 0:
        actions.append("discharge")
    return actions


def immediate_reward(regime, action, prices=DEFAULT_PRICES):
    """Money earned or spent in one step, before any future value."""
    if action == "idle":
        return 0.0
    if action == "charge":
        return -prices[regime]
    return prices[regime]  # discharge


def landing_charge(charge, action):
    """Charge level after taking the action."""
    return {"idle": charge, "charge": charge + 1, "discharge": charge - 1}[action]


def expected_next_value(V, next_charge, regime, p_stay=DEFAULT_P_STAY):
    """Expected value of the next state, starting in regime and landing at next_charge."""
    return (p_stay * V[(next_charge, regime)]
            + (1 - p_stay) * V[(next_charge, OTHER[regime])])


def action_totals(V, charge, regime, gamma=DEFAULT_GAMMA,
                  p_stay=DEFAULT_P_STAY, prices=DEFAULT_PRICES):
    """Bellman total for each feasible action in one state."""
    totals = {}
    for action in feasible_actions(charge):
        c_next = landing_charge(charge, action)
        totals[action] = (immediate_reward(regime, action, prices)
                          + gamma * expected_next_value(V, c_next, regime, p_stay))
    return totals


def sweep(V, gamma=DEFAULT_GAMMA, p_stay=DEFAULT_P_STAY, prices=DEFAULT_PRICES):
    """One full pass: new values for every state, computed from the old table."""
    new_V = {}
    for c in CHARGES:
        for x in REGIMES:
            new_V[(c, x)] = max(action_totals(V, c, x, gamma, p_stay, prices).values())
    return new_V


def solve(gamma=DEFAULT_GAMMA, p_stay=DEFAULT_P_STAY, prices=DEFAULT_PRICES,
          max_sweeps=500, tol=1e-6, verbose=False):
    """Run value iteration until the largest change is below tol.

    Returns (V, sweeps): the value table and the number of sweeps used.
    """
    V = {(c, x): 0.0 for c in CHARGES for x in REGIMES}
    if verbose:
        print_header()
    for k in range(1, max_sweeps + 1):
        new_V = sweep(V, gamma, p_stay, prices)
        biggest_change = max(abs(new_V[s] - V[s]) for s in V)
        V = new_V
        if verbose and (k <= 5 or k % 10 == 0 or biggest_change < tol):
            print_row(k, V)
        if biggest_change < tol:
            return V, k
    raise RuntimeError(f"Value iteration did not converge in {max_sweeps} sweeps.")


def policy(V, gamma=DEFAULT_GAMMA, p_stay=DEFAULT_P_STAY, prices=DEFAULT_PRICES):
    """Best action in each state. Ties go to the action listed first in feasible_actions."""
    best = {}
    for c in CHARGES:
        for x in REGIMES:
            totals = action_totals(V, c, x, gamma, p_stay, prices)
            best[(c, x)] = max(totals, key=totals.get)
    return best


def print_header():
    labels = [f"({c},{x})" for c in CHARGES for x in REGIMES]
    print(f"{'sweep':>6}  " + "".join(f"{label:>11}" for label in labels))


def print_row(k, V):
    row = "".join(f"{V[(c, x)]:11.2f}" for c in CHARGES for x in REGIMES)
    print(f"{k:>6}  {row}")


def print_policy(V, gamma=DEFAULT_GAMMA, p_stay=DEFAULT_P_STAY, prices=DEFAULT_PRICES):
    names = {"L": "low", "H": "high"}
    print("\nBest action in each state:")
    for (c, x), action in policy(V, gamma, p_stay, prices).items():
        print(f"  {c} MWh, {names[x]} regime  ->  {action}")


if __name__ == "__main__":
    V, sweeps = solve(verbose=True)
    print(f"\nConverged after {sweeps} sweeps.")
    print_policy(V)