"""
Tests for the MILP encoding: the MILP value must coincide with the direct evaluation of the
robust semantics in robust_semantics.py. Run with `python test_str_milp.py` (or pytest).
"""

import cvxpy as cp
import numpy as np

import planning
import robust_semantics
import str_milp
from stl import Always, And, Eventually, Or, Predicate, Until, box, horizon

TOL = 1e-6
TOL_MIP = 1e-4  # for optimal values of MILPs with decision-variable signals (solver MIP gap)


def solve(expr, constraints):
    cp.Problem(cp.Maximize(expr), constraints).solve(solver=str_milp.SOLVER)
    return float(expr.value)


def test_big_m_min_max():
    rng = np.random.default_rng(0)
    for _ in range(10):
        c = rng.normal(size=5)
        M = c.max() - c.min()
        d, _, constraints = str_milp.big_m_min(c, M)
        assert abs(solve(d, constraints) - c.min()) < TOL
        d, _, constraints = str_milp.big_m_max(c, M)
        assert abs(solve(d, constraints) - c.max()) < TOL


def test_predicate_is_worst_case_signed_distance():
    rng = np.random.default_rng(1)
    mu = box([-1, -1], [1, 1])
    x = rng.normal(scale=0.5, size=(7, 2))
    for dt_max in (0, 1, 2):
        for semantics in str_milp.SEMANTICS:  # both semantics coincide on a single predicate
            values, _ = str_milp.robustness(mu, x, t=3, dt_max=dt_max, semantics=semantics)
            assert np.allclose(values, robust_semantics.robustness(mu, x, 3, dt_max), atol=TOL)


def test_scalar_eventually_example():
    # Scalar signal x(t) = 2 for t in {5, 6}, 0 otherwise; mu = (x >= 1); phi = F_[5;6] mu
    # (Example 5.1 of an earlier draft; the uniform semantics are no longer part of the paper).
    x = np.zeros((8, 1))
    x[5:7] = 2
    phi = Eventually(Predicate([[-1.0]], [-1.0]), 5, 6)
    # At level 0, (x, 0) satisfies phi with margin 1. At level 1 the independent semantics are conservative:
    # every window time can be shifted onto a sample with x = 0, so the value is negative, i.e. rho_phi(x, 0) = {(1, 0)}.
    values, _ = str_milp.robustness(phi, x, 0, dt_max=1, semantics="independent")
    assert abs(values[0] - 1) < TOL and values[1] < 0
    assert np.allclose(values, robust_semantics.robustness(phi, x, 0, 1, "independent"), atol=TOL)
    # The uniform semantics recover STR_phi(x, 0) = {(1, 1)}.
    values, encoder = str_milp.robustness(phi, x, 0, dt_max=1, semantics="uniform")
    assert np.allclose(values, [1, 1], atol=TOL)
    assert np.allclose(values, robust_semantics.robustness(phi, x, 0, 1, "uniform"), atol=TOL)
    assert encoder.worst_delay(t=0).tolist() in ([-1], [0], [1])  # all delays attain the minimum here


def test_worst_delay_is_reported():
    x = np.zeros((5, 1))
    x[1] = -3  # the predicate x >= 0 is violated when sampled at time 1
    mu = Predicate([[-1.0]], [0.0])
    for semantics in str_milp.SEMANTICS:
        values, encoder = str_milp.robustness(mu, x, t=2, dt_max=1, semantics=semantics)
        assert np.allclose(values, [0, -3], atol=TOL)
        assert encoder.worst_delay(mu, 2).tolist() == [1]
        assert encoder.worst_delay(mu, 2, dt=0).tolist() == [0]


def random_formula(rng, depth):
    """Random formula over 2D box predicates with small intervals."""
    if depth == 0 or rng.random() < 0.3:
        center = rng.uniform(-2, 2, size=2)
        return box(center - rng.uniform(0.5, 2, size=2), center + rng.uniform(0.5, 2, size=2))
    sub = lambda: random_formula(rng, depth - 1)
    a = int(rng.integers(0, 3))
    b = a + int(rng.integers(0, 3))
    match rng.integers(5):
        case 0:
            return And(sub(), sub())
        case 1:
            return Or(sub(), sub())
        case 2:
            return Always(sub(), a, b)
        case 3:
            return Eventually(sub(), a, b)
        case _:
            return Until(sub(), sub(), a, b)


def count_binaries(encoder):
    variables = {v for c in encoder.constraints for v in c.variables()}
    return sum(v.size for v in variables if v.attributes["boolean"])


def test_random_formulas_match_robust_semantics():
    rng = np.random.default_rng(2)
    for trial in range(30):
        phi = random_formula(rng, depth=3)
        dt_max = int(rng.integers(0, 2))
        t = dt_max
        T = t + horizon(phi) + dt_max + 1
        x = np.cumsum(rng.normal(scale=0.3, size=(T, 2)), axis=0)
        values = {}
        for semantics in str_milp.SEMANTICS:
            expected = robust_semantics.robustness(phi, x, t, dt_max, semantics)
            values[semantics], exact = str_milp.robustness(phi, x, t, dt_max, semantics=semantics)
            assert np.allclose(values[semantics], expected, atol=TOL), f"trial {trial} ({semantics}): {values[semantics]} vs {expected}"
            assert np.all(np.diff(values[semantics]) <= TOL)  # envelopes are nonincreasing in dt
            # Maximising the relaxed encoding gives the same values with fewer binary variables.
            relaxed_values, relaxed = str_milp.robustness(phi, x, t, dt_max, semantics=semantics, relax_minima=True)
            assert np.allclose(relaxed_values, expected, atol=TOL), f"trial {trial} ({semantics}, relaxed): {relaxed_values} vs {expected}"
            assert count_binaries(relaxed) < count_binaries(exact)
        # The uniform semantics are never more conservative than the independent ones.
        assert np.all(values["uniform"] >= values["independent"] - TOL), f"trial {trial}: {values}"


def test_relaxed_encoding_is_sound_underapproximation():
    # Without maximisation, the relaxed r* can only be constrained from below up to the true value (Theorem 4.6).
    rng = np.random.default_rng(3)
    phi = Until(box([-1, -1], [1, 1]), Or(box([0, 0], [2, 2]), box([-2, -2], [0, 0])), 1, 3)
    x = np.cumsum(rng.normal(scale=0.3, size=(horizon(phi) + 3, 2)), axis=0)
    expected = robust_semantics.robustness(phi, x, 1, 1)[1]
    for bound, feasible in ((expected - 0.1, True), (expected + 0.1, False)):
        encoder = str_milp.STREncoder(x, 1, relax_minima=True)
        s = encoder.encode(phi, 1)
        problem = cp.Problem(cp.Minimize(0), encoder.constraints + [s[1] >= bound])
        problem.solve(solver=str_milp.SOLVER)
        assert (problem.status == cp.OPTIMAL) == feasible
    try:
        encoder.worst_delay(t=1)
        assert False, "worst_delay must be unavailable in the relaxed encoding"
    except ValueError:
        pass


def test_partial_support_predicates_share_delays():
    # Predicates on a subset of the coordinates: delays on the other coordinates are irrelevant and shared.
    rng = np.random.default_rng(5)
    on_first_two = Predicate(np.hstack([np.vstack([np.eye(2), -np.eye(2)]), np.zeros((4, 1))]), [1, 1, 1, 1])
    on_last = Predicate([[0, 0, -1.0]], [0.0])
    phi = Or(Always(on_first_two, 0, 2), Eventually(on_last, 1, 3))
    x = np.cumsum(rng.normal(scale=0.4, size=(9, 3)), axis=0)
    for semantics in str_milp.SEMANTICS:
        values, encoder = str_milp.robustness(phi, x, 2, 2, semantics=semantics)
        assert np.allclose(values, robust_semantics.robustness(phi, x, 2, 2, semantics), atol=TOL)
    # 3 coordinates, dt_max = 2: 125 delays, but only 25 distinct shifted samples for a predicate on two coordinates
    distinct = {key for key in encoder._distances if key[0] is on_first_two}
    assert len(distinct) <= 25 * 3  # per time in the always window
    assert encoder.worst_delay(on_first_two, 2).shape == (3,)


def test_face_bounds_contain_face_values():
    rng = np.random.default_rng(4)
    mu = box([0, 0], [3, 2])
    lo, hi = np.array([-2.0, -2.0]), np.array([4.0, 3.0])
    lower, upper = str_milp.face_bounds(mu, lo, hi)
    for z in rng.uniform(lo, hi, size=(100, 2)):
        assert np.all(lower - TOL <= mu.face_values(z)) and np.all(mu.face_values(z) <= upper + TOL)
    assert np.allclose(upper - lower, [6, 5, 6, 5])  # every face value varies by the box width along its normal


def test_planning_meets_lower_bound_and_matches_monitoring():
    # Planar integrator x(k+1) = x(k) + u(k), |u_i| <= 1: reach the goal box robustly within the window.
    safe, goal = box([-1, -1], [6, 6]), box([3, 3], [5, 5])
    phi = And(Always(safe, 0, 6), Eventually(goal, 3, 6))
    A, B = np.eye(2), np.eye(2)
    bounds = dict(x_bounds=([-1, -1], [6, 6]), u_bounds=([-1, -1], [1, 1]))
    lower = np.array([0.5, 0.25])
    for semantics in str_milp.SEMANTICS:
        metrics = {}
        for relax in (False, True):
            result = planning.plan(phi, A, B, [0, 0], 1, lower_bound=lower, semantics=semantics, relax_minima=relax, **bounds)
            assert np.allclose(result.x[1:], result.x[:-1] + result.u, atol=TOL)  # dynamics hold
            assert np.all(result.envelope >= lower - TOL_MIP)  # lower bound met
            assert abs(result.f - np.min(result.envelope - lower)) < TOL_MIP  # f* equals the recomputed metric
            metrics[relax] = result.f
        assert abs(metrics[False] - metrics[True]) < TOL_MIP  # relaxed minima give the same optimum
    # Initial window form (52b): the given states precede the task and are reproduced exactly.
    window_init = np.array([[0.0, 0.0], [0.5, 0.0]])
    result = planning.plan(phi, A, B, window_init, 1, lower_bound=0.0, **bounds)
    assert result.t0 == 1 and result.k0 == 1
    assert np.allclose(result.x[:2], window_init, atol=TOL)
    assert np.allclose(result.x[2:], result.x[1:-1] + result.u, atol=TOL)


def test_planning_reports_infeasible_lower_bound():
    goal = box([10, 10], [11, 11])  # unreachable with |u_i| <= 1 in 3 steps
    phi = Eventually(goal, 0, 3)
    try:
        planning.plan(phi, np.eye(2), np.eye(2), [0, 0], 0, lower_bound=0.0, x_bounds=([-1, -1], [12, 12]), u_bounds=([-1, -1], [1, 1]))
        assert False, "an unreachable goal must be reported"
    except RuntimeError:
        pass


if __name__ == "__main__":
    tests = [f for name, f in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"{test.__name__}: ok")
