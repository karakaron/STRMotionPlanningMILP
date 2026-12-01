"""
Motion planning with spatiotemporal robustness guarantees under LTI dynamics, Problem 1 and Section 6
of the paper.

The signal is replaced by decision variables x(k), k in [0; T-1], and u(k), subject to the dynamics
x(k+1) = A x(k) + B u(k). The MILP encoding of Section 4 is applied to these variables and
the scalar robustness metric (16),

    f* = min over dt in [0; dt_max] of  r*_phi(t0, dt) - lower_bound(dt),

where lower_bound(dt) is the prescribed lower bound rho_bar^phi(dt) on the envelope, is maximised subject to
f* >= 0, optionally together with a stage cost, see problem (52) of Corollary 6.1. With a constant
lower_bound = epsilon this is problem (53) of Corollary 6.2, up to the constant epsilon in the objective.

Indexing: the task starts at index t0 = dt_max of the planned signal, so that the dt_max samples
preceding it exist for the shifted signals. Two forms of initial condition are supported, see (52b)
and the discussion of (18b) in Section 3:
  x_init of shape (dt_max + 1, n): the states on the window preceding the task are given, and the
      dynamics act from the task start on;
  x_init of shape (n,): only the first state is given, the dynamics act from index 0 on, and the
      window preceding the task is planned as well.

Usage:
    result = plan(formula, A, B, x_init, dt_max, lower_bound=[0.5, 0.3], x_bounds=(lo, hi), u_bounds=(lo, hi))
    result.x, result.u, result.f, result.envelope
"""

import time
import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

import robust_semantics
from stl import horizon
from str_milp import SOLVER, STREncoder


@dataclass
class Plan:
    x: np.ndarray  # planned states, shape (T, n); the task starts at index t0
    u: np.ndarray  # planned inputs, shape (T - 1 - k0, m): u[k] drives x[k0 + k] to x[k0 + k + 1]
    t0: int  # index of the task start
    k0: int  # first index at which the dynamics act
    f: float  # robustness metric f* of (52), i.e. the scalarization (16), achieved by the plan
    envelope: np.ndarray  # rho_phi(x, t0)(dt), dt in [0; dt_max]: exact if exact_envelope, else the MILP values r*_phi(t0, dt)
    exact_envelope: bool  # whether envelope was recomputed exactly from the planned x (the MILP values are a lower bound with relax_minima)
    encoder: STREncoder
    problem: cp.Problem


def plan(
    formula,
    A,
    B,
    x_init,
    dt_max,
    lower_bound=0.0,
    x_bounds=None,
    maximize_STR=True,
    stage_cost=None,
    u_bounds=None,
    semantics="independent",
    relax_minima=False,
    solver=SOLVER,
    exact_envelope=False,
    solver_options=None,
    cost_scale=1.0
):
    """
    Solve the planning problem (52) and return a Plan.

    lower_bound: desired STR lower bound per level dt (array of length dt_max + 1) or one constant (problem (53)).
    x_bounds: (lower, upper) box bounds on the states; required, the big-M constants are derived from them.
    stage_cost: optional callable (x_k, u_k) -> convex cvxpy expression J(x(k), u(k)), summed over the inputs.
    u_bounds: optional (lower, upper) box bounds on the inputs.
    solver_options: dict of solver parameters passed on to cvxpy's solve, e.g. {"MIPGap": 0.1} for Gurobi. Every
        feasible point meets the robustness lower bound (52e)-(52f), so a relative gap only affects the stage cost.
        A limit such as {"TimeLimit": 60} (or the deterministic "WorkLimit") returns the best plan found when
        it is hit, with a warning stating the remaining gap (Plan.problem.solver_stats.extra_stats.MIPGap).
    exact_envelope: recompute Plan.envelope from the planned trajectory with robust_semantics.robustness, which
        enumerates all (2 dt + 1)^n delays and can dominate the run time for large n and dt_max. With False,
        Plan.envelope holds the MILP values r*_phi(t0, dt): these equal the envelope without relax_minima and are
        a lower bound on it with relax_minima (the metric f* is unaffected).
    The remaining arguments are those of str_milp.STREncoder. Raises RuntimeError if no trajectory
    meets the lower bound or if a solver limit was hit before any feasible plan was found. With
    relax_minima the MILP values of the envelope may be underestimates at
    levels that do not attain f*, which is why Plan.envelope is recomputed exactly by default.
    """
    A, B = np.atleast_2d(np.asarray(A, dtype=float)), np.atleast_2d(np.asarray(B, dtype=float))
    n, m = B.shape
    x_init = np.asarray(x_init, dtype=float).reshape(-1, n)
    k0 = x_init.shape[0] - 1  # given states occupy indices 0..k0
    assert k0 in (0, dt_max), "x_init must hold either one state or the dt_max + 1 states preceding the task"
    if x_bounds is None:
        raise ValueError("x_bounds = (lower, upper) are required: the big-M constants are derived from them")

    t0 = dt_max
    T = t0 + horizon(formula) + dt_max + 1
    x = cp.Variable((T, n))
    u = cp.Variable((T - 1 - k0, m))

    constraints = [x[: k0 + 1] == x_init]  # (52b)
    constraints += [x[k + 1] == A @ x[k] + B @ u[k - k0] for k in range(k0, T - 1)]  # (52c)
    constraints += [x >= np.broadcast_to(x_bounds[0], x.shape), x <= np.broadcast_to(x_bounds[1], x.shape)]
    if u_bounds is not None:
        constraints += [u >= np.broadcast_to(u_bounds[0], u.shape), u <= np.broadcast_to(u_bounds[1], u.shape)]

    start = time.perf_counter()
    encoder = STREncoder(x, dt_max, semantics, relax_minima, x_bounds)
    s = encoder.encode(formula, t0)  # (52d): s[dt] is r*_phi(t0, dt)
    encoder.times["encode"] = time.perf_counter() - start

    # f* = min over dt of r*_phi(t0, dt) - lower_bound(dt): upper bounds suffice because f* is maximised.
    f = cp.Variable()
    lower = np.broadcast_to(np.asarray(lower_bound, dtype=float), (dt_max + 1,))
    constraints += encoder.constraints + [f <= s - lower, f >= 0]  # (52e), (52f)

    objective = -f if maximize_STR else 0
    if stage_cost is not None:
        objective = objective + sum(stage_cost(x[k0 + k], u[k]) for k in range(u.shape[0]))
    objective = cost_scale * objective 
    problem = cp.Problem(cp.Minimize(objective), constraints)  # (52a)
    problem.solve(solver=solver, **(solver_options or {}))
    if problem.status == cp.USER_LIMIT:  # a solver limit (TimeLimit, WorkLimit, ...) stopped the search with an incumbent
        gap = getattr(problem.solver_stats.extra_stats, "MIPGap", None)  # Gurobi's relative gap, if available
        gap_note = f" with a relative optimality gap of {gap * 100:.2f}%" if gap is not None and np.isfinite(gap) else ""
        warnings.warn(f"a solver limit stopped the search: returning the best plan found so far{gap_note}; "
                      "it meets the robustness lower bound, only the objective may be suboptimal", stacklevel=2)
    elif problem.status == cp.INFEASIBLE_INACCURATE:
        raise RuntimeError(f"planning failed with status {problem.status}: the solver stopped (e.g. at a time limit) "
                           "before finding a feasible plan, which does not prove that none exists")
    elif problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"planning failed with status {problem.status}: no trajectory meets the robustness lower bound?")
    encoder.problem = problem
    encoder.times["compile"] = problem.compilation_time
    encoder.times["solve"] = problem.solver_stats.solve_time

    if exact_envelope:
        start = time.perf_counter()
        envelope = robust_semantics.robustness(formula, x.value, t0, dt_max, semantics)
        encoder.times["envelope"] = time.perf_counter() - start
    else:
        envelope = np.asarray(s.value, dtype=float).reshape(-1)
    return Plan(x.value, u.value, t0, k0, float(f.value), envelope, exact_envelope, encoder, problem)
