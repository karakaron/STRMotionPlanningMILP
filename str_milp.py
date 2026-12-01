"""
MILP encoding of the spatiotemporal robust semantics, Section 4 of the paper.

For a signal x, an STL formula phi and a time t, the encoder builds mixed-integer linear
constraints whose every feasible point satisfies r*_phi(t, dt) = rho_phi(x, t)(dt), the
envelope (13) of the robust semantics, pointwise for every temporal perturbation level
dt in [0; dt_max]. The signal is either fixed data (monitoring) or a cvxpy expression of
decision variables (planning under dynamics, Section 6, see planning.py). Two semantics
are available:

  "independent" (the STR robust semantics of Definition 2.3, Sections 4.1 and 4.2): the
      worst-case delay delta_T is chosen separately at every predicate and time. Following
      (28)-(29), r*_mu(t, dt) is the minimum of r*_mu(t, dt - 1) and the distances at the delays
      that are new at level dt.
  "uniform" (not part of the paper): the same delta_T is applied to the whole formula,
      rho^u_phi(x, t)(dt) = min over delta_T in [-dt; dt]^n of the spatial robustness of
      sigma(x, delta_T). The spatial robust semantics (the recursion of Definition 2.3 with the
      signed distances (19) at the predicates) are encoded once per delta_T and the minimum is
      taken at the root of the formula, with the same recursion over levels dt as for predicates.

Every operator reduces to the big-M minimum/maximum of Lemma A.1 (big_m_min, big_m_max).

Big-M constants: every block gets its own M = (largest upper bound) - (smallest lower bound) of
the values it compares, the smallest constant Lemma A.1 allows for that block. The bounds are
propagated through the formula: a face value of a fixed signal is bounded by itself, a face value
of a decision-variable signal by its range over the state box x_bounds (attained at the box's
vertices), and a min/max node by the min/max of its children's bounds.

Option relax_minima (the relaxed encoding of Section 4.4): every minimum keeps only the upper bounds
d <= c_i of (54b), i.e. (46), and its interval bounds and drops the selector q and the constraints
(54a) and (54c). Any feasible point then satisfies r*_phi(t, dt) <= rho_phi(x, t)(dt), i.e. the encoding is a
sound underapproximation, and the exact values are attained when the r*_phi(t, dt) are maximised (or
constrained from below), see Theorem 4.6, with far fewer binary variables (Theorem 5.2). The
worst-case delays are not available in this mode because the delay selectors p are removed.

Usage:
    s, enc = robustness(formula, x, t, dt_max, semantics="uniform", relax_minima=True)  # s[dt] for dt <= dt_max
    enc = STREncoder(x, dt_max, semantics); s = enc.encode(formula, t)  # vector variable + enc.constraints
"""

import time

import cvxpy as cp
import numpy as np

from perturbations import delay_shell, shift, shifted_times
from stl import Always, And, Eventually, Or, Predicate, Until, predicates, window

SEMANTICS = ("independent", "uniform")
SOLVER = cp.GUROBI  # default MILP solver; alternatives in cvxpy.installed_solvers(), e.g. cp.HIGHS or cp.SCIP


# ----------------------------------------------------------------------------
# Big-M minimum and maximum, Lemma A.1
# ----------------------------------------------------------------------------


def big_m_min(values, M, relax=False):
    """
    Variable d = min(values) encoded by constraints (54).

    values: list of scalar cvxpy expressions, or a 1D array/expression.
    Returns (d, q, constraints), where q is the binary selector with q_i = 1 iff value i is the minimum.
    With relax=True only d <= values is imposed (so d <= min(values)) and q is None.
    """
    values = cp.hstack(values) if isinstance(values, list) else values
    d = cp.Variable()
    if relax:
        return d, None, [d <= values]
    q = cp.Variable(values.shape[0], boolean=True)
    constraints = [cp.sum(q) == 1, d <= values, d >= values - (1 - q) * M]
    return d, q, constraints


def big_m_max(values, M):
    """Variable d = max(values), see the remark after Lemma A.1. Same interface as big_m_min."""
    values = cp.hstack(values) if isinstance(values, list) else values
    d = cp.Variable()
    q = cp.Variable(values.shape[0], boolean=True)
    constraints = [cp.sum(q) == 1, d >= values, d <= values + (1 - q) * M]
    return d, q, constraints


def face_bounds(mu, x_lower, x_upper):
    """Lower and upper bounds of the face values h_j - g_j^T x over the box x_lower <= x <= x_upper (extremal at vertices)."""
    lo, hi = mu.G * np.asarray(x_lower, dtype=float), mu.G * np.asarray(x_upper, dtype=float)
    return mu.h - np.maximum(lo, hi).sum(axis=1), mu.h - np.minimum(lo, hi).sum(axis=1)


# ----------------------------------------------------------------------------
# Recursive encoder
# ----------------------------------------------------------------------------


class STREncoder:
    """
    Builds the MILP constraints for a signal x of shape (T, n): a numpy array (fixed signal, Section 4)
    or a cvxpy expression of decision variables (planning, Section 6).

    encode(formula, t) returns the cvxpy vector [r*_phi(t, 0), ..., r*_phi(t, dt_max)] and appends the
    constraints fixing it to the envelope rho_phi(x, t)(.) to self.constraints. Subformulae are encoded
    once per (formula, time, level, delay).
    """

    def __init__(self, x, dt_max, semantics="independent", relax_minima=False, x_bounds=None):
        assert semantics in SEMANTICS, f"semantics must be one of {SEMANTICS}"
        self.x = x if isinstance(x, cp.Expression) else np.asarray(x, dtype=float)
        if isinstance(self.x, cp.Expression) and x_bounds is None:
            raise ValueError("x_bounds = (lower, upper) are required for a decision-variable signal: the big-M constants are derived from them")
        self.x_bounds = x_bounds
        self.dt_max = dt_max
        self.semantics = semantics
        self.relax_minima = relax_minima  # minima without selectors: exact only when r*_phi(t, .) is maximised
        self.constraints = []
        self._values = {}  # (formula, t, dt, delta_T or None) -> r*_phi(t, dt)
        self._distances = {}  # (predicate, sample times) -> d*_mu(t, delta_T)
        self._bounds = {}  # variable -> (lower, upper) bound on its value, used for the big-M constant of the block above
        self._delay_selectors = {}  # (predicate or "shared", t, dt) -> (selector p over [carry-over] + shell, shell)
        self.problem = None  # set by robustness(): the solved cvxpy problem, e.g. for problem.solver_stats
        self.times = {}  # set by robustness(): seconds spent in "encode", "compile" (cvxpy) and "solve" (solver)

    # -- public interface -----------------------------------------------------

    def encode(self, formula, t):
        """Vector of r*_phi(t, dt) = rho_phi(x, t)(dt) for dt in [0; dt_max], with the constraints added to self.constraints."""
        if self.semantics == "independent":
            return cp.hstack([self._encode(formula, t, dt, None) for dt in range(self.dt_max + 1)])
        # Uniform: spatial robustness of sigma(x, delta_T) per delta_T, minimised over levels with the recursion (28).
        spatial = lambda delta_T: self._encode(formula, t, None, delta_T)
        support = np.unique(np.concatenate([mu.support for mu in predicates(formula)]))  # coordinates the formula depends on
        return cp.hstack(self._levels("shared", t, spatial, support))

    def worst_delay(self, predicate=None, t=None, dt=None):
        """
        After solving: the worst-case delay delta_T in [-dt; dt]^n at level dt (default dt_max), see (29b)-(29c).

        Independent semantics: the delay chosen for the given predicate at time t; delays that differ only on
        coordinates the predicate does not depend on are equivalent, and the representative with zero delay on
        those coordinates is returned.
        Uniform semantics: the single shared delay at time t (the predicate is ignored); zero on coordinates the
        formula does not depend on.
        """
        if self.relax_minima:
            raise ValueError("the relaxed encoding has no delay selectors; use relax_minima=False to query worst-case delays")
        key = "shared" if self.semantics == "uniform" else predicate
        dt = self.dt_max if dt is None else dt
        while dt > 0:
            p, shell = self._delay_selectors[(key, t, dt)]
            selected = int(np.argmax(p.value))
            if selected > 0:
                return shell[selected - 1]
            dt -= 1  # the minimum is carried over from level dt - 1
        return np.zeros(self.x.shape[1], dtype=int)

    # -- operators --------------------------------------------------------------

    def _encode(self, formula, t, dt, delta_T):
        """r*_phi(t, dt); with delta_T given instead of dt, the spatial robustness of the uniformly shifted signal sigma(x, delta_T)."""
        key = (formula, t, dt, None if delta_T is None else tuple(delta_T))
        if key not in self._values:
            self._values[key] = self._encode_uncached(formula, t, dt, delta_T)
        return self._values[key]

    def _encode_uncached(self, formula, t, dt, delta_T):
        sub = lambda f, tau: self._encode(f, tau, dt, delta_T)  # shorthand for r*_{phi'}(tau, dt)
        match formula:
            case Predicate():
                if delta_T is None:
                    return self._predicate(formula, t, dt)
                return self._distance(formula, t, delta_T)
            case And():  # (55)
                return self._min([sub(formula.left, t), sub(formula.right, t)])
            case Or():  # (56)
                return self._max([sub(formula.left, t), sub(formula.right, t)])
            case Always():  # (57)
                return self._min([sub(formula.sub, tau) for tau in window(t, formula.a, formula.b)])
            case Eventually():  # (58)
                return self._max([sub(formula.sub, tau) for tau in window(t, formula.a, formula.b)])
            case Until():  # (30), (59)
                return self._until(formula, t, sub)
        raise TypeError(f"unknown formula type {type(formula)}")

    def _predicate(self, mu, t, dt):
        """r*_mu(t, dt) = min over delays in [-dt; dt]^n of d*_mu(t, delta_T), see (24), via the recursion (28)-(29)."""
        levels = self._levels(mu, t, lambda delta_T: self._distance(mu, t, delta_T), mu.support)
        for level, r in enumerate(levels):  # all levels are built at once, so cache them all
            self._values[(mu, t, level, None)] = r
        return levels[dt]

    def _levels(self, key, t, value, support):
        """
        Running minima over levels dt = 0, ..., dt_max of value(delta_T) over delta_T in [-dt; dt]^n, see (28)-(29):
        level 0 is value(0), and level dt is the minimum of level dt - 1 and the values on the new shell of delays.

        support: indices of the coordinates that value depends on. The shells are enumerated over these coordinates
        only, with zero delay on the others: delays that differ only there have the same value, so every minimum is
        unchanged, while a shell holds (2 dt + 1)^k - (2 dt - 1)^k delays for k = len(support) instead of k = n.
        """
        n = self.x.shape[1]
        levels = [value(np.zeros(n, dtype=int))]
        for dt in range(1, self.dt_max + 1):
            on_support = delay_shell(len(support), dt)
            shell = np.zeros((on_support.shape[0], n), dtype=int)
            shell[:, support] = on_support
            r, p = self._min_block([levels[-1]] + [value(delta_T) for delta_T in shell])
            self._delay_selectors[(key, t, dt)] = (p, shell)
            levels.append(r)
        return levels

    def _distance(self, mu, t, delta_T):
        """d*_mu(t, delta_T) = min_j h_j - g_j^T sigma(x, delta_T)(t), see (20) and (27)."""
        # sigma(x, delta_T)(t) enters only through the sample times t - delta_T of the coordinates mu depends on,
        # so pairs with the same relevant sample times share one variable (cf. the redundant variables eliminated in
        # the proof of Theorem 5.1, Appendix D).
        key = (mu, tuple(shifted_times(t, delta_T)[mu.support]))
        if key not in self._distances:
            faces = mu.face_values(shift(self.x, delta_T, t))
            if isinstance(self.x, np.ndarray):  # fixed signal: the face values are data and bound themselves
                bounds = (faces, faces)
            else:
                bounds = face_bounds(mu, *self.x_bounds)
            self._distances[key] = self._min(faces, bounds)
        return self._distances[key]

    def _until(self, formula, t, sub):
        """r*_phi(t) for phi = phi' U_[a;b] phi'' via the running minimum z*_phi', see (30) in Section 4.2 and (59) in Appendix B."""
        a, b = formula.a, formula.b
        r1 = lambda tau: sub(formula.left, tau)
        r2 = lambda tau: sub(formula.right, tau)

        z = self._min([r1(tau) for tau in range(t, t + a + 1)])  # z*_phi'(t + a)
        z_both = []  # z*_{phi', phi''}(tau) for tau in t + [a; b]
        for tau in window(t, a, b):
            if tau > t + a:
                z = self._min([z, r1(tau)])  # z*_phi'(tau) = min{z*_phi'(tau - 1), r*_phi'(tau)}
            z_both.append(self._min([z, r2(tau)]))
        return self._max(z_both)

    # -- helpers ----------------------------------------------------------------

    def _min(self, values, bounds=None):
        """Variable for min(values), constraints appended."""
        return self._min_block(values, bounds)[0]

    def _min_block(self, values, bounds=None):
        """
        Big-M minimum of values with the block's own M; returns (d, selector q).

        bounds: (lower, upper) arrays for the values; by default the bounds registered for them as encoded variables.
        """
        lower, upper = self._value_bounds(values, bounds)
        d, q, constraints = big_m_min(values, upper.max() - lower.min(), self.relax_minima)
        if self.relax_minima:
            constraints.append(d >= lower.min())  # keeps the relaxed variable bounded, which tightens the blocks above
        self.constraints += constraints
        self._bounds[d] = (lower.min(), upper.min())
        return d, q

    def _max(self, values):
        """Variable for max(values) with the block's own M, constraints appended."""
        lower, upper = self._value_bounds(values)
        d, _, constraints = big_m_max(values, upper.max() - lower.min())
        self.constraints += constraints
        self._bounds[d] = (lower.max(), upper.max())
        return d

    def _value_bounds(self, values, bounds=None):
        """Arrays of lower and upper bounds of the given values (encoded variables, unless bounds are given)."""
        if bounds is None:
            bounds = np.array([self._bounds[value] for value in values]).T
        return np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)


# ----------------------------------------------------------------------------
# Convenience: build, solve and return the robustness value
# ----------------------------------------------------------------------------


def robustness(formula, x, t, dt_max, semantics="independent", relax_minima=False, solver=SOLVER):
    """
    The envelope [rho_phi(x, t)(0), ..., rho_phi(x, t)(dt_max)] under the chosen semantics ("independent" or
    "uniform"), computed by solving the MILP.

    Returns (values, encoder); unless relax_minima is set, the encoder can be queried for the worst-case
    delays with encoder.worst_delay(...). The objective maximises the sum of the r*_phi(t, dt), which makes
    the relaxed encoding exact at every level. Timings are stored in encoder.times.
    """
    encoder = STREncoder(x, dt_max, semantics, relax_minima)

    start = time.perf_counter()
    s = encoder.encode(formula, t)
    encoder.times["encode"] = time.perf_counter() - start

    problem = cp.Problem(cp.Maximize(cp.sum(s)), encoder.constraints)
    problem.solve(solver=solver)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"MILP solve failed with status {problem.status}")
    encoder.problem = problem
    encoder.times["compile"] = problem.compilation_time
    encoder.times["solve"] = problem.solver_stats.solve_time
    return np.asarray(s.value, dtype=float).reshape(-1), encoder
