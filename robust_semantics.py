"""
Direct evaluation of the robust semantics for all temporal perturbation levels up to dt_max.

By Lemma 4.5, the Pareto fronts of Definition 2.3 can be combined through pointwise scalar
minima and maxima of their envelopes (13). This module evaluates the envelopes with plain
numpy and serves as a reference for the MILP encoding in str_milp.py:

  "independent": STR robust semantics rho_phi(x, t)(dt) of Definition 2.3, worst-case delay at every predicate.
  "uniform":     temporally uniform STR robust semantics (not part of the paper), one delay for the whole formula
                 (worst-case taken at the root).
"""

import numpy as np

from perturbations import delay_vectors, shift
from stl import Always, And, Eventually, Or, Predicate, Until, window


def robustness(formula, x, t, dt_max, semantics="independent"):
    """Envelope [rho_phi(x, t)(0), ..., rho_phi(x, t)(dt_max)] of the spatiotemporal robust semantics."""
    return np.array([envelope_value(formula, x, t, dt, semantics) for dt in range(dt_max + 1)])


def envelope_value(formula, x, t, dt, semantics="independent"):
    """Envelope value rho_phi(x, t)(dt) at a single level dt."""
    delays = delay_vectors(x.shape[1], dt)
    if semantics == "independent":
        worst_case_leaf = lambda mu, tau: min(signed_distance(mu, x, tau, delta_T) for delta_T in delays)
        return evaluate(formula, t, worst_case_leaf)
    if semantics == "uniform":
        return min(evaluate(formula, t, lambda mu, tau: signed_distance(mu, x, tau, delta_T)) for delta_T in delays)
    raise ValueError(f"unknown semantics {semantics!r}")


def signed_distance(mu, x, t, delta_T):
    """d*_mu(t, delta_T): signed distance of the shifted sample sigma(x, delta_T)(t) to O_mu, see (19)-(20) and Lemma 4.2."""
    return float(np.min(mu.face_values(shift(x, delta_T, t))))


def evaluate(formula, t, leaf):
    """Robust semantics of formula at time t by min/max recursion, with predicate mu at time tau valued leaf(mu, tau)."""
    rho = lambda f, tau: evaluate(f, tau, leaf)
    match formula:
        case Predicate():
            return leaf(formula, t)
        case And():
            return min(rho(formula.left, t), rho(formula.right, t))
        case Or():
            return max(rho(formula.left, t), rho(formula.right, t))
        case Always():
            return min(rho(formula.sub, tau) for tau in window(t, formula.a, formula.b))
        case Eventually():
            return max(rho(formula.sub, tau) for tau in window(t, formula.a, formula.b))
        case Until():
            return max(
                min(rho(formula.right, tau2), min(rho(formula.left, tau1) for tau1 in range(t, tau2 + 1)))
                for tau2 in window(t, formula.a, formula.b)
            )
    raise TypeError(f"unknown formula type {type(formula)}")
