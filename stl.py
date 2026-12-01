"""
Signal temporal logic (STL) syntax in positive normal form, see (7) in the paper.

Formulas are built from polyhedral predicates O_mu = {x | G x <= h}, see (6), with the
operators And, Or, Always, Eventually and Until. Intervals [a; b] are integer
and inclusive on both ends.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(eq=False)  # eq=False: formulas are hashed by identity, so they can be used as cache keys
class Predicate:
    """Polyhedral predicate O_mu = {x | G x <= h}, see (5)-(6). Rows of G are normalized to unit norm."""

    G: np.ndarray
    h: np.ndarray
    name: str = "mu"

    def __post_init__(self):
        G = np.atleast_2d(np.asarray(self.G, dtype=float))
        h = np.asarray(self.h, dtype=float).reshape(-1)
        assert G.shape[0] == h.shape[0], "G and h must have the same number of rows"
        norms = np.linalg.norm(G, axis=1)
        assert np.all(norms > 0), "rows of G must be nonzero"
        self.G = G / norms[:, None]
        self.h = h / norms

    @property
    def n(self):
        """State dimension."""
        return self.G.shape[1]

    @property
    def m(self):
        """Number of faces."""
        return self.G.shape[0]

    @cached_property
    def support(self):
        """Indices of the coordinates the predicate depends on (nonzero columns of G). Cached: G is fixed after construction."""
        return np.flatnonzero(np.any(self.G != 0, axis=0))

    def face_values(self, z):
        """Signed distances gamma_j(z) = h_j - g_j^T z to each face, see Lemma 4.2."""
        return self.h - self.G @ z


@dataclass(eq=False)
class And:
    left: object
    right: object


@dataclass(eq=False)
class Or:
    left: object
    right: object


@dataclass(eq=False)
class Always:
    sub: object
    a: int
    b: int


@dataclass(eq=False)
class Eventually:
    sub: object
    a: int
    b: int


@dataclass(eq=False)
class Until:
    left: object
    right: object
    a: int
    b: int


def box(lower, upper, name="box"):
    """Predicate for the axis-aligned box lower <= x <= upper."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    n = lower.size
    G = np.vstack([np.eye(n), -np.eye(n)])
    h = np.concatenate([upper, -lower])
    return Predicate(G, h, name)


def window(t, a, b):
    """Times t + [a; b], i.e. the window over which a temporal operator at time t ranges."""
    return range(t + a, t + b + 1)


def predicates(formula):
    """All predicates appearing in a formula."""
    match formula:
        case Predicate():
            return [formula]
        case And() | Or() | Until():
            return predicates(formula.left) + predicates(formula.right)
        case Always() | Eventually():
            return predicates(formula.sub)
    raise TypeError(f"unknown formula type {type(formula)}")


def describe(formula):
    """Formula as text, e.g. "(F_[0;8] (site1 | site2)) U_[50;52] (G_[0;8] goal)"; predicates appear by name."""

    def part(sub, *bare):
        """Text of a sub-formula, parenthesised unless it is a predicate or of an associative type in `bare`."""
        text = describe(sub)
        return text if isinstance(sub, (Predicate, *bare)) else f"({text})"

    match formula:
        case Predicate():
            return formula.name
        case And():
            return f"{part(formula.left, And)} & {part(formula.right, And)}"
        case Or():
            return f"{part(formula.left, Or)} | {part(formula.right, Or)}"
        case Always():
            return f"G_[{formula.a};{formula.b}] {part(formula.sub)}"
        case Eventually():
            return f"F_[{formula.a};{formula.b}] {part(formula.sub)}"
        case Until():
            return f"{part(formula.left)} U_[{formula.a};{formula.b}] {part(formula.right)}"
    raise TypeError(f"unknown formula type {type(formula)}")


def horizon(formula):
    """Largest time offset at which a formula evaluated at time t looks at the signal."""
    match formula:
        case Predicate():
            return 0
        case And() | Or():
            return max(horizon(formula.left), horizon(formula.right))
        case Always() | Eventually():
            return formula.b + horizon(formula.sub)
        case Until():
            return formula.b + max(horizon(formula.left), horizon(formula.right))
    raise TypeError(f"unknown formula type {type(formula)}")
