"""
Temporal perturbations of discrete-time signals, see Section 2.1 of the paper.

A signal is an array x of shape (T, n): x[t] is the state at time t = 0, ..., T-1.
"""

import itertools

import numpy as np


def delay_vectors(n, dt_max):
    """All asynchronous delays delta_T in [-dt_max; dt_max]^n, as an array of shape ((2 dt_max + 1)^n, n)."""
    return np.array(list(itertools.product(range(-dt_max, dt_max + 1), repeat=n)), dtype=int).reshape(-1, n)


def delay_shell(n, dt):
    """Delays that are new at level dt: [-dt; dt]^n \\ [-dt+1; dt-1]^n, i.e. those with max |delta_T,i| = dt, see (28)."""
    delays = delay_vectors(n, dt)
    return delays[np.max(np.abs(delays), axis=1) == dt]


def shifted_times(t, delta_T):
    """Sample times t - delta_T,i of the shifted signal sigma(x, delta_T)(t), see (3)."""
    return t - np.asarray(delta_T, dtype=int)


def shift(x, delta_T, t):
    """Asynchronous shift sigma(x, delta_T)(t) = [x_1(t - delta_T,1), ..., x_n(t - delta_T,n)], see (3)."""
    times = shifted_times(t, delta_T)
    if np.any(times < 0) or np.any(times >= x.shape[0]):
        raise IndexError(
            f"sigma(x, {np.asarray(delta_T).tolist()})({t}) needs the signal at times {times.tolist()}, "
            f"but x is only defined on [0; {x.shape[0] - 1}]"
        )
    return x[times, np.arange(x.shape[1])]
