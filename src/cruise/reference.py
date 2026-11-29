"""Independent NumPy implementation of the three requirements' robustness.

Used only to cross-check RTAMT (tests/test_monitor.py). Discrete-time STL
robustness, sample period 0.1 s:

    rob(a > c)            = a - c
    rob(p implies q)      = max(-rob(p), rob(q))
    rob(eventually[a:b] p) at t = max over [t+a, t+b] of rob(p)
    rob(always[a:b] p)    at t = min over [t+a, t+b] of rob(p)
"""

from __future__ import annotations

import numpy as np

STEPS_PER_S = 10


def _idx(sec: float) -> int:
    return int(round(sec * STEPS_PER_S))


def settle(err: np.ndarray, trigger: float = 5, deadline: float = 10,
           tolerance: float = 1, until: float = 45) -> float:
    """always[0:until]((err > trigger) implies eventually[0:deadline](err < tolerance))"""
    n = _idx(until) + 1
    d = _idx(deadline)
    q = tolerance - err                                  # rob(err < tolerance)
    # Past the end of the trace there is nothing to satisfy "eventually" (as in RTAMT).
    q = np.concatenate([q, np.full(d, -np.inf)])
    windows = np.lib.stride_tricks.sliding_window_view(q, d + 1)
    ev = windows[:n].max(axis=1)                         # eventually[0:deadline]
    pre = err[:n] - trigger                              # rob(err > trigger)
    return float(np.maximum(-pre, ev).min())             # always of the implication


def precondition_fires(err: np.ndarray, trigger: float, until: float = 45) -> bool:
    """Does err > trigger hold at some step in [0, until]? (non-vacuity)"""
    return bool((err[: _idx(until) + 1] > trigger).any())


def overshoot(over: np.ndarray, limit: float = 4) -> float:
    """always[0:90](over <= limit)"""
    return float((limit - over[: _idx(90) + 1]).min())


def hold(err: np.ndarray, band: float = 4) -> float:
    """always[20:90](err <= band)"""
    return float((band - err[_idx(20): _idx(90) + 1]).min())
