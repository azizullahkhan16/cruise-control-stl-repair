"""STL requirements for the cruise controller, monitored offline with RTAMT.

Robustness is the STL quantitative semantics: a positive value means the
trace satisfies the requirement with that much margin (in km/h), a negative
value means it violates it by that much. A requirement holds on a trace
suite only if its robustness is >= 0 on every trace, i.e. the suite-level
robustness is the minimum over traces (the same "min over traces" idea as
the quantitative semantics of Simulink Requirements Tables).

Time bounds are in seconds; the traces are sampled every 0.1 s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rtamt

SAMPLING_MS = 100


@dataclass(frozen=True)
class Requirement:
    rid: str
    text: str           # what an engineer would write in plain English
    formula: str        # the STL formula RTAMT monitors
    signals: tuple[str, ...]


# The three requirements written against the baseline controller.
R_SETTLE = Requirement(
    "R1-settle",
    "Whenever the speed error exceeds 5 km/h, it falls below 1 km/h within 10 s.",
    "always[0:45]((err > 5) implies (eventually[0:10](err < 1)))",
    ("err",),
)
R_OVERSHOOT = Requirement(
    "R2-overshoot",
    "The car never goes more than 4 km/h past the target speed "
    "(above a raised target, below a lowered one).",
    "always[0:90](over <= 4)",
    ("over",),
)
R_HOLD = Requirement(
    "R3-hold",
    "From 20 s on, the speed stays within 4 km/h of the target, hills included.",
    "always[20:90](err <= 4)",
    ("err",),
)

REQUIREMENTS = (R_SETTLE, R_OVERSHOOT, R_HOLD)


def settle_formula(trigger: float, deadline: float, tolerance: float) -> str:
    """R1 as a template with three parameters, used by the repair step."""
    return (
        f"always[0:45]((err > {trigger:g}) implies "
        f"(eventually[0:{deadline:g}](err < {tolerance:g})))"
    )


_CACHE: dict[tuple[str, tuple[str, ...]], rtamt.StlDiscreteTimeSpecification] = {}


def _spec(formula: str, signals: tuple[str, ...]) -> rtamt.StlDiscreteTimeSpecification:
    key = (formula, signals)
    if key not in _CACHE:
        spec = rtamt.StlDiscreteTimeSpecification()
        for s in signals:
            spec.declare_var(s, "float")
        spec.set_sampling_period(SAMPLING_MS, "ms", 0.1)
        spec.spec = formula
        spec.parse()
        _CACHE[key] = spec
    return _CACHE[key]


def robustness(formula: str, signals: tuple[str, ...], trace: dict[str, np.ndarray]) -> float:
    """Robustness of the formula at time 0 on one trace."""
    spec = _spec(formula, signals)
    data = {"time": trace["time"].tolist()}
    for s in signals:
        data[s] = trace[s].tolist()
    out = spec.evaluate(data)
    return float(out[0][1])


def suite_robustness(formula: str, signals: tuple[str, ...], traces: list[dict]) -> np.ndarray:
    """Robustness on every trace of a suite (the suite value is the min)."""
    return np.array([robustness(formula, signals, tr) for tr in traces])
