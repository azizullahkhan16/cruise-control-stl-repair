"""Requirement repair for R1, plus a falsification-guided repair loop.

R1 is a template with three parameters:

    always[0:45]((err > trigger) implies eventually[0:deadline](err < tolerance))

The original requirement is (trigger, deadline, tolerance) = (5, 10, 1).
After the controller update it fails on some traces. A *repair* is a new
parameter triple that holds on every trace of the suite.

This is a tiny, parameter-only version of the idea in Babikian et al.
(FSE 2026): correctness alone is not enough to pick a repair, so each
candidate is also scored on desirability:

  * distance      how far it moved from the original (sum of |log ratio|
                  over the three parameters; the stand-in for tree edit
                  distance, since the formula's structure never changes)
  * activation    share of traces in which the precondition fires at
                  least once; 0 means the repair is vacuous
  * self-satisfying  tolerance >= trigger: when the precondition fires,
                  the postcondition can already be true at that instant,
                  so the requirement no longer constrains anything

The search is exhaustive over a grid (the space is small), using the NumPy
robustness reference, which tests/test_monitor.py checks against RTAMT.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, fields, replace

import numpy as np

from . import reference as ref
from .sim import UPDATED, Scenario, simulate

ORIGINAL = (5.0, 10.0, 1.0)

TRIGGERS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 40, 60)
DEADLINES = (5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40)
TOLERANCES = (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 8, 10, 20)


@dataclass(frozen=True)
class Candidate:
    trigger: float
    deadline: float
    tolerance: float
    suite_rob: float        # min robustness over the suite (>= 0 means correct)
    activation: float       # share of traces where the precondition fires
    distance: float         # sum of |log(p / p_original)|

    @property
    def params(self) -> tuple[float, float, float]:
        return (self.trigger, self.deadline, self.tolerance)

    @property
    def correct(self) -> bool:
        return self.suite_rob >= 0

    @property
    def vacuous(self) -> bool:
        return self.activation == 0

    @property
    def self_satisfying(self) -> bool:
        return self.tolerance >= self.trigger

    def formula(self) -> str:
        return (f"always[0:45]((err > {self.trigger:g}) implies "
                f"(eventually[0:{self.deadline:g}](err < {self.tolerance:g})))")


def distance(params, original=ORIGINAL) -> float:
    return float(sum(abs(np.log(p / o)) for p, o in zip(params, original)))


def score(params, errs: list[np.ndarray]) -> Candidate:
    trig, dl, tol = params
    robs = [ref.settle(e, trig, dl, tol) for e in errs]
    act = np.mean([ref.precondition_fires(e, trig) for e in errs])
    return Candidate(trig, dl, tol, float(min(robs)), float(act), distance(params))


def all_candidates(errs: list[np.ndarray]) -> list[Candidate]:
    grid = itertools.product(TRIGGERS, DEADLINES, TOLERANCES)
    return [score(tuple(map(float, p)), errs) for p in grid]


# --- three ways to choose a repair ---------------------------------------

def pick_max_robustness(cands: list[Candidate]) -> Candidate:
    """'Correctness only': the repair that holds with the biggest margin."""
    return max(cands, key=lambda c: c.suite_rob)


def pick_nearest_correct(cands: list[Candidate]) -> Candidate:
    """The smallest edit that is correct, with no other checks."""
    correct = [c for c in cands if c.correct]
    return min(correct, key=lambda c: (c.distance, -c.suite_rob))


def pick_desirable(cands: list[Candidate], original_activation: float) -> Candidate:
    """Correct, not self-satisfying, still fires on at least half as many
    traces as the original, then the smallest edit (ties: fires more often)."""
    ok = [c for c in cands
          if c.correct and not c.self_satisfying
          and c.activation >= 0.5 * original_activation]
    return min(ok, key=lambda c: (c.distance, -c.activation, -c.suite_rob))


def repair(errs: list[np.ndarray]) -> Candidate:
    cands = all_candidates(errs)
    orig_act = score(ORIGINAL, errs).activation
    return pick_desirable(cands, orig_act)


# --- falsification: search for a scenario that breaks a repair -----------

BOUNDS = {
    "v0_kmh": (70.0, 100.0),
    "target_kmh": (60.0, 120.0),
    "grade_pct": (0.0, 8.0),
    "t_hill": (20.0, 40.0),
    "hill_len": (5.0, 20.0),
}


def _random(rng) -> Scenario:
    return Scenario(**{k: float(rng.uniform(lo, hi)) for k, (lo, hi) in BOUNDS.items()})


def _perturb(sc: Scenario, rng, scale=0.1) -> Scenario:
    changes = {}
    for k, (lo, hi) in BOUNDS.items():
        x = getattr(sc, k) + rng.normal(0, scale * (hi - lo))
        changes[k] = float(np.clip(x, lo, hi))
    return replace(sc, **changes)


def falsify(params, rng, n_random=120, n_local=60) -> tuple[Scenario, float, int]:
    """Random search, then hill-climbing from the worst scenario found,
    minimising the robustness of the repaired R1 on the updated controller.
    Returns (scenario, robustness, simulations used)."""
    trig, dl, tol = params

    def rob(sc):
        return ref.settle(simulate(UPDATED, sc)["err"], trig, dl, tol)

    best_sc, best = None, np.inf
    for _ in range(n_random):
        sc = _random(rng)
        r = rob(sc)
        if r < best:
            best_sc, best = sc, r
    for _ in range(n_local):
        sc = _perturb(best_sc, rng)
        r = rob(sc)
        if r < best:
            best_sc, best = sc, r
    return best_sc, float(best), n_random + n_local


def scenario_str(sc: Scenario) -> str:
    return ", ".join(f"{f.name}={getattr(sc, f.name):.1f}" for f in fields(sc) if f.name != "t_set")
