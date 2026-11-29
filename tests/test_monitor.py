"""Cross-check RTAMT robustness against the independent NumPy reference.

Run: python -m pytest -q   (or: python tests/test_monitor.py)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cruise import reference as ref  # noqa: E402
from cruise.requirements import (  # noqa: E402
    R_HOLD, R_OVERSHOOT, R_SETTLE, robustness, settle_formula,
)
from cruise.sim import BASELINE, UPDATED, random_scenario, simulate  # noqa: E402


def _traces(n=10, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sc = random_scenario(rng)
        out += [simulate(BASELINE, sc), simulate(UPDATED, sc)]
    return out


def test_rtamt_matches_reference():
    for tr in _traces():
        assert np.isclose(robustness(R_SETTLE.formula, R_SETTLE.signals, tr), ref.settle(tr["err"]))
        assert np.isclose(robustness(R_OVERSHOOT.formula, R_OVERSHOOT.signals, tr), ref.overshoot(tr["over"]))
        assert np.isclose(robustness(R_HOLD.formula, R_HOLD.signals, tr), ref.hold(tr["err"]))


def test_settle_template_matches_reference():
    tr = _traces(n=3)[1]
    for trig, dl, tol in [(5, 10, 1), (8, 15, 2), (3, 20, 0.5)]:
        assert np.isclose(
            robustness(settle_formula(trig, dl, tol), ("err",), tr),
            ref.settle(tr["err"], trig, dl, tol),
        )


if __name__ == "__main__":
    test_rtamt_matches_reference()
    test_settle_template_matches_reference()
    print("RTAMT matches the NumPy reference on all traces.")
