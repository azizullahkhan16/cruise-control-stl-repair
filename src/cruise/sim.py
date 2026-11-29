"""Longitudinal cruise-control simulation.

A car of mass m drives on a road with an optional hill. A PI controller
computes the traction/braking force needed to track a target speed. The
force is clipped to the actuator limits, and the integrator stops growing
while the actuator is saturated (conditional-integration anti-windup).

    m * dv/dt = F - F_drag(v) - F_roll - F_grade(t)

Everything inside the simulation is SI (m/s, N). Speeds in the returned
trace are km/h, because the requirements are written in km/h.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81            # gravity, m/s^2
MASS = 1500.0       # vehicle mass, kg
DRAG = 0.40         # 0.5 * air density * Cd * frontal area, kg/m
C_ROLL = 0.010      # rolling-resistance coefficient
KMH = 3.6           # 1 m/s = 3.6 km/h

DT = 0.1            # time step, s
HORIZON = 90.0      # trace length, s (events happen in the first 60 s; the
                    # rest leaves room for 40 s "eventually" windows in repair)


@dataclass(frozen=True)
class Controller:
    """PI gains (N per m/s, N per m) and actuator limits (N)."""

    name: str
    kp: float
    ki: float
    f_max: float
    f_min: float


# The controller the requirements were originally written against.
BASELINE = Controller("baseline", kp=1200.0, ki=150.0, f_max=6000.0, f_min=-8000.0)

# The "updated" controller: a hypothetical over-the-air update that softens
# the gains and caps engine force to save fuel. Nothing else changes.
UPDATED = Controller("updated", kp=450.0, ki=30.0, f_max=2600.0, f_min=-8000.0)


@dataclass(frozen=True)
class Scenario:
    """One driving situation. All fields are what a test generator varies."""

    v0_kmh: float = 80.0        # initial speed (and initial target)
    target_kmh: float = 100.0   # new target after the driver presses "set"
    t_set: float = 5.0          # time the target changes, s
    grade_pct: float = 0.0      # hill grade, percent
    t_hill: float = 30.0        # time the hill starts, s
    hill_len: float = 15.0      # how long the hill lasts, s


def random_scenario(rng: np.random.Generator) -> Scenario:
    """Sample a scenario the way a uniform random test generator would."""
    return Scenario(
        v0_kmh=float(rng.uniform(70.0, 100.0)),
        target_kmh=float(rng.uniform(60.0, 120.0)),
        t_set=5.0,
        grade_pct=float(rng.uniform(0.0, 8.0)),
        t_hill=float(rng.uniform(20.0, 40.0)),
        hill_len=float(rng.uniform(5.0, 20.0)),
    )


def grade_at(sc: Scenario, t: np.ndarray) -> np.ndarray:
    on_hill = (t >= sc.t_hill) & (t < sc.t_hill + sc.hill_len)
    return np.where(on_hill, sc.grade_pct / 100.0, 0.0)


def simulate(ctrl: Controller, sc: Scenario) -> dict[str, np.ndarray]:
    """Run one 90 s simulation and return the signals as a trace."""
    n = int(round(HORIZON / DT)) + 1
    t = np.arange(n) * DT
    v_ref = np.where(t < sc.t_set, sc.v0_kmh, sc.target_kmh) / KMH
    grade = grade_at(sc, t)

    v = np.empty(n)
    force = np.empty(n)
    v[0] = sc.v0_kmh / KMH
    integ = 0.0

    for k in range(n):
        err = v_ref[k] - v[k]
        u = ctrl.kp * err + ctrl.ki * integ
        f = float(np.clip(u, ctrl.f_min, ctrl.f_max))
        # Anti-windup: only integrate when not pushing further into saturation.
        if f == u or np.sign(err) != np.sign(u):
            integ += err * DT
        force[k] = f
        if k + 1 < n:
            resist = DRAG * v[k] ** 2 + C_ROLL * MASS * G + MASS * G * grade[k]
            v[k + 1] = max(0.0, v[k] + DT * (f - resist) / MASS)

    speed = v * KMH
    ref = v_ref * KMH
    # Overshoot is measured in the direction of the set-speed change: going
    # above a raised target, or below a lowered one. Without this, lowering
    # the target from 100 to 60 km/h would count as a 40 km/h "overshoot".
    direction = 1.0 if sc.target_kmh >= sc.v0_kmh else -1.0
    over = np.where(t < sc.t_set, speed - ref, direction * (speed - ref))
    return {
        "time": t,
        "speed": speed,
        "target": ref,
        "err": np.abs(ref - speed),      # |target - speed|, km/h
        "over": over,                    # km/h past the target; negative = not past it
        "force": force,
        "grade": grade * 100.0,
    }
