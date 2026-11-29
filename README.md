# Which requirements break when a controller is updated?

A small experiment on signal temporal logic (STL) requirements for a cruise controller. A PI cruise controller gets a hypothetical over-the-air (OTA) update that softens its gains and caps engine force to save fuel. Three STL requirements written for the old controller are monitored with [RTAMT](https://github.com/nickovic/rtamt) on simulated traces, to see which ones break and by how much. One broken requirement is then repaired. The repair is chosen on desirability as well as correctness, and then attacked with a falsifier that searches for scenarios that break it.

The repair part is a deliberately tiny, parameter-only version of the problem in *Automated Repair of Requirements for Cyber-Physical Systems in Simulink Requirements Tables* (Babikian et al., FSE 2026). The falsification loop tests one idea for going past that paper's stated limit, that a repair is only as correct as its trace suite.

## Setup

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python tests\test_monitor.py        # RTAMT vs independent NumPy reference
.venv\Scripts\python experiments\run_experiment.py # steps 1-4, about 15 s
.venv\Scripts\python experiments\run_repair.py     # step 5, about 5 min
```

## The system

`src/cruise/sim.py` is a longitudinal car model with mass 1500 kg, aerodynamic drag, rolling resistance and a road grade:

    m dv/dt = F − drag·v² − rolling − m·g·grade(t)

A PI controller sets the force F, clipped to actuator limits, with anti-windup. Each trace is 90 s at 0.1 s steps. A **scenario** sets the initial speed (70–100 km/h), a new set speed at t = 5 s (60–120 km/h), and a hill (0–8 % grade starting at 20–40 s and lasting 5–20 s).

| | Kp (N per m/s) | Ki | max force |
|---|---|---|---|
| baseline | 1200 | 150 | 6000 N |
| updated (OTA) | 450 | 30 | 2600 N |

## The requirements

All three hold on every baseline trace. Robustness is in km/h: positive means satisfied with that margin, negative means violated by that much.

| id | plain English | STL (RTAMT) |
|---|---|---|
| R1-settle | Whenever the speed error exceeds 5 km/h, it falls below 1 km/h within 10 s. | `always[0:45]((err > 5) implies (eventually[0:10](err < 1)))` |
| R2-overshoot | Never more than 4 km/h past the target, in the direction of the change. | `always[0:90](over <= 4)` |
| R3-hold | From 20 s on, stay within 4 km/h of the target, hills included. | `always[20:90](err <= 4)` |

A first version of R2 said "never more than 3 km/h *above* the target". It failed even on the baseline, because lowering the set speed from 100 to 60 km/h puts the car 40 km/h "above target" the instant it changes. That bug was in the requirement, not the controller, so `over` is now measured in the direction of the set-speed change.

## Results

### Steps 1–4: what the update breaks (50 random scenarios, same scenarios for both controllers)

| requirement | baseline pass | updated pass | updated worst robustness |
|---|---|---|---|
| R1-settle | 100 % | 58 % | −4.62 |
| R2-overshoot | 100 % | 72 % | −4.56 |
| R3-hold | 100 % | 48 % | −4.56 |

![example](results/fig_example.png)
![robustness](results/fig_robustness.png)

The updated controller is slower (lower gains, less force) and, with less force, its integrator winds up on hills. So it settles late (R1), overshoots after saturation (R2) and sags on hills (R3).

### Step 5a: choosing a repair for R1 (same 50 traces)

R1 is treated as a template `(trigger, deadline, tolerance)`, starting from the original `(5, 10, 1)`. A grid of 2002 candidates was scored; 1279 are correct on the suite. Of those, **143 are vacuous** (the precondition never fires) and **321 are self-satisfying** (tolerance ≥ trigger, so the requirement constrains nothing).

| how the repair was chosen | repair | suite robustness | precondition fires on | distance from original |
|---|---|---|---|---|
| biggest robustness margin ("correctness only") | `err > 60 → within 25 s, err < 20` | +20.0 | **0 % (vacuous)** | 6.40 |
| nearest correct edit | `err > 6 → within 18 s, err < 1` | +0.30 | 74 % | 0.77 |
| correct + desirable (non-vacuous, not self-satisfying, closest) | `err > 6 → within 18 s, err < 1` | +0.30 | 74 % | 0.77 |

The biggest-margin "repair" passes every held-out trace because it can never fail, which is the point Babikian et al. make: correctness alone does not pick useful repairs. In this small template the nearest correct edit already happens to be desirable. The two rankings would diverge with a richer search space, such as the structural edits in the paper.

### Step 5b: falsification-guided repair vs adding random traces

Start from only **8** traces. Repair R1 (correct + desirable). Then run a falsifier on the repaired R1: 120 random scenarios plus 60 hill-climbing steps, minimising robustness on the updated controller. If it finds a violating scenario, add that trace and repair again. The comparison adds one *random* trace per round instead. Every repair is scored on **300 held-out** random scenarios.

| round | suite | falsification-guided repair | held-out pass | random-trace repair | held-out pass | falsifier worst robustness |
|---|---|---|---|---|---|---|
| 0 | 8 | `5 → 12 s, < 1` | 77 % | `5 → 12 s, < 1` | 77 % | −3.39 |
| 1 | 9 | `5 → 18 s, < 1` | 99 % | `5 → 15 s, < 1` | 94 % | −3.39 |
| 2 | 10 | `12 → 10 s, < 1` | **80 %** | `5 → 15 s, < 1` | 94 % | −5.78 |
| 3 | 11 | `5 → 25 s, < 1` | 100 % | `5 → 15 s, < 1` | 94 % | −0.41 |
| 4 | 12 | `5 → 30 s, < 1` | 100 % | `5 → 15 s, < 1` | 94 % | **+0.25** (none found) |

![cegis](results/fig_cegis.png)

Spending the same simulation budget (900 runs) on random traces instead gives `6 → 20 s, < 1`, which also passes 100 % of the held-out set.

Finally, both final repairs were attacked by a **fresh falsifier run** (a new seed, same budget):

| final repair | fresh falsifier worst robustness | scenario it found |
|---|---|---|
| falsification-guided `5 → 30 s, < 1` | **−0.41 (broken)** | 100 → 60 km/h, 7 % hill at 36–48 s |
| random, same budget `6 → 20 s, < 1` | +0.41 (held) | 100 → 103 km/h, 2 % hill |

### What this shows, and what it does not

- **Per trace, falsified traces are far more informative.** With 12 traces, the falsification-guided repair passes all 300 held-out scenarios. Adding random traces one at a time plateaus at 94 %.
- **Per simulation, random sampling did as well here.** The falsifier spent 900 simulations. Putting those 900 random runs straight into the suite also gives a repair that passes 100 % of the held-out set. With a simulator this cheap, brute force is competitive. Falsification pays off when simulations are expensive or the failing region is rare, and this toy has neither.
- **The loop stopped because the falsifier's budget ran out, not because the repair was right.** A fresh falsifier run broke the final repair. "No counterexample in 180 simulations" is evidence, not verification, and this run shows how weak that evidence can be.
- **The loop is not monotone, and weakening the precondition is the trap.** In round 2 the closest correct edit raised the *trigger* from 5 to 12 instead of extending the deadline, and held-out pass dropped to 80 %. Raising the trigger hides violations by making the precondition fire less often. Implication is scored as `max(−pre, post)`, so this kind of weakening looks cheap. The same effect helps the random repair survive the fresh falsifier: with trigger 6, a hill sag of 5–6 km/h no longer counts. A real tool would need a guard, such as a minimum-activation constraint or a penalty on raising the trigger.
- **Held-out random scenarios rarely contain the worst cases.** Both final repairs pass 100 % of the held-out set, yet one of them breaks under targeted search. Held-out pass rate and falsification measure different things.
- **Limits of this toy.** Three numeric parameters and a fixed formula shape (the paper edits structure too). A hand-written simulator, not Simulink. One requirement at a time. A falsifier much simpler than Hecate or S-TaLiRo. The repair search uses a NumPy robustness implementation that `tests/test_monitor.py` checks against RTAMT, and each chosen repair is re-checked with RTAMT.

## Layout

```
src/cruise/sim.py           simulator, controllers, scenarios
src/cruise/requirements.py  STL requirements and RTAMT monitoring
src/cruise/reference.py     independent NumPy robustness (for cross-checking and fast search)
src/cruise/repair.py        repair candidates, desirability, falsifier
experiments/                the two experiment scripts
tests/test_monitor.py       RTAMT vs NumPy reference
results/                    CSV/JSON outputs and figures
```
