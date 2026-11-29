"""Step 5: repair R1 for the updated controller, then test the repair.

Part A - why correctness alone is not enough.
    On the same 50-trace suite as run_experiment.py, compare three ways of
    choosing a repair: the biggest robustness margin, the nearest correct
    edit, and the desirability-aware choice.

Part B - falsification-guided repair (the counterexample loop).
    Repair R1 from a small suite (8 traces), then repeatedly search for a
    scenario that breaks the current repair; if one is found, add its trace
    to the suite and repair again. Compare against adding random traces
    instead. Every repair is judged on 300 held-out random scenarios.

Writes results/repair.json and results/fig_cegis.png.
Run from the repo root:  python experiments/run_repair.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cruise import repair as rp  # noqa: E402
from cruise.requirements import robustness  # noqa: E402
from cruise.sim import UPDATED, random_scenario, simulate  # noqa: E402

OUT = ROOT / "results"
SUITE_SEED, SUITE_N = 2026, 50          # same suite as run_experiment.py
TRAIN_SEED, TRAIN_N = 11, 8             # small starting suite for Part B
HELDOUT_SEED, HELDOUT_N = 99, 300
MAX_ROUNDS = 8


def traces(seed: int, n: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [simulate(UPDATED, random_scenario(rng)) for _ in range(n)]


def describe(c: rp.Candidate) -> dict:
    return {
        "trigger": c.trigger, "deadline": c.deadline, "tolerance": c.tolerance,
        "formula": c.formula(), "suite_robustness": round(c.suite_rob, 3),
        "activation": round(c.activation, 3), "distance": round(c.distance, 3),
        "vacuous": c.vacuous, "self_satisfying": c.self_satisfying,
    }


def heldout_check(params, held: list[dict], errs: list[np.ndarray]) -> dict:
    robs = np.array([rp.ref.settle(e, *params) for e in errs])
    return {"pass_rate": float((robs >= 0).mean()), "min_robustness": float(robs.min())}


def part_a(held, held_errs) -> dict:
    suite = traces(SUITE_SEED, SUITE_N)
    errs = [t["err"] for t in suite]
    cands = rp.all_candidates(errs)
    orig = rp.score(rp.ORIGINAL, errs)
    picks = {
        "max_robustness": rp.pick_max_robustness(cands),
        "nearest_correct": rp.pick_nearest_correct(cands),
        "desirable": rp.pick_desirable(cands, orig.activation),
    }
    n_correct = sum(c.correct for c in cands)
    n_vac = sum(c.correct and c.vacuous for c in cands)
    n_self = sum(c.correct and c.self_satisfying for c in cands)

    print("\nPart A: choosing a repair on the 50-trace suite")
    print(f"  original {orig.formula()}  suite rob {orig.suite_rob:.2f}, fires on {orig.activation:.0%}")
    print(f"  grid: {len(cands)} candidates, {n_correct} correct "
          f"({n_vac} of them vacuous, {n_self} self-satisfying)")
    out = {"original": describe(orig), "grid_size": len(cands), "n_correct": n_correct,
           "n_correct_vacuous": n_vac, "n_correct_self_satisfying": n_self, "picks": {}}
    for name, c in picks.items():
        h = heldout_check(c.params, held, held_errs)
        # Confirm the chosen repair with RTAMT itself, not only the NumPy reference.
        rt = min(robustness(c.formula(), ("err",), t) for t in suite)
        assert np.isclose(rt, c.suite_rob), (rt, c.suite_rob)
        flags = [f for f, on in (("VACUOUS", c.vacuous), ("SELF-SATISFYING", c.self_satisfying)) if on]
        print(f"  {name:<16} {c.formula()}  rob {c.suite_rob:.2f}  fires {c.activation:.0%}  "
              f"dist {c.distance:.2f}  held-out pass {h['pass_rate']:.0%}  {' '.join(flags)}")
        out["picks"][name] = {**describe(c), "heldout": h}
    return out


def part_b(held, held_errs) -> dict:
    print("\nPart B: falsification-guided repair vs adding random traces")
    rng = np.random.default_rng(7)
    rand_rng = np.random.default_rng(8)
    start = traces(TRAIN_SEED, TRAIN_N)
    cegis_errs = [t["err"] for t in start]
    random_errs = list(cegis_errs)
    rows = []
    sims = 0
    for rnd in range(MAX_ROUNDS + 1):
        c_rep = rp.repair(cegis_errs)
        r_rep = rp.repair(random_errs)
        c_h = heldout_check(c_rep.params, held, held_errs)
        r_h = heldout_check(r_rep.params, held, held_errs)
        row = {"round": rnd, "suite_size": len(cegis_errs), "simulations": sims,
               "cegis": {**describe(c_rep), "heldout": c_h},
               "random": {**describe(r_rep), "heldout": r_h}}
        sc, rob, used = rp.falsify(c_rep.params, rng)
        sims += used
        row["falsifier"] = {"robustness": round(rob, 3), "scenario": rp.scenario_str(sc)}
        rows.append(row)
        print(f"  round {rnd}: suite {len(cegis_errs):>2} | falsification-guided "
              f"(trig {c_rep.trigger:g}, {c_rep.deadline:g} s, tol {c_rep.tolerance:g}) "
              f"held-out {c_h['pass_rate']:.0%} | random "
              f"(trig {r_rep.trigger:g}, {r_rep.deadline:g} s, tol {r_rep.tolerance:g}) "
              f"held-out {r_h['pass_rate']:.0%} | falsifier min rob {rob:+.2f}")
        if rob >= 0:
            print(f"  no counterexample found in {used} simulations; stopping.")
            break
        cegis_errs.append(simulate(UPDATED, sc)["err"])
        random_errs.append(simulate(UPDATED, random_scenario(rand_rng))["err"])

    # Same simulation budget spent on random traces instead of falsification.
    budget_rng = np.random.default_rng(9)
    budget_errs = [t["err"] for t in start] + [
        simulate(UPDATED, random_scenario(budget_rng))["err"] for _ in range(sims)]
    b_rep = rp.repair(budget_errs)
    b_h = heldout_check(b_rep.params, held, held_errs)
    print(f"  random suite with the same simulation budget ({TRAIN_N}+{sims} traces): "
          f"(trig {b_rep.trigger:g}, {b_rep.deadline:g} s, tol {b_rep.tolerance:g}) "
          f"held-out {b_h['pass_rate']:.0%}")

    # Held-out random scenarios rarely hit the worst cases. Attack each final
    # repair with a fresh falsifier run (new seed) to see which one survives.
    attacks = {}
    for name, cand in (("falsification_guided", rp.repair(cegis_errs)), ("same_budget_random", b_rep)):
        sc, rob, _ = rp.falsify(cand.params, np.random.default_rng(123))
        attacks[name] = {"params": cand.params, "robustness": round(rob, 3),
                         "scenario": rp.scenario_str(sc)}
        print(f"  fresh falsifier vs {name}: min rob {rob:+.2f} ({rp.scenario_str(sc)})")
    return {"rounds": rows, "same_budget_random": {**describe(b_rep), "heldout": b_h,
                                                   "suite_size": len(budget_errs)},
            "fresh_falsifier": attacks}


def plot(b: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = [r["round"] for r in b["rounds"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rounds, [100 * r["cegis"]["heldout"]["pass_rate"] for r in b["rounds"]],
            "o-", label="add falsified trace")
    ax.plot(rounds, [100 * r["random"]["heldout"]["pass_rate"] for r in b["rounds"]],
            "s--", label="add random trace")
    ax.axhline(100 * b["same_budget_random"]["heldout"]["pass_rate"], color="gray", lw=1,
               ls=":", label="random, same simulation budget")
    ax.set_xticks(rounds)
    ax.set_xlabel("round (one trace added per round)")
    ax.set_ylabel("held-out pass rate of repair (%)")
    ax.set_title("Repairing R1 from 8 traces: falsification vs random traces")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_cegis.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    held = traces(HELDOUT_SEED, HELDOUT_N)
    held_errs = [t["err"] for t in held]
    a = part_a(held, held_errs)
    b = part_b(held, held_errs)
    (OUT / "repair.json").write_text(json.dumps({"part_a": a, "part_b": b}, indent=2))
    plot(b)


if __name__ == "__main__":
    main()
