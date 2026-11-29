"""Steps 1-4: which requirements break when the controller is updated?

Simulates 50 random scenarios with the baseline controller and with the
"updated" controller (same scenarios, same seed), monitors the three STL
requirements on every trace with RTAMT, and writes:

    results/robustness.csv     one row per (scenario, controller)
    results/summary.json       pass rates and worst-case robustness
    results/fig_example.png    one scenario, both controllers
    results/fig_robustness.png robustness distribution per requirement

Run from the repo root:  python experiments/run_experiment.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cruise.requirements import REQUIREMENTS, suite_robustness  # noqa: E402
from cruise.sim import BASELINE, UPDATED, random_scenario, simulate  # noqa: E402

N_TRACES = 50
SEED = 2026
OUT = ROOT / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    scenarios = [random_scenario(rng) for _ in range(N_TRACES)]

    suites = {c.name: [simulate(c, sc) for sc in scenarios] for c in (BASELINE, UPDATED)}
    rob = {
        (c, r.rid): suite_robustness(r.formula, r.signals, suites[c])
        for c in suites for r in REQUIREMENTS
    }

    # --- per-trace table -------------------------------------------------
    with open(OUT / "robustness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "controller", "v0_kmh", "target_kmh", "grade_pct",
                    "t_hill", "hill_len"] + [r.rid for r in REQUIREMENTS])
        for i, sc in enumerate(scenarios):
            for c in suites:
                w.writerow([i, c, f"{sc.v0_kmh:.1f}", f"{sc.target_kmh:.1f}",
                            f"{sc.grade_pct:.2f}", f"{sc.t_hill:.1f}", f"{sc.hill_len:.1f}"]
                           + [f"{rob[(c, r.rid)][i]:.3f}" for r in REQUIREMENTS])

    # --- summary ---------------------------------------------------------
    summary = {"n_traces": N_TRACES, "seed": SEED, "requirements": {}}
    print(f"{'requirement':<14}{'controller':<10}{'pass':>8}{'min rob':>10}{'median':>9}")
    for r in REQUIREMENTS:
        summary["requirements"][r.rid] = {"text": r.text, "formula": r.formula}
        for c in suites:
            x = rob[(c, r.rid)]
            stats = {
                "pass_rate": float((x >= 0).mean()),
                "min_robustness": float(x.min()),
                "median_robustness": float(np.median(x)),
                "worst_scenario": int(x.argmin()),
            }
            summary["requirements"][r.rid][c] = stats
            print(f"{r.rid:<14}{c:<10}{stats['pass_rate']:>8.0%}{x.min():>10.2f}{np.median(x):>9.2f}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    plot(scenarios, suites, rob)


def plot(scenarios, suites, rob) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Example: the scenario where the updated controller is worst on R1.
    i = int(rob[("updated", "R1-settle")].argmin())
    sc = scenarios[i]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    for c, col in (("baseline", "#2b6cb0"), ("updated", "#c05621")):
        tr = suites[c][i]
        a1.plot(tr["time"], tr["speed"], color=col, label=f"{c} controller")
    a1.plot(tr["time"], tr["target"], "k--", lw=1, label="target")
    a1.set_ylabel("speed (km/h)")
    a1.set_title(f"Scenario {i}: {sc.v0_kmh:.0f}->{sc.target_kmh:.0f} km/h, "
                 f"{sc.grade_pct:.1f}% hill at {sc.t_hill:.0f}-{sc.t_hill + sc.hill_len:.0f} s")
    a1.legend(loc="best")
    a2.fill_between(tr["time"], tr["grade"], color="#718096", alpha=0.5)
    a2.set_ylabel("grade (%)")
    a2.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_example.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, r in zip(axes, REQUIREMENTS):
        data = [rob[("baseline", r.rid)], rob[("updated", r.rid)]]
        ax.boxplot(data, tick_labels=["baseline", "updated"], widths=0.5, showfliers=False)
        for k, d in enumerate(data, start=1):
            ax.scatter(np.full(len(d), k) + np.random.default_rng(0).uniform(-0.12, 0.12, len(d)),
                       d, s=8, alpha=0.5)
        ax.axhline(0, color="red", lw=1)
        ax.set_title(r.rid)
        ax.set_ylabel("robustness (km/h)")
    fig.suptitle("STL robustness per trace (below the red line = violated)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_robustness.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
