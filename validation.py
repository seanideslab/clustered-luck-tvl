"""Peaks of Table 6, held-out predictions (holdout.csv) and the theory from both sides.

Run after experiments.py. Prints validation.txt.
"""
import csv
import json

import numpy as np

import scaling

STEPS = [0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0]
rows = json.load(open("results/scaling.json"))


def best(settings, step, world="symmetric"):
    chosen = [r for r in rows if r["settings"] == str(settings) and r["step"] == step]
    assert len(chosen) == 20
    return scaling.best_duration(chosen[0]["durations"],
                                 np.mean([r["gain"][world] for r in chosen], axis=0))


events, step, observed = np.array([(n, d, best(n, d))
                                   for n in (125, 250, 500, 1000) for d in STEPS]).T
payback = scaling.payback_time(0.6, n_events=events)
size = step ** 2 / 4
print(scaling.scaling_fit(step, observed, payback))

with open("holdout.csv", "w") as f:
    out = csv.writer(f)
    out.writerow(["fold", "events", "d", "observed", "prediction", "absolute_percent_error",
                  "offset"])
    for name, values in (("events", events), ("step", step)):
        for target in np.unique(values):
            known = values != target
            offset = scaling.scaling_fit(step[known], observed[known], payback[known])["offset"]
            curve, _ = scaling.collapse(step[known], observed[known], payback[known], offset)
            predicted = np.exp(np.polyval(curve, np.log(payback * size))) / size - offset
            error = 100 * abs(predicted / observed - 1)
            print(name, target, offset, error[~known].mean(), error[~known].max())
            for j in np.where(~known)[0]:
                out.writerow([name, events[j], step[j], observed[j], predicted[j], error[j],
                              offset])

for case, world in ((500, "symmetric"), ("clean", "TvL-W"), (500, "TvL-W"), (500, "TvL")):
    print(case, world, [round(best(case, d, world), 1) for d in STEPS])
print("short", best("short", 0.5), best("short", 2.0))

theory = json.load(open("results/scaling_theory.json"))
for world, clean, densities in (("symmetric", False, (125, 250, 500, 1000)),
                                ("TvL-W", True, (500,)), ("TvL-W", False, (500,))):
    simulated = np.array([best("clean" if clean else n, d, world)
                          for n in densities for d in STEPS])
    low, high = (np.array([next(c["best"] for r in theory
                                if r["step"] == d and r["closure"] == closure
                                for c in r["curves"] if c["world"] == world
                                and c["clean"] == clean and c["n_events"] == n)
                           for n in densities for d in STEPS]) for closure in ("product", "floor"))
    for name, value in (("independent", low), ("exclusive with floor", high),
                        ("geometric mean", np.sqrt(low * high))):
        error = 100 * (value / simulated - 1)
        print(world, "clean" if clean else "all losses", name, "error %",
              np.sort(error).round(1).tolist())
    print("  enclosed:", int(((low < simulated) & (simulated < high)).sum()), "of", len(simulated))

# Exponents of the theory with and without late returns for d <= 2.8. Without returns the best
# duration at d = 4 is zero.
no_returns = json.load(open("results/no_returns.json"))
for closure in ("product", "floor"):
    with_returns = [(c["n_events"], r["step"], c["best"]) for r in theory
                    if r["closure"] == closure and r["step"] < 4 for c in r["curves"]
                    if c["world"] == "symmetric" and c["best"] > 0]
    without = [(int(n), r["step"], best) for r in no_returns if r["closure"] == closure
               for n, best in r["best"].items() if best > 0]
    for name, points in (("all returns", with_returns), ("no late returns", without)):
        n, d, best_h = np.array(points).T
        fit = scaling.scaling_fit(d, best_h, scaling.payback_time(0.6, n_events=n))
        print("theory", closure, name, len(points), {k: round(v, 3) for k, v in fit.items()})
