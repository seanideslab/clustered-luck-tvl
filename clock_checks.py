"""What does the two-clock scaling survive? Run after experiments.py, slow_events.py and talent_clock.py.

counterexamples  The offset fit applied to pure power laws that break the scaling relation.
ranges           The offset fit restricted to short steps, with bootstrap intervals.
lattice          A test without any fit. Halving d and quartering N multiplies both clocks by four,
                 so h* + h0 must grow fourfold: the exponent ln[h(N/4, d/2) / h(N, d)] / ln 4 tends to
                 one for long retreats, and it is constant for a pure power law. It includes the
                 slower events that no fit has seen (slow_events.json).
individuals      Best retreat of ten talent bands against the curve of the population fit, read at
                 each band's own payback time t_p [(1-T)/T] / [(1-0.6)/0.6].

Usage: python clock_checks.py        (writes results/clock_checks.json)
"""
import json
from pathlib import Path

import numpy as np

import scaling

HERE = Path(__file__).resolve().parent
STEPS, EVENTS = (0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0), (125, 250, 500, 1000)


def load(name):
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def main():
    rows = [r for r in load("scaling") if r["settings"] in map(str, EVENTS)]
    durations = rows[0]["durations"]
    gains = {(n, d): np.array([r["gain"]["symmetric"] for r in rows
                               if r["n_events"] == n and r["step"] == d])
             for n in EVENTS for d in STEPS}
    n, d = np.array(list(gains), float).T
    payback = scaling.payback_time(0.6, n_events=n)
    best = np.array([scaling.best_duration(durations, g.mean(0)) for g in gains.values()])
    design = np.column_stack([np.ones(len(d)), np.log(payback), np.log(2 / d)])
    plain = np.linalg.lstsq(design, np.log(best), rcond=None)[0]
    out = dict(plain_power=dict(alpha=plain[1], beta=plain[2]), counterexamples=[])

    for a, b in ((plain[1], plain[2]), (0.9, 0.9), (0.75, 0.75), (0.8, 0.6)):
        fake = design @ [0, a, b]
        fake = np.exp(fake - fake.mean() + np.log(best).mean())
        out["counterexamples"].append(dict(true_alpha=a, true_beta=b,
                                           **scaling.scaling_fit(d, fake, payback)))

    rng = np.random.default_rng(1)
    draws = rng.integers(0, 20, (1000, 20))
    boot = np.array([[scaling.best_duration(durations, g[i].mean(0)) for g in gains.values()]
                     for i in draws])
    out["ranges"] = []
    for longest in (4.0, 2.8, 2.0, 1.4, 1.0, 0.7):
        k = d <= longest
        fits = [scaling.scaling_fit(d[k], b[k], payback[k])["offset"] for b in boot]
        out["ranges"].append(dict(longest=longest, points=int(k.sum()),
                                  interval=np.percentile(fits, [2.5, 97.5]).tolist(),
                                  **scaling.scaling_fit(d[k], best[k], payback[k])))

    slow = load("slow_events")
    for key in sorted({(r["n_events"], r["step"]) for r in slow}):
        gains[key] = np.array([r["gain"] for r in slow if (r["n_events"], r["step"]) == key])
    grid = {key: slow[0]["durations"] if key[1] < 0.5 else durations for key in gains}
    estimate = {key: scaling.best_duration_interval(grid[key], g) for key, g in gains.items()}
    offset = scaling.scaling_fit(d, best, payback)["offset"]
    out["lattice"] = []
    for (events, step), h in estimate.items():
        near = next((k for k in estimate if k[0] == events * 4 and abs(k[1] - 2 * step) < 1e-9), None)
        if near is None:
            continue
        h2 = estimate[near]
        spread = np.hypot(np.log(h[2] / h[1]), np.log(h2[2] / h2[1])) / 2
        exponent = np.log(h[0] / h2[0]) / np.log(4)
        out["lattice"].append(dict(
            events=events, step=step, slow=step < 0.5, best=h, partner=h2[0],
            exponent=exponent, half_width=spread / np.log(4), offset=(h[0] - 4 * h2[0]) / 3,
            predicted=4 * (h2[0] + offset) - offset,
            predicted_power=float(np.exp(plain @ [1, np.log(scaling.payback_time(0.6, n_events=events)),
                                                  np.log(2 / step)]))))

    curve, _ = scaling.collapse(d, best, payback, offset)
    bands = load("talent_clock")
    out["individuals"] = []
    for step in (0.5, 1.0, 2.0, 4.0):
        group = [r for r in bands if r["step"] == step]
        size = np.array([r["size"] for r in group], float)
        talent = np.sum([r["talent"] for r in group], 0) / size.sum(0)
        gain = np.array([r["gain"] for r in group]) / size[:, None, :]
        for k, t in enumerate(talent):
            h = scaling.best_duration_interval(group[0]["durations"], gain[:, :, k])
            own = scaling.payback_time(0.6) * ((1 - t) / t) / (0.4 / 0.6)
            size_factor = step ** 2 / 4
            predicted = np.exp(np.polyval(curve, np.log(own * size_factor))) / size_factor - offset
            out["individuals"].append(dict(step=step, talent=t, payback=own, best=h,
                                           predicted=predicted))
    x = [r for r in out["individuals"] if r["step"] < 4]
    error = np.array([np.log(r["predicted"] / r["best"][0]) for r in x])
    common = np.array([np.log(r["best"][0]) for r in x])
    for r in x:
        r["common"] = float(best[(n == 500) & (d == r["step"])][0])
    out["individual_error"] = dict(
        rms=np.sqrt((error ** 2).mean()),
        rms_common=np.sqrt(((np.log([r["common"] for r in x]) - common) ** 2).mean()),
        by_step={str(s): np.sqrt((error[[r["step"] == s for r in x]] ** 2).mean())
                 for s in (0.5, 1.0, 2.0)})
    (HERE / "results" / "clock_checks.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
