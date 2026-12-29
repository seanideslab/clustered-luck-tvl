"""Checks of the renewal theory: contact probabilities within [0, 1] and numerical convergence.

1. The balance c = 1 - f - S assumes that the two risks never overlap. Where they add up to more
   than one it gives a negative contact probability. The script counts how often this happens and
   how far the predicted optimum moves when zero is the lowest value.
2. It changes the outer radius and the width of the annuli and records the predicted optimum.

Usage: python closure_check.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import memory_theory as theory
import scaling
from model import make_population

DURATIONS = [0] + sorted({int(round(h)) for h in np.geomspace(1, 640, 50)})
EVENTS = (125, 250, 500, 1000)


def symmetric_pool():
    talent = np.concatenate([make_population(100 + p, False)[0] for p in range(4)])
    return talent, np.zeros((4, len(talent)))


def standard_radius(d):
    return min(120, 20 + 40 * d)


def optima(d, closure, dr=0.1, r_max=None):
    talent, traits = symmetric_pool()
    model = theory.EventMemory(d, DURATIONS, dr=dr, r_max=r_max or standard_radius(d),
                               closure=closure)
    return [scaling.best_duration(DURATIONS, theory.growth_curve(model, talent, traits, True, n), 3)
            for n in EVENTS]


def lowest_probability(d):
    """Contact probability c(x) of the unfloored balance on the grid of trigger chances and f."""
    model = theory.EventMemory(d, DURATIONS, dr=0.1, r_max=standard_radius(d), closure="product")
    m, K, near = model.m, model.K, model.near
    count = negative = 0
    lowest = highest = 0.0
    for p in theory.P_GRID:
        survive = np.ones(K.shape[0])
        survive[:m] -= p * near
        b, window, done = K[:, :m].toarray(), np.zeros((m, m)), 0
        for h in DURATIONS:
            while done < h:
                window += b[:m]
                b = K @ (survive[:, None] * b)
                done += 1
            A = np.eye(m)
            A[~near] += p * window[~near]
            for f in theory.F_GRID:
                c = np.linalg.solve(A, model.area * np.where(near, 1, 1 - f)) / model.area
                count += 1
                negative += bool(c.min() < -1e-9)
                lowest, highest = min(lowest, c.min()), max(highest, c.max())
    return dict(step=d, nodes=count, negative=negative, lowest=float(lowest),
                highest=float(highest))


def job(args):
    kind, d, closure, dr, scale = args
    if kind == "probability":
        return dict(kind=kind, **lowest_probability(d))
    return dict(kind=kind, step=d, closure=closure, dr=dr, r_max=scale * standard_radius(d),
                scale=scale, best=optima(d, closure, dr, scale * standard_radius(d)))


def main():
    jobs = [("probability", d, None, None, None) for d in (0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)]
    jobs += [("grid", d, c, dr, s) for d in (0.5, 1.0, 2.0, 4.0) for c in ("product", "floor")
             for dr, s in ((0.1, 0.5), (0.1, 0.75), (0.1, 1.0), (0.1, 1.5), (0.05, 1.0))]
    with Pool() as pool:
        rows = pool.map(job, jobs, chunksize=1)
    Path("results/closure_check.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
