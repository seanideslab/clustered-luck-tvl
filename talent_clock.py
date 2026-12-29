"""Does each talent have its own payback time, and does it set that agent's best retreat?

Symmetric model, 500 events, 640 steps. All durations are played on common event paths and the
gains are kept per talent band. While agents seek, their good and bad contacts are counted too.

Usage: python talent_clock.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import scaling
from model import make_population

EDGES = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)     # ten talent bands
STEPS, N_STEPS, N_CAREERS = (0.5, 1.0, 2.0, 4.0), 640, 15


def simulate(job):
    """Per band and duration: summed gain, and good and bad contacts met while seeking."""
    step_length, p = job
    talent, _ = make_population(100 + p, False)
    band = np.digitize(talent, EDGES)
    n, bands = len(talent), len(EDGES) + 1
    durations = np.array(scaling.duration_grid(N_STEPS))
    m = len(durations)
    gain, good_met, bad_met = np.zeros((3, m, bands))
    for i in range(N_CAREERS):
        step, agent, is_good, near, u = scaling.record_contacts(
            np.random.default_rng([11, p, i]), step_length=step_length, n_steps=N_STEPS)
        value = np.where(is_good, u[1] < talent[agent], -1.0 * (u[3] >= talent[agent]))
        bounds = np.searchsorted(step, np.arange(N_STEPS + 1))
        until = np.zeros((m, n), int)
        for t in range(N_STEPS):
            c = slice(bounds[t], bounds[t + 1])
            who, inverse = np.unique(agent[c], return_inverse=True)
            k = len(who)
            if k == 0:
                continue
            seeking = (until[:, who] <= t)[:, inverse]
            cell = (np.arange(m)[:, None] * k + inverse).ravel()
            change = np.bincount(cell, ((seeking | near[c]) * value[c]).ravel(), m * k)
            change = change.reshape(m, k)
            until[:, who] = np.where(change < 0, t + 1 + durations[:, None], until[:, who])
            group = (np.arange(m)[:, None] * bands + band[who]).ravel()
            gain += np.bincount(group, change.ravel(), m * bands).reshape(m, bands)
            group = (np.arange(m)[:, None] * bands + band[agent[c]]).ravel()
            for met, kind in ((good_met, is_good[c]), (bad_met, ~is_good[c])):
                met += np.bincount(group, (seeking & kind).ravel(), m * bands).reshape(m, bands)
    size = np.bincount(band, minlength=bands)
    return dict(step=step_length, population=p, durations=durations.tolist(), size=size.tolist(),
                talent=np.bincount(band, talent, bands).tolist(),
                gain=(gain / N_CAREERS).tolist(), good=good_met.tolist(), bad=bad_met.tolist())


def main():
    with Pool() as pool:
        rows = pool.map(simulate, [(d, p) for p in range(20) for d in STEPS], chunksize=1)
    Path("results/talent_clock.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
