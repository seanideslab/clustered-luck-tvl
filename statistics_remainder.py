"""Where the remainder of Table 2 comes from, and the growth rate behind Section 5.

remainder     Advantage of retreat over the trait rule after shuffling encounters across all 30
              careers of an agent, split by talent and by what the rule gives up. In TvL-W it is
              repeated with the recovery cost switched off.
localization  Largest growth rate per step of the expected capital multiplier of one favorable
              event around an agent of talent 0.6, on a radial grid.

Usage: python statistics_remainder.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import memory
import replay
from extra import timed_retreat
from memory_theory import step_kernel
from model import SEEK, WORLDS, make_population

SETTINGS = (("symmetric", 0.5), ("symmetric", 1.0), ("symmetric", 2.0),
            ("TvL-W", 0.5), ("TvL-W", 1.0), ("TvL-W", 2.0))
PARTS = ("remainder", "T below 0.5", "T at least 0.5", "retreat minus constant seeking",
         "constant seeking minus trait rule")


def remainder(job):
    world, d, p = job
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population(100 + p, with_traits)
    n, low = len(talent), talent < 0.5
    best = memory.fixed_exposure_value(talent, traits, symmetric).argmax(0)
    seek = np.full(n, SEEK)
    careers = [memory.record_contacts(np.random.default_rng([11, p, i]), step_length=d)
               for i in range(30)]
    career = np.concatenate([np.full(len(c[0]), i) for i, c in enumerate(careers)])
    step, agent, good, level = (np.concatenate([c[k] for c in careers]) for k in range(4))
    draws = np.concatenate([c[4] for c in careers], axis=1)
    order = np.argsort(np.random.default_rng([31, p]).random((n, 30 * 80)), axis=1)
    slot = order[agent, career * 80 + step]
    out = {}
    for cost in (True, False) if with_traits else (True,):
        gain = np.zeros((4, n))
        for i in range(30):
            c = np.flatnonzero(slot // 80 == i)
            contacts = (slot[c] % 80, agent[c], good[c], level[c], draws[:, c])
            for k, (base, h) in enumerate(((best, 0), (seek, 0), (seek, 1), (seek, LONG[d]))):
                gain[k] += replay.play(contacts, talent, traits, symmetric,
                                       timed_retreat(base, h), cost)[0] / 30
        trait, constant = gain[:2]
        for h, g in ((1, gain[2]), (LONG[d], gain[3])):
            diff = g - trait
            out[f"{h} steps, recovery {'on' if cost else 'off'}"] = [
                float(x) for x in (diff.mean(), (diff * low).mean(), (diff * ~low).mean(),
                                   (g - constant).mean(), (constant - trait).mean())]
    return dict(world=world, step=d, population=p, seeking_share=float((best == SEEK).mean()),
                low_share=float(low.mean()), parts=out)


LONG = {0.5: 27, 1.0: 17, 2.0: 9}


def growth_rate(radius, d, talent=0.6, dr=0.125, r_max=113.4, tol=1e-12):
    """Dominant eigenvalue of (transition kernel) x (multiplier). The grid is a disc with the
    area of the periodic world. Steps across its edge stay in place, so the rate without any
    encounter is exactly one."""
    kernel = step_kernel(d, dr, r_max).T
    kernel[np.diag_indices_from(kernel)] += 1 - kernel.sum(1)
    weight = np.where((np.arange(len(kernel)) + 1) * dr <= radius + 1e-9, 1 + talent, 1.0)
    v, rate = np.ones(len(kernel)), 0.0
    for _ in range(20000):
        v = kernel @ (weight * v)
        old, rate = rate, v.max()
        v /= rate
        if abs(rate - old) < tol:
            break
    return float(rate)


if __name__ == "__main__":
    with Pool() as pool:
        rows = pool.map(remainder, [(w, d, p) for w, d in SETTINGS for p in range(20)])
    table = []
    for world, d in SETTINGS:
        mine = [r for r in rows if (r["world"], r["step"]) == (world, d)]
        for name in mine[0]["parts"]:
            x = np.array([r["parts"][name] for r in mine])
            half = 2.093 * x.std(0, ddof=1) / 20 ** 0.5
            table.append(dict(world=world, step=d, rule=name,
                              **{k: [float(a), float(b)] for k, a, b in zip(PARTS, x.mean(0), half)}))
            print(world, d, name, x.mean(0).round(4), "+-", half.max().round(4))
        print("   seeking share", np.mean([r["seeking_share"] for r in mine]).round(4),
              "low share", np.mean([r["low_share"] for r in mine]).round(4))
    rates = [dict(radius=r, step=2.0, dr=dr, r_max=m, rate=growth_rate(r, 2.0, dr=dr, r_max=m))
             for r in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0) for dr, m in ((0.125, 113.4), (0.0625, 70.0),(0.125,70.0))]
    for r in rates:
        print(r, "80 steps:", r["rate"] ** 80)
    Path("results/remainder.json").write_text(json.dumps(dict(remainder=table, growth_rates=rates), indent=1))
