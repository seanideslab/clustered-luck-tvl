"""Three checks of statistical detail.

errors        Monte Carlo standard errors of the 16 simulated variances behind Section 3, by a
              jackknife over careers (agents of one career share its events).
environment   Three orders of the same encounters: as they happened, shuffled within each career,
              and shuffled across all 30 careers of an agent. The second order removes timing, the
              third also removes differences between the surroundings of one career and the next.
filter        TvL-W by talent band: retreat after every net loss, or only after losses above 0.2
              doublings, so that the fee of a failed retry no longer triggers it.
horizon       Best retreat after 40 to 1,280 steps, read off the same careers at checkpoints.

Usage: python statistics_checks.py [errors] [environment] [filter] [horizon]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import memory
import scaling
from extra import BANDS, timed_retreat
from model import PASSIVE, SEEK, WORLDS, make_population, simulate_career

CHECKPOINTS = (40, 80, 160, 320, 640, 1280)


def errors(job):
    n_events, step, scattered = job
    talent, traits = make_population(0, False)
    exposure = np.full(len(talent), PASSIVE)
    n = 400 if n_events < 1000 else 150
    x = np.array([simulate_career(talent, traits, np.random.default_rng(s), lambda t, last: exposure,
                                  n_events=n_events, step_length=step, scattered=scattered)[0]
                  for s in range(n)])
    total, square = x.sum(0), (x ** 2).sum(0)
    left = [((square - x[i] ** 2) - (total - x[i]) ** 2 / (n - 1)).mean() / (n - 2)
            for i in range(n)]
    error = np.sqrt((n - 1) / n * ((np.array(left) - np.mean(left)) ** 2).sum())
    return dict(n_events=n_events, step=step, scattered=scattered, careers=n,
                variance=float(x.var(0, ddof=1).mean()), standard_error=float(error))


def environment(job):
    world, step_length, p, n_careers = job
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population(100 + p, with_traits)
    n = len(talent)
    best = memory.fixed_exposure_value(talent, traits, symmetric).argmax(0)
    seek = np.full(n, SEEK)
    careers = [memory.record_contacts(np.random.default_rng([11, p, i]), step_length=step_length)
               for i in range(n_careers)]
    career = np.concatenate([np.full(len(c[0]), i) for i, c in enumerate(careers)])
    step, agent, is_good, level = (np.concatenate([c[k] for c in careers]) for k in range(4))
    draws = np.concatenate([c[4] for c in careers], axis=1)
    rng = np.random.default_rng([31, p])
    slots = n_careers * memory.N_STEPS
    across = np.argsort(rng.random((n, slots)), axis=1)[agent, career * memory.N_STEPS + step]
    within = np.empty(len(step), int)
    for i in range(n_careers):
        mine = career == i
        within[mine] = i * memory.N_STEPS + memory.shuffle_steps(
            step[mine], agent[mine], np.random.default_rng([13, p, i]))
    out = {}
    for name, slot in (("original", career * memory.N_STEPS + step), ("within", within),
                       ("across", across)):
        gain = np.zeros(3)
        for i in range(n_careers):
            c = np.flatnonzero(slot // memory.N_STEPS == i)
            contacts = (slot[c] % memory.N_STEPS, agent[c], is_good[c], level[c], draws[:, c])
            gain += [memory.play(contacts, talent, traits, symmetric, timed_retreat(base, h)
                                 )[0].mean() / n_careers
                     for base, h in ((best, 0), (seek, 1), (seek, 9 if step_length > 1 else 27))]
        out[name] = (gain[1:] - gain[0]).tolist()          # one step, and the longer retreat
    return dict(world=world, step=step_length, population=p, advantage=out)


def filtered(job):
    """Five-step retreat minus the trait rule, per talent band, without and with the filter."""
    step_length, p = job
    talent, traits = make_population(100 + p, True)
    band = np.digitize(talent, BANDS)
    best = memory.fixed_exposure_value(talent, traits, False).argmax(0)
    seek = np.full(len(talent), SEEK)
    gain = np.zeros((3, len(talent)))
    for i in range(30):
        contacts = memory.record_contacts(np.random.default_rng([11, p, i]),
                                          step_length=step_length)
        for k, (base, h, limit) in enumerate(((best, 0, 1e-9), (seek, 5, 1e-9), (seek, 5, 0.2))):
            gain[k] += memory.play(contacts, talent, traits, False, timed_retreat(base, h),
                                   limit)[0] / 30
    return dict(step=step_length, population=p,
                advantage=[[float((g - gain[0])[band == b].mean()) for b in range(3)]
                           for g in gain[1:]])


def horizon(job):
    """Mean gain up to each checkpoint, per duration (symmetric model, 500 events)."""
    step_length, p = job
    talent, _ = make_population(100 + p, False)
    n, durations = len(talent), np.array(scaling.duration_grid(640))
    m, n_steps = len(durations), CHECKPOINTS[-1]
    saved = np.zeros((len(CHECKPOINTS), m))
    for i in range(20):
        step, agent, is_good, near, u = scaling.record_contacts(
            np.random.default_rng([11, p, i]), step_length=step_length, n_steps=n_steps)
        value = np.where(is_good, u[1] < talent[agent], -1.0 * (u[3] >= talent[agent]))
        bounds = np.searchsorted(step, np.arange(n_steps + 1))
        until, total = np.zeros((m, n), int), np.zeros(m)
        for t in range(n_steps):
            c = slice(bounds[t], bounds[t + 1])
            who, inverse = np.unique(agent[c], return_inverse=True)
            k = len(who)
            if k:
                seeking = (until[:, who] <= t)[:, inverse]
                cell = (np.arange(m)[:, None] * k + inverse).ravel()
                change = np.bincount(cell, ((seeking | near[c]) * value[c]).ravel(),
                                     m * k).reshape(m, k)
                until[:, who] = np.where(change < 0, t + 1 + durations[:, None], until[:, who])
                total += change.sum(1)
            if t + 1 in CHECKPOINTS:
                saved[CHECKPOINTS.index(t + 1)] += total / n / 20
    return dict(step=step_length, population=p, durations=durations.tolist(), gain=saved.tolist())


CHECKS = {
    "errors": (errors, [(n, s, False) for n in (125, 500, 2000, 8000) for s in (0.5, 2.0, 8.0)]
               + [(n, 2.0, True) for n in (125, 500, 2000, 8000)]),
    "environment": (environment, [(w, d, p, 30) for w in ("symmetric", "TvL-W")
                                  for d in (0.5, 1.0, 2.0) for p in range(20)]),
    "filter": (filtered, [(d, p) for d in (0.5, 2.0) for p in range(20)]),
    "horizon": (horizon, [(d, p) for d in (0.5, 1.0, 2.0) for p in range(20)]),
}


def main(names):
    with Pool() as pool:
        for name in names or CHECKS:
            function, jobs = CHECKS[name]
            rows = pool.map(function, jobs, chunksize=1)
            Path(f"results/{name}.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
