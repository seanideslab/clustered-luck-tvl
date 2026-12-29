"""Tests around the main results: talent bands, a rule that combines traits with a timed retreat,
good and bad events of different speeds, and durations checked on fresh populations.

Called from experiments.py.
"""
import numpy as np

import memory
import scaling
from model import AVOID, LOSS, PASSIVE, SEEK, WORLDS, make_population

BANDS = (0.5, 0.7)                        # low, middle and high talent


def timed_retreat(level, h):
    """Avoid for h steps after a loss, otherwise keep each agent's own level."""
    until = np.zeros(len(level), int)

    def choose(t, last_sign):
        if t:
            until[last_sign == LOSS] = t + h
        return np.where(until > t, AVOID, level)

    return choose


def talent_bands(job):
    """Mean and spread of career growth per rule and talent band (symmetric model or TvL-W)."""
    world, step_length, p, n_careers = job
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population(100 + p, with_traits)
    best = memory.fixed_exposure_value(talent, traits, symmetric).argmax(0)
    seek = np.full(len(talent), SEEK)
    rules = {"trait": (best, 0)}
    for h in (1, 5, 9):
        rules[f"retreat {h}"] = (seek, h)
        rules[f"hybrid {h}"] = (best, h)
    gains = {name: [] for name in rules}
    for i in range(n_careers):
        contacts = memory.record_contacts(np.random.default_rng([11, p, i]),
                                          step_length=step_length)
        for name, (level, h) in rules.items():
            gains[name].append(memory.play(contacts, talent, traits, symmetric,
                                           timed_retreat(level, h))[0])
    band = np.digitize(talent, BANDS)
    out = {}
    for name, g in gains.items():
        g = np.array(g)
        groups = {"all": g, **{b: g[:, band == k] for k, b in enumerate(("low", "middle", "high"))}}
        out[name] = {b: dict(mean=float(x.mean()), sd=float(x.std()),
                             within_sd=float(np.sqrt(x.var(0, ddof=1).mean())))
                     for b, x in groups.items()}
    return dict(world=world, step=step_length, population=p,
                share=[float((band == k).mean()) for k in range(3)],
                share_seeking=float((best == SEEK).mean()),
                share_passive=float((best == PASSIVE).mean()), rules=out)


def encounter_mix(job):
    """Good and bad encounters of low-talent agents while seeking, under constant seeking and under
    a nine-step retreat (symmetric model, d = 2, careers of Table 8 or the fresh ones)."""
    p, fresh = job
    talent, traits = make_population((5000 if fresh else 100) + p, False)
    low = talent < BANDS[0]
    counts = {}
    for name, h in (("seek", 0), ("retreat 9", 9)):
        good = bad = seeking = 0
        for i in range(30):
            contacts = memory.record_contacts(np.random.default_rng([21 if fresh else 11, p, i]),
                                              step_length=2.0)
            step, agent, is_good, _, _ = contacts
            exposure = memory.play(contacts, talent, traits, True,
                                   timed_retreat(np.full(len(talent), SEEK), h))[1]
            met = low[agent] & (exposure[step, agent] == SEEK)
            good += int((met & is_good).sum())
            bad += int((met & ~is_good).sum())
            seeking += int((exposure[:, low] == SEEK).sum())
        counts[name] = dict(good=good, bad=bad, steps_seeking=seeking)
    return dict(population=p, fresh=fresh, mean_talent=float(talent[low].mean()),
                n_low=int(low.sum()), steps=int(low.sum()) * 30 * memory.N_STEPS, **counts)


def two_speeds(job):
    """Growth against response duration when good and bad events move at different speeds."""
    good, bad, n_steps, p, n_careers = job
    step_length = np.where(np.arange(500) < 250, good, bad)
    durations = scaling.duration_grid(n_steps)
    gain = scaling.career_set(p, step_length, durations, n_steps=n_steps, n_careers=n_careers,
                              worlds=("symmetric", "TvL"))
    return dict(good=good, bad=bad, n_steps=n_steps, population=p, durations=durations,
                gain={w: g.tolist() for w, g in gain.items()})


def fresh_durations(job):
    """Durations fixed beforehand, played in 80-step careers of populations never used before."""
    step_length, p, chosen = job
    symmetric = True
    talent, traits = make_population(5000 + p, False)
    best = memory.fixed_exposure_value(talent, traits, symmetric).argmax(0)
    seek = np.full(len(talent), SEEK)
    total = np.zeros(len(chosen) + 1)
    for i in range(30):
        contacts = memory.record_contacts(np.random.default_rng([21, p, i]),
                                          step_length=step_length)
        rules = [(best, 0)] + [(seek, h) for h in chosen]
        total += [memory.play(contacts, talent, traits, symmetric,
                              timed_retreat(level, h))[0].mean() / 30 for level, h in rules]
    return dict(step=step_length, population=p, durations=list(chosen),
                advantage=(total[1:] - total[0]).tolist())
