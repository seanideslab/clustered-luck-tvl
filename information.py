"""What is each kind of knowledge worth when both sides may respond to outcomes?

Four agents share the same event paths. They differ in whether they know their own traits and in
whether they may answer a loss with a timed retreat.

                      constant exposure            timed retreat
  traits unknown      one exposure for everybody   one duration for everybody
  traits known        best exposure per agent      best base exposure and duration per agent

The timed rules are chosen on the 20 populations of the main comparison and played in 20 fresh
populations. A dynamic programme also finds the best exposure schedule for an agent who knows the
traits and may change exposure at every step but never sees an outcome.

Usage: python information.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import t as student

import memory
from extra import BANDS, timed_retreat
from model import AVOID, PASSIVE, RADII, SEEK, SOFT_LOSS, WORLDS, WORLD_SIZE, expected_drift, \
    make_population

DURATIONS = (0, 1, 2, 3, 5, 7, 9, 12, 15, 20, 27, 40, 80)
RULES = [(AVOID, 0)] + [(PASSIVE, h) for h in (0, 1, 3, 9, 27)] + [(SEEK, h) for h in DURATIONS]
N_CAREERS = 30


def play_rules(job):
    """Mean log2 gain of every agent under every rule (agents x rules)."""
    world, step_length, p, fresh = job
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population((5000 if fresh else 100) + p, with_traits)
    gain = np.zeros((len(talent), len(RULES)))
    for i in range(N_CAREERS):
        contacts = memory.record_contacts(np.random.default_rng([21 if fresh else 11, p, i]),
                                          step_length=step_length)
        for k, (level, h) in enumerate(RULES):
            rule = timed_retreat(np.full(len(talent), level), h)
            gain[:, k] += memory.play(contacts, talent, traits, symmetric, rule)[0] / N_CAREERS
    return gain


def features(talent, traits, with_traits):
    """Polynomial terms of what the agent knows: cubic in talent, or quadratic in four traits."""
    x = (talent - 0.6) / 0.1
    if not with_traits:
        return np.stack([x ** k for k in range(4)], 1)
    z = np.vstack([x, (traits[1:] - 0.5) / 0.15])
    pairs = [z[i] * z[j] for i in range(4) for j in range(i, 4)]
    return np.stack([np.ones_like(x), *z, *pairs], 1)


def best_schedule_value(talent, traits, symmetric, n_events=500):
    """Best expected log2 gain when exposure may change every step without seeing any outcome."""
    _, insight, _, resilience = traits
    bad_hit = (1 - insight) * ((1 - talent) if symmetric else 1.0)
    good = expected_drift(talent, np.vstack([traits[:3], resilience * 0]), symmetric) \
        + 0.5 * bad_hit
    bad = 0.5 * bad_hit * (resilience * SOFT_LOSS - (1 - resilience))
    q = np.pi * RADII[:, None] ** 2 / WORLD_SIZE ** 2
    lost = 1 - (1 - q * bad_hit * resilience) ** (n_events // 2)       # by the previous exposure
    value = n_events * q * (good + bad)                                # first step: nothing lost
    for _ in range(memory.N_STEPS - 1):
        step = n_events * q[None] * (good * (1 - lost[:, None]) + bad)  # previous x next x agent
        value = (value[:, None] + step).max(0)
    return value.max(0)


def interval(x):
    x = np.asarray(x)
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean()), float(half)]


def summarize(world, step_length, gains):
    """gains[fresh][p] is agents x rules. Rules are chosen on fresh = False only."""
    with_traits, symmetric = WORLDS[world]
    people = {f: [make_population((5000 if f else 100) + p, with_traits) for p in range(20)]
              for f in (False, True)}
    design = {f: [features(*a, with_traits) for a in people[f]] for f in people}
    train = np.vstack(gains[False])
    weights = np.linalg.lstsq(np.vstack(design[False]), train, rcond=None)[0]
    constant = [k for k, (_, h) in enumerate(RULES) if h == 0]
    blind_constant = constant[train.mean(0)[constant].argmax()]
    blind_timed = int(train.mean(0).argmax())
    duration = np.array([h for _, h in RULES])

    rows, chosen_all, talent_all = [], [], []
    for p in range(20):
        talent, traits = people[True][p]
        gain = gains[True][p]
        me = np.arange(len(talent))
        level = memory.fixed_exposure_value(talent, traits, symmetric).argmax(0)
        fixed = np.array([RULES.index((a, 0)) for a in level])
        chosen = (design[True][p] @ weights).argmax(1)
        agents = {"none": gain[:, blind_constant], "talent": gain[me, fixed],
                  "memory": gain[:, blind_timed], "both": gain[me, chosen]}
        band = np.digitize(talent, BANDS)
        groups = {"all": band >= 0, "low": band == 0, "middle": band == 1, "high": band == 2}
        rows.append({b: {a: float(v[g].mean()) for a, v in agents.items()}
                     for b, g in groups.items()})
        chosen_all.append(chosen)
        talent_all.append(talent)
    chosen, talent = np.concatenate(chosen_all), np.concatenate(talent_all)
    out = dict(world=world, step=step_length, blind_constant=RULES[blind_constant],
               blind_timed=RULES[blind_timed], bands={})
    for b in ("all", "low", "middle", "high"):
        v = {a: np.array([r[b][a] for r in rows]) for a in ("none", "talent", "memory", "both")}
        out["bands"][b] = {**{a: interval(x) for a, x in v.items()},
                           "talent without memory": interval(v["talent"] - v["none"]),
                           "memory without talent": interval(v["memory"] - v["none"]),
                           "memory minus talent": interval(v["memory"] - v["talent"]),
                           "talent added to memory": interval(v["both"] - v["memory"]),
                           "memory added to talent": interval(v["both"] - v["talent"])}
    out["choices"] = []
    for lo, hi in ((0, .4), (.4, .45), (.45, .5), (.5, .55), (.55, .6), (.6, .65), (.65, .7),
                   (.7, .75), (.75, .8), (.8, 1.01)):
        g = (talent >= lo) & (talent < hi)
        out["choices"].append(dict(talent=[lo, hi], n=int(g.sum()),
                                   median_duration=float(np.median(duration[chosen[g]])),
                                   levels=[float(np.mean([RULES[k][0] == a for k in chosen[g]]))
                                           for a in (AVOID, PASSIVE, SEEK)]))
    talent, traits = (np.concatenate([a[k] for a in people[True]], -1) for k in (0, 1))
    extra = best_schedule_value(talent, traits, symmetric) \
        - memory.fixed_exposure_value(talent, traits, symmetric).max(0)
    out["schedule_gain"] = dict(mean=float(extra.mean()), largest=float(extra.max()))
    out["populations"] = rows
    return out


def main():
    settings = [(w, d) for w in ("symmetric", "TvL-W") for d in (2.0, 0.5)]
    jobs = [(w, d, p, f) for w, d in settings for f in (False, True) for p in range(20)]
    with Pool() as pool:
        done = dict(zip(jobs, pool.map(play_rules, jobs, chunksize=1)))
    np.savez_compressed("/tmp/information_gains.npz",
                        **{"_".join(map(str, j)): g.astype("f4") for j, g in done.items()})
    out = [summarize(w, d, {f: [done[w, d, p, f] for p in range(20)] for f in (False, True)})
           for w, d in settings]
    Path("results/information.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
