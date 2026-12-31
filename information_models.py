"""Does the value of talent in information.py depend on the candidate rules or on the regression?

The study of information.py lets an informed agent pick among 19 rules with a low-order polynomial.
Here the menu grows to 53 rules (21 durations, two base exposures, two depths of retreat) and the
regression is replaced by richer forms. In TvL-W a third menu adds 20 rules that ignore losses of at
most 0.2 doublings, since retry fees are false alarms there. Choices are learned in the 20 original populations and
scored in the 20 fresh ones, which can only understate the best attainable value. Learning and
scoring in the same fresh populations overstates it. The two numbers bracket the value of talent
within the menu.

Usage: python information_models.py
"""
import json
import os
import sys
from itertools import combinations_with_replacement
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import information as base
import memory
from model import AVOID, LOSS, PASSIVE, SEEK, WORLDS, make_population

DURATIONS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, 20, 23, 27, 32, 40, 50, 80)
# (base exposure, exposure during retreat, duration)
RULES = [(AVOID, AVOID, 0)] + [(b, AVOID, h) for b in (PASSIVE, SEEK) for h in DURATIONS] \
    + [(SEEK, PASSIVE, h) for h in (1, 2, 3, 5, 7, 9, 15, 27, 40, 80)]
PAPER = [RULES.index((a, AVOID, h)) for a, h in base.RULES]
FILTERED = [(SEEK, AVOID, h) for h in DURATIONS[1:]]       # answer only losses above 0.2 doublings
NEIGHBOURS = 400


def retreat(level, low, h, n):
    until = np.zeros(n, int)

    def choose(t, last_sign):
        if t:
            until[last_sign == LOSS] = t + h
        return np.where(until > t, low, level)

    return choose


def play_rules(job):
    """Mean log2 gain of every agent under every rule (agents x rules), as in information.py."""
    world, step_length, p, fresh, careers, filtered = job
    rules, min_loss = (FILTERED, 0.2) if filtered else (RULES, 1e-9)
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population((5000 if fresh else 100) + p, with_traits)
    gain = np.zeros((len(talent), len(rules)))
    for i in range(careers):
        contacts = memory.record_contacts(np.random.default_rng([21 if fresh else 11, p, i]),
                                          step_length=step_length)
        for k, (level, low, h) in enumerate(rules):
            gain[:, k] += memory.play(contacts, talent, traits, symmetric,
                                      retreat(level, low, h, len(talent)), min_loss)[0] / careers
    return gain.astype("f4")


def scaled(talent, traits, with_traits):
    x = (talent - 0.6) / 0.1
    return np.vstack([x, (traits[1:] - 0.5) / 0.15]).T if with_traits else x[:, None]


def polynomial(degree):
    def fit_predict(z, y, new):
        def terms(a):
            a = a / 2
            return np.stack([np.prod(a[:, list(c)], 1) for k in range(degree + 1)
                             for c in combinations_with_replacement(range(a.shape[1]), k)], 1)
        return terms(new) @ np.linalg.lstsq(terms(z), y, rcond=None)[0]
    return fit_predict


def neighbours(z, y, new):
    """Local mean over the most similar agents. It assumes no functional form."""
    index = cKDTree(z).query(new, NEIGHBOURS)[1]
    return np.stack([y[:, k][index].mean(1) for k in range(y.shape[1])], 1)


def summarize(world, step_length, gains):
    with_traits, symmetric = WORLDS[world]
    people = {f: [make_population((5000 if f else 100) + p, with_traits) for p in range(20)]
              for f in (False, True)}
    z = {f: np.vstack([scaled(*a, with_traits) for a in people[f]]) for f in people}
    y = {f: np.vstack(gains[f]).astype(float) for f in people}
    x = {f: np.vstack([base.features(*a, with_traits) for a in people[f]]) for f in people}
    n = len(people[True][0][0])
    me = np.arange(len(y[True]))

    def per_population(v):
        return v.reshape(20, n).mean(1)

    forms = {"paper": None, "polynomial 5": polynomial(5), "neighbours": neighbours}
    out = dict(world=world, step=step_length, neighbours=NEIGHBOURS, rows=[])
    for menu, columns in (("19 rules", PAPER), ("53 rules", list(range(len(RULES)))),
                          ("73 rules", list(range(len(RULES) + len(FILTERED))))):
        if menu == "73 rules" and world != "TvL-W":
            continue
        common = columns[int(y[False][:, columns].mean(0).argmax())]
        blind = per_population(y[True][:, common])
        for form, model in forms.items():
            row = dict(menu=menu, form=form, common=(RULES + FILTERED)[common], common_filtered=common >= len(RULES))
            for name, source in (("fresh", False), ("same", True)):
                target = y[source][:, columns]
                if model is None:
                    w = np.linalg.lstsq(x[source], target, rcond=None)[0]
                    guess = x[True] @ w
                else:
                    guess = model(z[source], target, z[True])
                chosen = np.array(columns)[guess.argmax(1)]
                top = blind if name == "fresh" else \
                    per_population(y[True][:, columns[int(y[True][:, columns].mean(0).argmax())]])
                both = per_population(y[True][me, chosen])
                row[name] = dict(both=base.interval(both), added=base.interval(both - top))
                if name == "fresh":
                    row["share_partial"] = float(np.mean([(RULES + FILTERED)[k][1] == PASSIVE
                                                            for k in chosen]))
                    row["share_filtered"] = float(np.mean(chosen >= len(RULES)))
            out["rows"].append(row)
    return out


def main():
    settings = [(w, d) for w in ("symmetric", "TvL-W") for d in (2.0, 0.5)]
    store = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/information_models")
    store.mkdir(exist_ok=True)
    jobs = [(w, d, p, f, base.N_CAREERS, more) for w, d in settings for f in (False, True)
            for p in range(20) for more in (False, True) if w == "TvL-W" or not more]
    todo = [j for j in jobs if not (store / f"{'_'.join(map(str, j))}.npy").exists()]
    with Pool() as pool:
        for job, g in pool.imap_unordered(run, todo):
            part = store / "part.npy"
            np.save(part, g)
            os.replace(part, store / f"{'_'.join(map(str, job))}.npy")
    load = {j: np.load(store / f"{'_'.join(map(str, j))}.npy") for j in jobs}

    def gains(w, d, p, f):
        parts = [load[w, d, p, f, base.N_CAREERS, more] for more in (False, True)
                 if w == "TvL-W" or not more]
        return np.hstack(parts)

    out = [summarize(w, d, {f: [gains(w, d, p, f) for p in range(20)] for f in (False, True)})
           for w, d in settings]
    Path("results/information_models.json").write_text(json.dumps(out, indent=1) + "\n")


def run(job):
    return job, play_rules(job)


if __name__ == "__main__":
    main()
