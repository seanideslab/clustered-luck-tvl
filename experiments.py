"""Run the simulations behind the paper and write results/*.json.

Usage: python experiments.py [variance_law lifetimes streaks exposure rules advantage insight champion]
With no names, every experiment runs. Seeds are fixed, so the output is reproducible.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from model import (AVOID, GAIN, LOSS, PASSIVE, SEEK, WORLDS, expected_drift, make_population,
                   simulate_career)

RESULTS = Path(__file__).resolve().parent / "results"


def fixed(level, n=1000):
    exposure = np.full(n, level)
    return lambda t, last_sign: exposure


def talent_rule(talent, traits, symmetric):
    """Seek if the agent's own expected drift is positive, otherwise avoid."""
    exposure = np.where(expected_drift(talent, traits, symmetric) > 0, SEEK, AVOID)
    return lambda t, last_sign: exposure


def luck_rule(t, last_sign):
    """Avoid for one step after a loss, otherwise seek. Uses no knowledge of talent."""
    return np.where(last_sign == LOSS, AVOID, SEEK)


def combined_rule(talent, traits, symmetric):
    """Follow the last gain or loss; after a neutral step, follow the talent rule."""
    default = talent_rule(talent, traits, symmetric)(0, None)
    return lambda t, last_sign: np.where(
        last_sign == LOSS, AVOID, np.where(last_sign == GAIN, SEEK, default))


def law_within(talent, fano, mean_good, mean_bad):
    """The variance law, averaged over the population."""
    return float(np.mean(mean_good * talent * (1 - talent)
                         + fano * (mean_good * talent ** 2 + mean_bad)))


def passive_careers(talent, traits, seeds, **options):
    runs = [simulate_career(talent, traits, np.random.default_rng(s), fixed(PASSIVE), **options)
            for s in seeds]
    gains = np.array([r[0] for r in runs])
    counts = np.array([r[1] for r in runs])
    means = counts.mean((0, 2))
    fano = counts.var(0, ddof=1).mean(1) / means
    return gains, means, float(fano.mean())


def variance_law(job):
    """Table 1: Fano factor, and simulated against predicted variance."""
    n_events, step, scattered = job
    talent, traits = make_population(0, False)
    gains, means, fano = passive_careers(
        talent, traits, range(400 if n_events < 1000 else 150),
        n_events=n_events, step_length=step, scattered=scattered)
    return dict(n_events=n_events, step=step, scattered=scattered, encounters=float(means.sum()),
                fano=fano, variance_law=law_within(talent, fano, *means),
                variance_simulated=float(gains.var(0, ddof=1).mean()))


def lifetimes(job):
    """Figure 2: careers to average before talent explains half of success."""
    step, scattered, p = job
    talent, traits = make_population(300 + p, False)
    gains, means, fano = passive_careers(talent, traits, [[3, p, i] for i in range(100)],
                                         step_length=step, scattered=scattered)
    between = means[0] ** 2 * talent.var()
    return dict(step=step, scattered=scattered, population=p, fano=fano,
                k_simulated=float(gains.var(0, ddof=1).mean() / between),
                k_law=law_within(talent, fano, *means) / float(between))


def streaks(scattered):
    """Figure 1: sign of each step for 40 agents with talent 1."""
    _, traits = make_population(0, False)
    signs = []
    simulate_career(np.ones(1000), traits, np.random.default_rng(5), fixed(PASSIVE),
                    observe=lambda change: signs.append(np.sign(change)), scattered=scattered)
    return dict(scattered=scattered, signs=np.array(signs, int).T[:40].tolist())


def exposure(p):
    """Figure 4a: typical and average capital under three exposure levels, original model."""
    talent, traits = make_population(400 + p, False)
    out = dict(population=p)
    for name, level in (("avoid", AVOID), ("passive", PASSIVE), ("seek", SEEK)):
        gains = np.array([simulate_career(talent, traits, np.random.default_rng([4, p, i]),
                                          fixed(level))[0] for i in range(40)])
        out[name] = dict(mean_log2=float(gains.mean()), mean_capital=float((2.0 ** gains).mean()))
    return out


def compare_rules(world, population_seed, seeds, names, **options):
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population(population_seed, with_traits)
    rules = {"avoid": fixed(AVOID), "seek": fixed(SEEK), "luck": luck_rule,
             "talent": talent_rule(talent, traits, symmetric),
             "combined": combined_rule(talent, traits, symmetric)}
    return {name: float(np.mean([
        simulate_career(talent, traits, np.random.default_rng(s), rules[name],
                        symmetric=symmetric, **options)[0].mean() for s in seeds]))
        for name in names}


def rules(job):
    """Section 4 and Limitations: all rules, wandering against scattered events."""
    world, scattered, p = job
    return dict(world=world, scattered=scattered, population=p, **compare_rules(
        world, p, [1000 * p + i for i in range(60)],
        ("avoid", "seek", "talent", "luck", "combined"), scattered=scattered))


def advantage(job):
    """Figure 3: luck rule against talent rule as events speed up."""
    world, step, p = job
    return dict(world=world, step=step, population=p, **compare_rules(
        world, 100 + p, [[7, p, i] for i in range(30)], ("talent", "luck", "combined"),
        step_length=step))


def insight(job):
    """Figure 4b: effect of one standard deviation of insight against the share of good events."""
    share_good, p = job
    talent, traits = make_population(200 + p, True)
    gains = np.mean([simulate_career(talent, traits, np.random.default_rng([9, p, i]),
                                     fixed(PASSIVE), share_good=share_good, n_events=2000)[0]
                     for i in range(40)], axis=0)
    design = np.column_stack([np.ones(len(talent)), talent, *traits])
    slope = np.linalg.lstsq(design, gains, rcond=None)[0][3]
    return dict(share_good=share_good, population=p, effect_per_sd=float(slope * traits[1].std()))


def champion(i):
    """Section 2, Validation: talent of the most successful agent in one run."""
    talent, traits = make_population(10000 + i, False)
    rng = np.random.default_rng(50000 + i)
    gains = simulate_career(talent, traits, rng, fixed(PASSIVE))[0]
    return float(talent[rng.choice(np.flatnonzero(gains == gains.max()))])


EXPERIMENTS = {
    "variance_law": (variance_law,
                     [(n, s, False) for n in (125, 500, 2000, 8000) for s in (0.5, 2.0, 8.0)]
                     + [(n, 2.0, True) for n in (125, 500, 2000, 8000)]),
    "lifetimes": (lifetimes,
                  [(s, False, p) for s in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0) for p in range(4)]
                  + [(2.0, True, p) for p in range(4)]),
    "streaks": (streaks, [False, True]),
    "exposure": (exposure, list(range(10))),
    "rules": (rules, [(w, sc, p) for w in WORLDS for sc in (False, True) for p in range(4)]),
    "advantage": (advantage, [(w, s, p) for w in ("symmetric", "TvL-W")
                              for s in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0) for p in range(10)]),
    "insight": (insight, [(q, p) for q in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
                          for p in range(8)]),
    "champion": (champion, list(range(2000))),
}


def main(names):
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        sys.exit(f"Unknown experiment: {', '.join(sorted(unknown))}")
    RESULTS.mkdir(exist_ok=True)
    with Pool(os.cpu_count()) as pool:
        for name in names or EXPERIMENTS:
            function, jobs = EXPERIMENTS[name]
            start = time.time()
            rows = pool.map(function, jobs, chunksize=max(1, len(jobs) // 200))
            (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1) + "\n")
            print(f"{name}: {len(rows)} rows, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
