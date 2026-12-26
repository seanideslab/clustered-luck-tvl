"""Run the simulations behind the paper and write results/*.json.

Usage: python experiments.py [variance_law lifetimes spectral streaks exposure memory insight champion]
With no names, every experiment runs. Seeds are fixed, so the output is reproducible.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import memory
from model import AVOID, PASSIVE, SEEK, WORLDS, make_population, simulate_career

RESULTS = Path(__file__).resolve().parent / "results"


def fixed(level, n=1000):
    exposure = np.full(n, level)
    return lambda t, last_sign: exposure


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


def spectral(step):
    """Figure 2 and Table 1: Fano factor and lifetimes from return probabilities, no simulation.

    k_population uses the talent distribution itself, k_sampled the four populations of
    `lifetimes`. Step 0 stands for scattered events.
    """
    from tvl_spectral_check import Q, fano, predict  # needs SciPy
    f = fano(step, 5000) if step else 1 - Q
    return dict(step=step, fano=float(f), k_population=float(predict(f, 500)[1]),
                k_sampled=float(np.mean([predict(f, 500, 300 + p)[1] for p in range(4)])))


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
    "spectral": (spectral, [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0]),
    "streaks": (streaks, [False, True]),
    "exposure": (exposure, list(range(10))),
    "memory": (memory.compare, [(w, s, p, 30) for w in WORLDS
                                for s in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0) for p in range(20)]),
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
