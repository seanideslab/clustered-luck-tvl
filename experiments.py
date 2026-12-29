"""Run the simulations behind the paper and write results/*.json.

Usage: python experiments.py [variance_law lifetimes spectral streaks exposure memory insight
                              scaling scaling_summary scaling_theory no_returns
                              talent_bands encounter_mix two_speeds fresh_durations reversals
                              champion]
With no names, every experiment runs. Seeds are fixed, so the output is reproducible.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import extra
import memory
import memory_theory
import reversals
import scaling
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

    k_population uses the talent distribution itself, k_sampled the 20 populations of
    `lifetimes`. Step 0 stands for scattered events.
    """
    from tvl_spectral_check import Q, fano, predict  # needs SciPy
    f = fano(step, 5000) if step else 1 - Q
    return dict(step=step, fano=float(f), k_population=float(predict(f, 500)[1]),
                k_sampled=float(np.mean([predict(f, 500, 300 + p)[1] for p in range(20)])))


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
    design = np.column_stack([np.ones(len(talent)), talent, *traits[1:]])
    slope = np.linalg.lstsq(design, gains, rcond=None)[0][2]
    return dict(share_good=share_good, population=p, effect_per_sd=float(slope * traits[1].std()))


def champion(i):
    """Section 2, Validation: talent of the most successful agent in one run."""
    talent, traits = make_population(10000 + i, False)
    rng = np.random.default_rng(50000 + i)
    gains = simulate_career(talent, traits, rng, fixed(PASSIVE))[0]
    return float(talent[rng.choice(np.flatnonzero(gains == gains.max()))])


def scaling_curves(args):
    """Mean gain against response duration. settings: a key of SCALING_SETTINGS."""
    settings, step_length, p = args
    n_events, n_steps, n_careers, worlds, min_loss = SCALING_SETTINGS[settings]
    durations = scaling.duration_grid(n_steps)
    gain = scaling.career_set(p, step_length, durations, n_steps=n_steps, n_events=n_events,
                              n_careers=n_careers, worlds=worlds, min_loss=min_loss)
    return dict(settings=settings, step=step_length, population=p, n_events=n_events,
                n_steps=n_steps, durations=durations, gain={w: g.tolist() for w, g in gain.items()})


# events, steps per career, careers per population, worlds, smallest loss that triggers a retreat
SCALING_SETTINGS = {
    "125": (125, 640, 30, ("symmetric",), 1e-9),
    "250": (250, 640, 20, ("symmetric",), 1e-9),
    "500": (500, 640, 15, tuple(WORLDS), 1e-9),
    "1000": (1000, 640, 8, ("symmetric",), 1e-9),
    "clean": (500, 640, 15, ("TvL-W",), 0.2),       # retry fees no longer count as losses
    "short": (500, 80, 30, tuple(WORLDS), 1e-9),   # careers of the main model
}
SCALING_STEPS = (0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6)


def scaling_summary(_):
    """Collapse and exponents from scaling.json, with bootstrap intervals over populations."""
    rows = json.loads((RESULTS / "scaling.json").read_text())
    cells = {}
    for r in rows:
        if r["settings"] in ("125", "250", "500", "1000") and r["step"] <= 4:
            cells.setdefault((r["n_events"], r["step"]), []).append(
                (r["durations"], r["gain"]["symmetric"]))
    keys = sorted(cells)
    n_events, step = np.array(keys).T
    payback = scaling.payback_time(0.6, n_events=n_events)

    def best(chosen):
        return np.array([scaling.best_duration(
            cells[k][0][0], np.mean([cells[k][p][1] for p in chosen], axis=0)) for k in keys])

    rng = np.random.default_rng(5)
    observed = best(range(20))
    fit = scaling.scaling_fit(step, observed, payback)
    draws = [scaling.scaling_fit(step, best(rng.integers(0, 20, 20)), payback)
             for _ in range(1000)]
    interval = {k: np.percentile([d[k] for d in draws], [2.5, 97.5]).tolist() for k in fit}
    # Predict the sparsest setting from the other three.
    known = n_events > 125
    offset = scaling.scaling_fit(step[known], observed[known], payback[known])["offset"]
    curve, _ = scaling.collapse(step[known], observed[known], payback[known], offset)
    size = step ** 2 / 4
    predicted = np.exp(np.polyval(curve, np.log(payback * size))) / size - offset
    measure = {str(o): scaling.collapse_measure(step, observed, payback, o, n_events)
               for o in (0.0, fit["offset"])}
    return dict(fit=fit, interval=interval, interpolation_measure=measure, prediction=[
        dict(n_events=int(n), step=float(s), best=float(o), predicted=float(q))
        for n, s, o, q in zip(n_events[~known], step[~known], observed[~known], predicted[~known])])


def scaling_theory(job):
    """Renewal theory of the same curves, for the first four populations pooled."""
    step_length, closure = job
    durations = [0] + sorted({int(round(h)) for h in np.geomspace(1, 640, 50)})
    memory_of_events = memory_theory.EventMemory(
        step_length, durations, dr=0.1, r_max=min(120, 20 + 40 * step_length), closure=closure)
    curves = []
    for world, clean in (("symmetric", False), ("TvL-W", False), ("TvL-W", True)):
        with_traits, symmetric = WORLDS[world]
        pools = [make_population(100 + p, with_traits) for p in range(4)]
        talent = np.concatenate([t for t, _ in pools])
        traits = np.concatenate([x for _, x in pools], axis=1)
        for n_events in (125, 250, 500, 1000):
            gain = memory_theory.growth_curve(memory_of_events, talent, traits, symmetric,
                                              n_events, false_alarms=not clean)
            curves.append(dict(world=world, clean=clean, n_events=n_events, gain=gain.tolist(),
                               best=scaling.best_duration(durations, gain, 3)))
    return dict(step=step_length, closure=closure, durations=durations, curves=curves)


def no_returns(job):
    """The renewal theory of the symmetric model without late returns, on the same four populations."""
    step_length, closure = job
    durations = [0] + sorted({int(round(h)) for h in np.geomspace(1, 640, 50)})
    memory_of_events = memory_theory.EventMemory(step_length, durations, dr=0.1,
                                                 r_max=2 * step_length + 5, closure=closure,
                                                 returns=False)
    talent = np.concatenate([make_population(100 + p, False)[0] for p in range(4)])
    traits = np.concatenate([make_population(100 + p, False)[1] for p in range(4)], axis=1)
    best = {}
    for n_events in (125, 250, 500, 1000):
        gain = memory_theory.growth_curve(memory_of_events, talent, traits, True, n_events)
        best[n_events] = scaling.best_duration(durations, gain, 3)
    return dict(step=step_length, closure=closure, best=best)


EXPERIMENTS = {
    "variance_law": (variance_law,
                     [(n, s, False) for n in (125, 500, 2000, 8000) for s in (0.5, 2.0, 8.0)]
                     + [(n, 2.0, True) for n in (125, 500, 2000, 8000)]),
    "lifetimes": (lifetimes,
                  [(s, False, p) for s in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0) for p in range(20)]
                  + [(2.0, True, p) for p in range(20)]),
    "spectral": (spectral, [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0]),
    "streaks": (streaks, [False, True]),
    "exposure": (exposure, list(range(10))),
    "memory": (memory.compare, [(w, s, p, 30) for w in WORLDS
                                for s in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0) for p in range(20)]),
    "insight": (insight, [(q, p) for q in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
                          for p in range(8)]),
    "scaling": (scaling_curves, [(k, s, p) for k in SCALING_SETTINGS for s in SCALING_STEPS
                                 for p in range(20)]),
    "scaling_summary": (scaling_summary, [None]),
    "scaling_theory": (scaling_theory, [(s, c) for s in SCALING_STEPS[:-1]
                                        for c in ("product", "sum", "floor")]),
    "no_returns": (no_returns, [(s, c) for s in SCALING_STEPS[:-1] for c in ("product", "sum", "floor")]),
    "talent_bands": (extra.talent_bands, [(w, s, p, 30) for w in ("symmetric", "TvL-W")
                                          for s in (0.5, 2.0) for p in range(20)]),
    "encounter_mix": (extra.encounter_mix, [(p, f) for f in (False, True) for p in range(20)]),
    "two_speeds": (extra.two_speeds, [(g, b, n, p, c) for g, b in
                                      ((0.5, 0.5), (0.5, 4.0), (4.0, 0.5), (4.0, 4.0))
                                      for n, c in ((80, 30), (640, 15)) for p in range(20)]),
    # Best durations of the short careers, then those of the 640-step careers.
    "fresh_durations": (extra.fresh_durations, [(s, p, h) for s, h in
                                                ((0.5, (27, 28)), (1.0, (17, 16)), (2.0, (9,)))
                                                for p in range(20)]),
    "reversals": (reversals.summary, [None]),
    "champion": (champion, list(range(2000))),
}


def main(names):
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        sys.exit(f"Unknown experiment: {', '.join(sorted(unknown))}")
    RESULTS.mkdir(exist_ok=True)
    with Pool() as pool:
        for name in names or EXPERIMENTS:
            function, jobs = EXPERIMENTS[name]
            start = time.time()
            rows = pool.map(function, jobs, chunksize=max(1, len(jobs) // 200))
            (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1) + "\n")
            print(f"{name}: {len(rows)} rows, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
