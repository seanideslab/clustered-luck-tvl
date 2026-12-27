"""Exact expectations behind Section 5: insight under changing odds, and average capital.

Both follow from the model definition and use no simulated outcome. A short simulation checks the
expected capital where sampling can still reach it.
"""
import numpy as np

from memory_theory import step_kernel
from model import RADII, RETRY_COST, SOFT_LOSS, WORLD_SIZE, make_population, simulate_career

N_STEPS = 80


def expected_growth(talent, traits, share_good, radius=1.0, n_events=2000):
    """Expected log2 gain of a TvL-W career at fixed exposure, recovery cost included."""
    _, insight, persistence, resilience = traits
    q = np.pi * radius ** 2 / WORLD_SIZE ** 2
    good, bad = share_good * n_events, (1 - share_good) * n_events
    gain = (1 - 0.3 * insight) * (talent + (1 - talent) * persistence * (talent + RETRY_COST))
    loss = (1 - insight) * (resilience * SOFT_LOSS - (1 - resilience))
    blocked = 1 - (1 - q * (1 - insight) * resilience) ** bad
    return q * (good * gain * (N_STEPS - (N_STEPS - 1) * blocked) + N_STEPS * bad * loss)


def insight_effect(share_good, talent, traits):
    """Regression slope of expected growth on insight, per standard deviation."""
    design = np.column_stack([np.ones(len(talent)), talent, *traits[1:]])
    growth = expected_growth(talent, traits, share_good)
    return np.linalg.lstsq(design, growth, rcond=None)[0][2] * traits[1].std()


def break_even(effect, low=0.6, high=0.95):
    """Share of good events at which a decreasing effect crosses zero."""
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if effect(middle) > 0 else (low, middle)
    return low


def log_mean_capital(talent, radius, step_length, n_steps=N_STEPS, n_pairs=250, dr=0.125,
                     r_max=70.0, relocated=False):
    """log2 of the expected capital ratio in the original model, and of its two factors.

    One event multiplies capital by a factor at each contact. The expected product over its walk
    follows from one matrix recursion on a radial grid. Events are independent, so the
    expectation of the career is the product over events.
    """
    q = np.pi * radius ** 2 / WORLD_SIZE ** 2
    if relocated:
        return n_pairs * n_steps * np.log2((1 + q * talent) * (1 - q / 2))
    kernel = step_kernel(step_length, dr, r_max).T
    edge = np.arange(len(kernel) + 1) * dr
    share = np.pi * np.diff(edge ** 2) / WORLD_SIZE ** 2
    inside = edge[1:] <= radius + 1e-9

    def per_event(factor):
        excess = np.zeros(len(kernel))            # expected product minus one, by start distance
        for _ in range(n_steps):
            excess = kernel @ np.where(inside, factor * (1 + excess) - 1, excess)
        return np.log2(1 + share @ excess)

    return n_pairs * (per_event(1 + talent) + per_event(0.5))


def sampled_mean_capital(talent, level, n_careers=400, n=1000):
    """Mean capital ratio in simulated careers at one fixed exposure, with its standard error."""
    exposure = np.full(n, level)
    means = [np.mean(2.0 ** simulate_career(np.full(n, talent), np.zeros((4, n)),
                                            np.random.default_rng([77, i]),
                                            lambda t, last_sign: exposure)[0])
             for i in range(n_careers)]
    return float(np.mean(means)), float(np.std(means, ddof=1) / n_careers ** 0.5)


def summary(_):
    """Numbers quoted in Section 5."""
    talent, traits = make_population(1, True, 400000)
    populations = [make_population(200 + p, True) for p in range(8)]
    shares = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
    return dict(
        break_even=break_even(lambda s: insight_effect(s, talent, traits)),
        break_even_populations=[break_even(lambda s: insight_effect(s, *q)) for q in populations],
        shares=shares,
        effect=[float(np.mean([insight_effect(s, *q) for q in populations])) for s in shares],
        log2_mean_capital={name: dict(
            moving=float(log_mean_capital(0.6, r, 2.0)),
            relocated=float(log_mean_capital(0.6, r, 2.0, relocated=True)))
            for name, r in zip(("avoid", "passive", "seek"), RADII)},
        log2_seek_half_spacing=float(log_mean_capital(0.6, RADII[2], 2.0, dr=0.0625)),
        sampled_mean_capital={name: sampled_mean_capital(0.6, level)
                              for level, name in enumerate(("avoid", "passive"))})
