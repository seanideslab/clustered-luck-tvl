"""Talent versus Luck (TvL) model with wandering or scattered events, plus the TvL-W traits.

One career is 80 steps. Success is measured in doublings: log2(final capital / initial capital).
"""
import numpy as np

WORLD_SIZE = 201                      # periodic square, in patches
RADII = np.array([0.5, 1.0, 2.0])     # encounter radius when avoiding, passive, seeking
AVOID, PASSIVE, SEEK = 0, 1, 2
LOSS, NEUTRAL, GAIN = 0, 1, 2         # sign of an agent's last step

RETRY_COST = np.log2(0.95)            # persistence: a retry costs 5% of capital
SOFT_LOSS = np.log2(0.75)             # resilience: a loss of 25% instead of 50%
FALSE_ALARM = 0.3                     # insight skips a good event with probability 0.3 * I

# name: (agents have traits, talent also protects against bad events)
WORLDS = {"TvL": (False, False), "symmetric": (False, True), "TvL-W": (True, False)}

_OFFSETS = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)])


def make_population(seed, with_traits, n=1000):
    """Talent, and a 4 x n array of traits: exploration, insight, persistence, resilience.

    Exploration is drawn to keep the full trait set, but the experiments here set the
    encounter radius through the exposure rule, so it has no effect on them.
    """
    rng = np.random.default_rng(seed)
    talent = np.clip(rng.normal(0.6, 0.1, n), 0, 1)
    if with_traits:
        traits = np.clip(rng.normal(0.5, 0.15, (4, n)), 0, 1)
    else:
        traits = np.zeros((4, n))
    return talent, traits


def expected_drift(talent, traits, symmetric):
    """Expected log2 change per event for each agent, with good and bad events equally likely."""
    _, insight, persistence, resilience = traits
    good = (1 - FALSE_ALARM * insight) * (
        talent + (1 - talent) * persistence * (RETRY_COST + talent))
    bad = (1 - insight) * (resilience * SOFT_LOSS - (1 - resilience))
    if symmetric:
        bad = bad * (1 - talent)
    return 0.5 * good + 0.5 * bad


def simulate_career(talent, traits, rng, choose, observe=None, symmetric=False, n_events=500,
                    step_length=2.0, scattered=False, n_steps=80, share_good=0.5):
    """Simulate one career for every agent.

    choose(t, last_sign) returns each agent's exposure (AVOID, PASSIVE or SEEK).
    observe(change), if given, receives the log2 change of every agent at each step.
    scattered=True redraws every event position at each step, which removes clustering.

    Returns (log2 capital gain, encounters as a 2 x n array of good and bad counts).
    """
    n = len(talent)
    _, insight, persistence, resilience = traits
    agent_at = -np.ones(WORLD_SIZE ** 2, int)
    agent_at[rng.choice(WORLD_SIZE ** 2, n, replace=False)] = np.arange(n)
    x, y = rng.uniform(0, WORLD_SIZE, (2, n_events))
    is_good = np.arange(n_events) < round(share_good * n_events)

    total = np.zeros(n)
    encounters = np.zeros((2, n))
    recovering = np.zeros(n, bool)
    last_sign = np.full(n, NEUTRAL)

    for t in range(n_steps):
        exposure = choose(t, last_sign)

        # Move the events.
        if scattered:
            x, y = rng.uniform(0, WORLD_SIZE, (2, n_events))
        else:
            angle = rng.uniform(0, 2 * np.pi, n_events)
            x = (x + step_length * np.cos(angle)) % WORLD_SIZE
            y = (y + step_length * np.sin(angle)) % WORLD_SIZE

        # Find encounters among the 25 patches around each event.
        px = np.floor(x)[:, None] + _OFFSETS[:, 0]
        py = np.floor(y)[:, None] + _OFFSETS[:, 1]
        agent = agent_at[((px % WORLD_SIZE) * WORLD_SIZE + py % WORLD_SIZE).astype(int)]
        dist2 = (x[:, None] - px - 0.5) ** 2 + (y[:, None] - py - 0.5) ** 2
        event, patch = np.nonzero((agent >= 0) & (dist2 <= RADII[exposure][agent] ** 2))
        met = agent[event, patch]
        good, bad = met[is_good[event]], met[~is_good[event]]
        encounters[0] += np.bincount(good, minlength=n)
        encounters[1] += np.bincount(bad, minlength=n)

        change = np.zeros(n)

        # Good events: insight may skip them, recovering agents cannot use them.
        good = good[(rng.random(len(good)) >= FALSE_ALARM * insight[good]) & ~recovering[good]]
        success = rng.random(len(good)) < talent[good]
        retry = ~success & (rng.random(len(good)) < persistence[good])
        second = retry & (rng.random(len(good)) < talent[good])
        np.add.at(change, good, (success | second) * 1.0 + retry * RETRY_COST)

        # Bad events: insight (and talent, under symmetric luck) may avoid them.
        bad = bad[rng.random(len(bad)) >= insight[bad]]
        if symmetric:
            bad = bad[rng.random(len(bad)) >= talent[bad]]
        softened = rng.random(len(bad)) < resilience[bad]
        np.add.at(change, bad, np.where(softened, SOFT_LOSS, -1.0))
        recovering = np.zeros(n, bool)
        recovering[bad[softened]] = True

        total += change
        last_sign = np.where(change > 1e-9, GAIN, np.where(change < -1e-9, LOSS, NEUTRAL))
        if observe is not None:
            observe(change)

    return total, encounters
