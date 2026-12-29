"""Compare exposure rules on the same event paths, in true and in shuffled time order.

Events move independently of the agents' choices, so one set of paths serves every rule. The
contacts of each career are recorded once at the largest radius, with the radius at which each
one happens and with its own random draws. A rule then only decides which contacts count.

Shuffling permutes the 80 steps of every agent separately. Each agent keeps the same contacts, at
the same radii, grouped in the same steps and with the same draws. Only their order changes.
"""
import numpy as np

from model import (AVOID, FALSE_ALARM, GAIN, LOSS, NEUTRAL, PASSIVE, RADII, RETRY_COST, SEEK,
                   SOFT_LOSS, WORLD_SIZE, WORLDS, expected_drift, make_population, _OFFSETS)

N_STEPS = 80
N_DRAWS = 5     # insight, first try, retry, second try or talent protection, resilience

# Exposure after a loss, a neutral step and a gain (indexed by LOSS, NEUTRAL, GAIN).
MEMORY_RULES = {
    "retreat": (AVOID, SEEK, SEEK),          # retreat after a loss, otherwise seek
    "advance": (AVOID, AVOID, SEEK),         # seek only after a gain, otherwise avoid
    "advance_passive": (PASSIVE, PASSIVE, SEEK),  # seek only after a gain, otherwise passive
    "graded": (AVOID, PASSIVE, SEEK),        # one level for each outcome
}


def record_contacts(rng, n=1000, n_events=500, step_length=2.0):
    """All contacts of one career within the largest radius.

    Returns step, agent, is_good, level (smallest exposure at which the contact happens), draws.
    """
    agent_at = -np.ones(WORLD_SIZE ** 2, int)
    agent_at[rng.choice(WORLD_SIZE ** 2, n, replace=False)] = np.arange(n)
    x, y = rng.uniform(0, WORLD_SIZE, (2, n_events))
    steps, agents, goods, levels = [], [], [], []
    for t in range(N_STEPS):
        angle = rng.uniform(0, 2 * np.pi, n_events)
        x = (x + step_length * np.cos(angle)) % WORLD_SIZE
        y = (y + step_length * np.sin(angle)) % WORLD_SIZE
        px = np.floor(x)[:, None] + _OFFSETS[:, 0]
        py = np.floor(y)[:, None] + _OFFSETS[:, 1]
        agent = agent_at[((px % WORLD_SIZE) * WORLD_SIZE + py % WORLD_SIZE).astype(int)]
        dist = np.hypot(x[:, None] - px - 0.5, y[:, None] - py - 0.5)
        event, patch = np.nonzero((agent >= 0) & (dist <= RADII[SEEK]))
        steps.append(np.full(len(event), t))
        agents.append(agent[event, patch])
        goods.append(event < n_events // 2)
        levels.append(np.searchsorted(RADII, dist[event, patch]))
    step = np.concatenate(steps)
    return (step, np.concatenate(agents), np.concatenate(goods), np.concatenate(levels),
            rng.random((N_DRAWS, len(step))))


def shuffle_steps(step, agent, rng, n=1000):
    """Give every agent its own random order of the 80 steps."""
    order = rng.permuted(np.tile(np.arange(N_STEPS), (n, 1)), axis=1)
    return order[agent, step]


def play(contacts, talent, traits, symmetric, choose, min_loss=1e-9):
    """Total log2 gain per agent, and the exposure chosen at each step (steps x agents).

    A step counts as a loss only if capital falls by more than min_loss doublings.
    """
    step, agent, is_good, level, draws = contacts
    n = len(talent)
    _, insight, persistence, resilience = traits
    by_step = np.argsort(step, kind="stable")
    bounds = np.searchsorted(step[by_step], np.arange(N_STEPS + 1))

    # What each contact would bring if it counts and the agent is not recovering.
    u, a = draws, agent
    success = u[1] < talent[a]
    retry = ~success & (u[2] < persistence[a])
    good_value = (success | (retry & (u[3] < talent[a]))) * 1.0 + retry * RETRY_COST
    good_value *= u[0] >= FALSE_ALARM * insight[a]
    dodged = u[0] < insight[a]
    if symmetric:
        dodged = dodged | (u[3] < talent[a])
    soft = u[4] < resilience[a]
    bad_value = np.where(dodged, 0.0, np.where(soft, SOFT_LOSS, -1.0))
    costs_next_step = ~is_good & ~dodged & soft

    total, last_sign = np.zeros(n), np.full(n, NEUTRAL)
    recovering = np.zeros(n, bool)
    chosen = np.empty((N_STEPS, n), int)
    for t in range(N_STEPS):
        chosen[t] = exposure = choose(t, last_sign)
        c = by_step[bounds[t]:bounds[t + 1]]
        c = c[level[c] <= exposure[agent[c]]]
        value = np.where(is_good[c], good_value[c] * ~recovering[agent[c]], bad_value[c])
        change = np.bincount(agent[c], value, minlength=n)
        recovering = np.zeros(n, bool)
        recovering[agent[c[costs_next_step[c]]]] = True
        total += change
        last_sign = np.where(change > 1e-9, GAIN, np.where(change < -min_loss, LOSS, NEUTRAL))
    return total, chosen


def fixed_exposure_value(talent, traits, symmetric, n_events=500):
    """Expected log2 gain of a career at each fixed exposure, recovery cost included (3 x n).

    A softened loss wastes the good contacts of the next step. Good and bad events move
    independently, so the share of good contacts lost is the chance that at least one bad event
    caused a softened loss in the step before.
    """
    _, insight, _, resilience = traits
    drift_good = expected_drift(talent, np.vstack([traits[:3], resilience * 0]), symmetric)
    bad_hit = (1 - insight) * ((1 - talent) if symmetric else 1.0)
    good = drift_good + 0.5 * bad_hit        # remove the unsoftened bad half
    bad = 0.5 * bad_hit * (resilience * SOFT_LOSS - (1 - resilience))
    values = []
    for radius in RADII:
        q = np.pi * radius ** 2 / WORLD_SIZE ** 2
        lost = 1 - (1 - q * bad_hit * resilience) ** (n_events // 2)
        lost = lost * (N_STEPS - 1) / N_STEPS
        values.append(N_STEPS * n_events * q * (good * (1 - lost) + bad))
    return np.array(values)


def compare(job):
    """All rules for one world, step length and population, on common event paths."""
    world, step_length, p, n_careers = job
    with_traits, symmetric = WORLDS[world]
    talent, traits = make_population(100 + p, with_traits)
    naive = np.where(expected_drift(talent, traits, symmetric) > 0, SEEK, AVOID)
    best = fixed_exposure_value(talent, traits, symmetric).argmax(0)
    out = {order: {} for order in ("true", "shuffled")}
    for i in range(n_careers):
        # The same paths and draws serve every world.
        contacts = record_contacts(np.random.default_rng([11, p, i]), step_length=step_length)
        placebo_rng = np.random.default_rng([12, p, i])
        shuffled = shuffle_steps(contacts[0], contacts[1], np.random.default_rng([13, p, i]))
        for order, step in (("true", contacts[0]), ("shuffled", shuffled)):
            career = (step,) + contacts[1:]

            def run(choose):
                return play(career, talent, traits, symmetric, choose)

            gains = {name: run(lambda t, last, e=np.full(1000, level): e)[0]
                     for name, level in (("avoid", AVOID), ("passive", PASSIVE), ("seek", SEEK))}
            gains["trait_no_recovery"] = run(lambda t, last: naive)[0]
            gains["trait"] = run(lambda t, last: best)[0]
            for name, exposures in MEMORY_RULES.items():
                levels = np.array(exposures)
                gains[name], chosen = run(lambda t, last: levels[last])
                # The same exposures in random order: equal caution, no timing.
                mixed = placebo_rng.permuted(chosen, axis=0)
                gains[name + "_untimed"] = run(lambda t, last: mixed[t])[0]
            # Retreat after a loss, seek after a gain, and follow the traits after a neutral step.
            gains["combined"] = run(lambda t, last: np.where(
                last == LOSS, AVOID, np.where(last == GAIN, SEEK, best)))[0]
            for name, gain in gains.items():
                out[order].setdefault(name, []).append(gain.mean())
    return dict(world=world, step=step_length, population=p,
                **{order: {k: float(np.mean(v)) for k, v in r.items()} for order, r in out.items()})
