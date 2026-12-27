"""How long should a memory last? Response duration against the speed of the events.

After each trigger (a net loss for retreat, a net gain for advance) the agent holds the changed
exposure for h steps, and a new trigger restarts the clock. All durations are played on the same
event paths. Event density and the length of a career can be changed.
"""
import numpy as np
from scipy.special import j0, j1

from memory import N_DRAWS
from model import (AVOID, FALSE_ALARM, RADII, RETRY_COST, SEEK, SOFT_LOSS, WORLD_SIZE, WORLDS,
                   _OFFSETS, make_population)


def record_contacts(rng, n=1000, n_events=500, step_length=2.0, n_steps=80):
    """As memory.record_contacts, for any career length."""
    agent_at = -np.ones(WORLD_SIZE ** 2, int)
    agent_at[rng.choice(WORLD_SIZE ** 2, n, replace=False)] = np.arange(n)
    x, y = rng.uniform(0, WORLD_SIZE, (2, n_events))
    steps, agents, goods, near = [], [], [], []
    for t in range(n_steps):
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
        near.append(dist[event, patch] <= RADII[AVOID])
    step = np.concatenate(steps)
    return (step, np.concatenate(agents), np.concatenate(goods), np.concatenate(near),
            rng.random((N_DRAWS, len(step))))


def play_durations(contacts, talent, traits, symmetric, advance, durations, n_steps=80,
                   min_loss=1e-9):
    """Mean log2 gain of the population for every response duration (0 means never respond).

    Retreat follows net losses above min_loss doublings.
    """
    step, agent, is_good, near, u = contacts
    n, m = len(talent), len(durations)
    _, insight, persistence, resilience = traits
    a = agent
    success = u[1] < talent[a]
    retry = ~success & (u[2] < persistence[a])
    good_value = (success | (retry & (u[3] < talent[a]))) * 1.0 + retry * RETRY_COST
    good_value *= u[0] >= FALSE_ALARM * insight[a]
    dodged = u[0] < insight[a]
    if symmetric:
        dodged = dodged | (u[3] < talent[a])
    soft = u[4] < resilience[a]
    value = np.where(is_good, good_value, np.where(dodged, 0.0, np.where(soft, SOFT_LOSS, -1.0)))
    recovery = ~is_good & ~dodged & soft

    bounds = np.searchsorted(step, np.arange(n_steps + 1))
    durations = np.asarray(durations)[:, None]
    until = np.zeros((m, n), int)             # the response is active at steps t < until
    blocked = np.full((m, n), -1)             # good contacts are worthless at this step
    total = np.zeros(m)
    for t in range(n_steps):
        c = slice(bounds[t], bounds[t + 1])
        who, inverse = np.unique(agent[c], return_inverse=True)
        k = len(who)
        if k == 0:
            continue
        active = until[:, who] > t
        seeking = active if advance else ~active
        counts = seeking[:, inverse] | near[c]
        counts_good = counts & ~(is_good[c] & (blocked[:, agent[c]] == t))
        cell = (np.arange(m)[:, None] * k + inverse).ravel()
        change = np.bincount(cell, (counts_good * value[c]).ravel(), m * k).reshape(m, k)
        rec = np.bincount(cell, (counts & recovery[c]).ravel(), m * k).reshape(m, k) > 0
        total += change.sum(1)
        trigger = change > 1e-9 if advance else change < -min_loss
        until[:, who] = np.where(trigger, t + 1 + durations, until[:, who])
        blocked[:, who] = np.where(rec, t + 1, blocked[:, who])
    return total / n


def recontact(a, b, d, lags, k_max=300.0, dk=0.002):
    """P_n(a, b; d): an event uniform in a disc of radius a lies within b after n steps (plane)."""
    k = np.arange(dk / 2, k_max, dk)
    shape = k * (2 * j1(k * a) / (k * a)) * (2 * j1(k * b) / (k * b))
    step = j0(k * d)
    lags = np.asarray(lags)
    out, power, last = [], np.ones_like(k), 0
    for lag in lags:
        power = power * step ** int(lag - last)
        last = lag
        out.append(b * b / 2 * dk * np.sum(shape * power))
    return np.array(out)


def career_set(p, step_length, durations, n_steps=80, n_events=500, n_careers=30, seed=11,
               worlds=tuple(WORLDS), min_loss=1e-9):
    """Mean gain at each duration in the chosen worlds, for one population."""
    out = {w: np.zeros(len(durations)) for w in worlds}
    for i in range(n_careers):
        contacts = record_contacts(np.random.default_rng([seed, p, i]), n_events=n_events,
                                   step_length=step_length, n_steps=n_steps)
        for world in worlds:
            with_traits, symmetric = WORLDS[world]
            talent, traits = make_population(100 + p, with_traits)
            out[world] += play_durations(contacts, talent, traits, symmetric, world == "TvL",
                                         durations, n_steps, min_loss) / n_careers
    return out


def duration_grid(longest):
    """Integer durations, dense at the start and geometric later. Zero means no response."""
    n = int(round(np.log(longest) / np.log(1.25))) + 1
    grid = {int(round(x)) for x in np.geomspace(1, longest, n)}
    return sorted(grid | {0, 2, 3, 4, 5, 6, 7, 8, 10})


def best_duration(durations, gain, n_fit=5):
    """Peak of the gain, from a parabola in log h through the points around the maximum.

    Returns 0 when no response beats never responding.
    """
    h, g = np.asarray(durations[1:], float), np.asarray(gain[1:], float)
    top = int(g.argmax())
    if g[top] <= gain[0]:
        return 0.0
    first = min(max(top - n_fit // 2, 0), len(h) - n_fit)
    x = np.log(h[first:first + n_fit])
    a, b, _ = np.polyfit(x, g[first:first + n_fit], 2)
    if a >= 0:
        return float(h[top])
    return float(np.exp(np.clip(-b / (2 * a), x[0], x[-1])))


def best_duration_interval(durations, gains, t_value=2.093):
    """Best duration of the mean curve, with a jackknife 95% interval over populations.

    gains: populations x durations. The interval is computed for log h.
    """
    gains = np.asarray(gains)
    n = len(gains)
    best = best_duration(durations, gains.mean(0))
    if best == 0:
        return 0.0, 0.0, 0.0
    left_out = np.log([max(best_duration(durations, np.delete(gains, i, 0).mean(0)), 0.5)
                       for i in range(n)])
    error = np.sqrt((n - 1) / n * ((left_out - left_out.mean()) ** 2).sum())
    return best, best * np.exp(-t_value * error), best * np.exp(t_value * error)


def payback_time(gain_per_contact, loss=1.0, n_events=500):
    """Steps in which the good contacts given up by a retreat are worth one loss."""
    area = np.pi * (RADII[SEEK] ** 2 - RADII[AVOID] ** 2) / WORLD_SIZE ** 2
    return loss / (n_events / 2 * area * gain_per_contact)


def collapse(step, best, payback, offset, degree=2):
    """Fit log[(h* + offset) d^2/R^2] by a polynomial in log[t_p d^2/R^2].

    Returns the polynomial and the residuals in log units.
    """
    size = np.asarray(step) ** 2 / RADII[SEEK] ** 2
    x, y = np.log(payback * size), np.log((best + offset) * size)
    curve = np.polyfit(x, y, degree)
    return curve, y - np.polyval(curve, x)


def collapse_measure(step, best, payback, offset, n_events):
    """Data collapse without a fitted curve: mean distance in log units between the points of one
    density and the interpolated points of every other density, where they overlap.
    """
    size = np.asarray(step) ** 2 / RADII[SEEK] ** 2
    x, y = np.log(payback * size), np.log((best + offset) * size)
    distance = []
    for basis in np.unique(n_events):
        i = np.flatnonzero(n_events == basis)
        i = i[np.argsort(x[i])]
        j = (n_events != basis) & (x >= x[i[0]]) & (x <= x[i[-1]])
        distance.append(np.abs(y[j] - np.interp(x[j], x[i], y[i])))
    return float(np.concatenate(distance).mean())


def scaling_fit(step, best, payback):
    """Offset that collapses the points, spread around the curve, and the two exponents.

    The exponents are fitted separately to h* + offset ~ t_p^alpha (R/d)^beta.
    """
    offsets = np.arange(0, 5.001, 0.05)
    spread = [collapse(step, best, payback, o)[1].std() for o in offsets]
    offset = float(offsets[int(np.argmin(spread))])
    design = np.column_stack([np.ones(len(step)), np.log(payback),
                              np.log(RADII[SEEK] / np.asarray(step))])
    _, alpha, beta = np.linalg.lstsq(design, np.log(best + offset), rcond=None)[0]
    return dict(offset=offset, spread=float(min(spread)), spread_without_offset=float(spread[0]),
                alpha=float(alpha), beta=float(beta), mismatch=float(beta - 2 * (1 - alpha)))
