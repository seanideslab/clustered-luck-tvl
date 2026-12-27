"""Mean-field renewal theory of retreat after a loss, without fitted parameters.

One event walks around one agent. Its potential contacts are uniform in space and time, so each
one either happens or falls in the window of h steps opened by an earlier trigger. This balance is
a linear equation for the contacts that happen, solved on a radial grid. Other events enter only
through the fraction of time that the agent spends responding to them.
"""
import numpy as np

from model import FALSE_ALARM, RADII, RETRY_COST, SEEK, SOFT_LOSS, WORLD_SIZE

NEAR, FAR = RADII[0], RADII[SEEK]
P_GRID = np.array([0, .04, .1, .2, .35, .5, .65, .8, 1.0])   # trigger chances solved on the grid


def step_kernel(d, dr, r_max, n_sub=4, n_angle=720):
    """Probability of moving from annulus j (column) to annulus i (row) in one step of length d.

    Mass beyond r_max is dropped. It does not return within the times that matter.
    """
    n = int(round(r_max / dr))
    K = np.zeros((n, n))
    angle = (np.arange(n_angle) + 0.5) * np.pi / n_angle
    for j in range(n):
        r = np.sqrt(j * j + (np.arange(n_sub) + 0.5) / n_sub * (2 * j + 1)) * dr
        new = np.sqrt(r[:, None] ** 2 + d * d + 2 * r[:, None] * d * np.cos(angle)) / dr
        K[:, j] = np.bincount(new.astype(int).ravel(), minlength=n)[:n] / (n_sub * n_angle)
    return K


class EventMemory:
    """One event of step length d around an agent that retreats after a trigger."""

    def __init__(self, d, durations, dr=0.1, r_max=None):
        self.K = step_kernel(d, dr, r_max or min(60.0, 10 + 25 * d))
        edge = np.arange(len(self.K) + 1) * dr
        self.durations = np.asarray(durations)
        self.m = int(round(FAR / dr))
        self.area = np.pi * np.diff(edge[:self.m + 1] ** 2) / WORLD_SIZE ** 2
        self.near = edge[1:self.m + 1] <= NEAR + 1e-9
        self.table = np.array([self._solve(p) for p in P_GRID])

    def _solve(self, p):
        """Contacts per step, and chance that the last trigger is at most h steps old.

        Shape: durations x (contacts, recent near triggers, recent far triggers) x (near, far
        source). While the agent retreats, only contacts within the small radius count, and they
        trigger again.
        """
        m, K, near = self.m, self.K, self.near
        survive = np.ones(len(K))
        survive[:m] -= p * near
        b = K[:, :m].copy()                      # density one step after a trigger in cell j
        alive = np.ones(m)                       # chance of no new trigger so far
        window, mass = np.zeros((m, m)), np.zeros(m)
        source = np.column_stack([self.area * near, self.area * ~near])
        out, done = [], 0
        for h in self.durations:
            while done < h:
                window += b[:m]
                mass += alive
                alive = alive - ((1 - survive[:m, None]) * b[:m]).sum(0)
                b = K @ (survive[:, None] * b)
                done += 1
            A = np.eye(m)
            A[~near] += p * window[~near]        # far contacts happen only outside the window
            contacts = np.linalg.solve(A, source)
            recent = p * mass[:, None] * contacts
            out.append([contacts.sum(0), recent[near].sum(0), recent[~near].sum(0)])
        return np.array(out)

    def at(self, p):
        """Table interpolated at each agent's trigger chance."""
        i = np.clip(np.searchsorted(P_GRID, p) - 1, 0, len(P_GRID) - 2)
        w = ((p - P_GRID[i]) / (P_GRID[i + 1] - P_GRID[i]))[:, None, None, None]
        return (1 - w) * self.table[i] + w * self.table[i + 1]


def per_contact(talent, traits, symmetric):
    """What one good and one bad contact brings to each agent."""
    _, insight, persistence, resilience = traits
    use = 1 - FALSE_ALARM * insight
    return dict(
        gain=use * (talent + (1 - talent) * persistence * (RETRY_COST + talent)),
        false_alarm=use * (1 - talent) * persistence * (1 - talent),   # a failed retry costs 5%
        hit=(1 - insight) * ((1 - talent) if symmetric else 1.0),
        loss=resilience * SOFT_LOSS - (1 - resilience),                # per realized loss
        softened=resilience)


def growth_curve(memory, talent, traits, symmetric, n_events=500, false_alarms=True):
    """Expected log2 gain per step at each response duration, averaged over agents."""
    c = per_contact(talent, traits, symmetric)
    m = n_events / 2
    bad = memory.at(c["hit"])
    good = memory.at(c["false_alarm"] * false_alarms)
    recent = m * (bad + good)
    away = np.zeros(recent.shape[:2])
    for _ in range(100):                         # fraction of time spent in retreat
        near = recent[:, :, 1, 0] + (1 - away) * recent[:, :, 1, 1]
        far = recent[:, :, 2, 0] + (1 - away) * recent[:, :, 2, 1]
        # Far triggers never fall in another window. Near ones can.
        away = 0.5 * away + 0.5 * (1 - (1 - np.minimum(far, 1)) * np.exp(-near))
    contacts_bad = bad[:, :, 0, 0] + (1 - away) * bad[:, :, 0, 1]
    contacts_good = good[:, :, 0, 0] + (1 - away) * good[:, :, 0, 1]
    # A softened loss wastes the good contacts of the next step.
    wasted = 1 - np.exp(-m * contacts_bad * (c["hit"] * c["softened"])[:, None])
    next_step = np.where(memory.durations > 0, memory.area[memory.near].sum(), memory.area.sum())
    g = m * ((contacts_good - wasted * next_step) * c["gain"][:, None]
             + contacts_bad * (c["hit"] * c["loss"])[:, None])
    return g.mean(0)
