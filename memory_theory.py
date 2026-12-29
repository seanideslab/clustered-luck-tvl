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
F_GRID = np.linspace(0, 1, 11)                               # retreat caused by other events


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
    """One event of step length d around an agent that retreats after a trigger.

    With returns=False an event that leaves the seeking radius never comes back.
    """

    def __init__(self, d, durations, dr=0.1, r_max=None, closure="product", returns=True):
        from scipy.sparse import csr_matrix
        kernel = step_kernel(d, dr, r_max or min(60.0, 10 + 25 * d))
        if not returns:
            kernel[int(round(FAR / dr)):] = 0
        self.K = csr_matrix(kernel)
        edge = np.arange(self.K.shape[0] + 1) * dr
        self.durations = np.asarray(durations)
        self.closure = closure
        self.m = int(round(FAR / dr))
        self.area = np.pi * np.diff(edge[:self.m + 1] ** 2) / WORLD_SIZE ** 2
        self.near = edge[1:self.m + 1] <= NEAR + 1e-9
        self.table = np.array([self._solve(p) for p in P_GRID])

    def _solve(self, p):
        """Contacts per step, and chance that the last trigger is at most h steps old.

        Shape: durations x F_GRID x (contacts, recent near triggers, recent far triggers). While
        the agent retreats, only contacts within the small radius count, and they trigger again.
        A far contact needs no recent trigger by this event and none by the others. The product
        closure multiplies the two chances. The sum closure subtracts both risks from one, which
        can fall below zero. The floored closure is the sum closure with zero as its lowest value.
        """
        m, K, near = self.m, self.K, self.near
        survive = np.ones(K.shape[0])
        survive[:m] -= p * near
        b = K[:, :m].toarray()                   # density one step after a trigger in cell j
        alive = np.ones(m)                       # chance of no new trigger so far
        window, mass = np.zeros((m, m)), np.zeros(m)
        out, done = [], 0
        for h in self.durations:
            while done < h:
                window += b[:m]
                mass += alive
                alive = alive - ((1 - survive[:m, None]) * b[:m]).sum(0)
                b = K @ (survive[:, None] * b)
                done += 1
            row = []
            for f in F_GRID:
                A = np.eye(m)                    # far contacts happen only outside the window
                A[~near] += (1 - f if self.closure == "product" else 1) * p * window[~near]
                contacts = self._contacts(A, self.area * np.where(near, 1, 1 - f))
                recent = p * mass * contacts
                row.append([contacts.sum(), recent[near].sum(), recent[~near].sum()])
            out.append(row)
        return np.array(out)

    def _contacts(self, A, b):
        """Contacts in every cell. In the floored closure a cell whose two risks add up to more
        than one has no contacts: contacts = max(0, b - (A - 1) contacts).
        """
        if self.closure != "floor":
            return np.linalg.solve(A, b)
        open_ = np.ones(self.m, bool)            # cells that may hold contacts
        for _ in range(200):
            x = np.zeros(self.m)
            x[open_] = np.linalg.solve(A[np.ix_(open_, open_)], b[open_])
            slack = b - A @ x                    # above zero: a closed cell should reopen
            new = np.where(open_, x > 0, slack > 1e-15 * b.max())
            if (new == open_).all():
                return x
            open_ = new
        raise RuntimeError("contact balance did not converge")

    def at(self, p, f):
        """Table at each agent's trigger chance p (n) and background retreat f (n x durations)."""
        def bracket(grid, x):
            i = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
            return i, (x - grid[i]) / (grid[i + 1] - grid[i])

        (i, w), (j, v) = bracket(P_GRID, p), bracket(F_GRID, f)
        i, w, k = i[:, None], w[:, None, None], np.arange(f.shape[1])
        v = v[:, :, None]
        return ((1 - w) * ((1 - v) * self.table[i, k, j] + v * self.table[i, k, j + 1])
                + w * ((1 - v) * self.table[i + 1, k, j] + v * self.table[i + 1, k, j + 1]))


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
    away = np.zeros((len(talent), len(memory.durations)))
    for _ in range(100):                         # fraction of time spent in retreat
        bad = memory.at(c["hit"], away)
        good = memory.at(c["false_alarm"] * false_alarms, away)
        near, far = m * (bad + good)[:, :, 1:].transpose(2, 0, 1)
        # Far triggers never fall in another window. Near ones can.
        new = 1 - (1 - np.minimum(far, 1)) * np.exp(-near)
        if np.abs(new - away).max() < 1e-7:
            break
        away = 0.5 * away + 0.5 * new
    contacts_bad, contacts_good = bad[:, :, 0], good[:, :, 0]
    # A softened loss wastes the good contacts of the next step.
    wasted = 1 - np.exp(-m * contacts_bad * (c["hit"] * c["softened"])[:, None])
    next_step = np.where(memory.durations > 0, memory.area[memory.near].sum(), memory.area.sum())
    g = m * ((contacts_good - wasted * next_step) * c["gain"][:, None]
             + contacts_bad * (c["hit"] * c["loss"])[:, None])
    return g.mean(0)
