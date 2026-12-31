"""Appendix A by direct simulation: the return kernel and the trigger age.

An event starts at distance y from the agent with a fresh trigger. It walks, and at every later step
inside the avoidance radius it triggers again with probability p. No equation enters the simulation.

Usage: python kernel_check.py
"""
import json
from pathlib import Path

import numpy as np

from memory_theory import FAR, NEAR, step_kernel

DR = 0.1
STEPS = (2, 5, 10, 20)


def theory(d, p, cell):
    """Chance to be in the seeking disk after n steps without a new trigger, and g_n."""
    K = step_kernel(d, DR, 10 + 25 * d)
    n, near, far = len(K), int(round(NEAR / DR)), int(round(FAR / DR))
    survive = np.ones(n)
    survive[:near] -= p
    b, g, out = K[:, cell], 1.0, {}
    for step in range(1, max(STEPS) + 1):
        if step in STEPS:
            out[step] = (b[:far].sum(), g)
        g -= p * b[:near].sum()              # Trigger age: z is the position at step n
        b = K @ (survive * b)                # Return kernel: z is the last position before x
    return out


def simulate(d, p, cell, rng, walkers):
    r = np.sqrt(rng.uniform((cell * DR) ** 2, ((cell + 1) * DR) ** 2, walkers))
    x, y, clean, out = r, np.zeros(walkers), np.ones(walkers, bool), {}
    for step in range(1, max(STEPS) + 1):
        a = rng.uniform(0, 2 * np.pi, walkers)
        x, y = x + d * np.cos(a), y + d * np.sin(a)
        r = np.hypot(x, y)
        if step in STEPS:
            out[step] = ((clean & (r <= FAR)).mean(), clean.mean())
        clean &= ~((r <= NEAR) & (rng.random(walkers) < p))
    return out


def main(walkers=2_000_000):
    rng, rows = np.random.default_rng(23), []
    for d in (0.5, 2.0):
        for p in (0.4, 1.0):
            for cell in (2, 12):
                t, s = theory(d, p, cell), simulate(d, p, cell, rng, walkers)
                for n in STEPS:
                    for k, name in enumerate(("in disk", "g")):
                        q = s[n][k]
                        rows.append(dict(d=d, p=p, start=(cell + .5) * DR, n=n, quantity=name,
                                         theory=float(t[n][k]), simulation=float(q),
                                         se=float(np.sqrt(q * (1 - q) / walkers))))
    gap = [abs(r["theory"] - r["simulation"]) for r in rows]
    out = dict(walkers=walkers, largest_gap=max(gap), rows=rows)
    Path("results/kernel_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print("largest gap", max(gap), "over", len(rows))


if __name__ == "__main__":
    main()
