"""Response durations for slower and rarer events than in the main sweep.

Halving the step length and quartering the number of events quadruples both clocks of the retreat,
R^2/d^2 and t_p, and leaves their ratio unchanged. Two-clock scaling then requires that the best
duration, apart from a correction of a few steps, quadruples as well. The career is four times as
long, so its length in units of the diffusion time is unchanged too. The four settings below were
predicted from the partner settings of the main sweep before they were simulated.

Usage: python slow_events.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import scaling

N_STEPS, N_CAREERS = 2560, 20
# (events, step length), partner in the main sweep: (4 x events, 2 x step length)
SETTINGS = ((125, 0.25), (250, 0.25), (125, 0.35), (250, 0.35))


def simulate(job):
    n_events, step_length, p = job
    durations = scaling.duration_grid(N_STEPS)
    gain = scaling.career_set(p, step_length, durations, n_steps=N_STEPS, n_events=n_events,
                              n_careers=N_CAREERS, worlds=("symmetric",))
    return dict(n_events=n_events, step=step_length, population=p, n_steps=N_STEPS,
                durations=durations, gain=gain["symmetric"].tolist())


def main():
    jobs = [(n, d, p) for p in range(20) for n, d in SETTINGS]
    with Pool() as pool:
        rows = []
        for r in pool.imap(simulate, jobs):
            rows.append(r)
            print(len(rows), len(jobs), file=sys.stderr, flush=True)
    Path("results/slow_events.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
