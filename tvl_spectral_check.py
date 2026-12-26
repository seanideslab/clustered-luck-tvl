"""Independent spectral check of the passive TvL model. Requires NumPy and SciPy.
python tvl_spectral_check.py --cutoff 5000 --repo /path/to/clustered-luck-tvl
Omit --repo to compute theoretical predictions only. No files are changed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import j0, j1

SIDE, H = 201, 80
Q = np.pi / SIDE**2  # passive radius 1

def overlap(d, radius=1.0):
    """One-step return given uniform position in a disk, same radius both times."""
    x = d / (2 * radius)
    return 0.0 if x >= 1 else 2 * (np.arccos(x) - x*np.sqrt(1-x*x)) / np.pi

def fano(d, cutoff):
    """Exact lags 0 and 1, Fourier sum for lags 2,...,H-1 on the torus."""
    total = 0.
    for i in range(0, cutoff, 160):
        a = np.arange(i, min(i+160, cutoff))[:, None]
        b = np.arange(min(i+160, cutoff))[None, :]
        u, v = np.nonzero((a >= b) & (a > 0))
        x = np.hypot(u+i, v) * (2*np.pi/SIDE)
        weight = np.where((v == 0) | (v == u+i), 4, 8)
        y = j0(d*x)
        # sum_{h=2}^{H-1} (1-h/H) y^h
        series = y*y*((H-2)-(H-1)*y+y**(H-1))/(H*(1-y)**2)
        total += np.sum(weight*(2*j1(x)/x)**2*series)
    return 1-Q + 2*((1-1/H)*(overlap(d)-Q) + Q*total)

def predict(f, n, seed=None):
    # Nominal moments ignore tiny tail clipping. For sample moments match model.py.
    if seed is None:
        m, m2, var = .6, .37, .01
    else:
        t = np.clip(np.random.default_rng(seed).normal(.6,.1,1000),0,1)
        m, m2, var = t.mean(), (t*t).mean(), t.var()
    ng = round(n/2)
    g, b = H*Q*ng, H*Q*(n-ng)
    within = g*(m-m2) + f*(g*m2+b)
    return within, within/(g*g*var)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cutoff', type=int, default=2000)
    parser.add_argument('--repo', type=Path)
    args = parser.parse_args()
    if args.cutoff < 2:
        parser.error('cutoff must be at least 2')
    fs = {d:fano(d,args.cutoff) for d in (.5,1,1.5,2,3,4,8)}
    fs[0] = 1-Q
    print('step (0=scattered), F, nominal k, mean k for seeds 300..303')
    for d,f in fs.items():
        print(d, *np.round([f,predict(f,500)[1],np.mean(
            [predict(f,500,s)[1] for s in range(300,304)])], 7))
    if args.repo is None:
        return
    rows = json.loads((args.repo/'results'/'variance_law.json').read_text(encoding='utf8'))
    errors = []
    print('events, step (0=scattered), prediction, simulated, relative error (%)')
    for row in rows:
        d = 0 if row['scattered'] else row['step']
        n = row['n_events']
        val = predict(fs[d], n, 0)[0]
        sim = row['variance_simulated']
        err = 100*(val/sim-1)
        errors.append(abs(err))
        print(n,d,val,sim,err)
    print('Maximum absolute relative error (%)', max(errors))

if __name__ == '__main__':
    main()
