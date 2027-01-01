"""Largest eigenvalue of the one-step operator of Section 5 for a good event, T = 0.6, d = 2.

The world is a disk. Walkers that would leave it are kept in the outermost annulus,
so probability is conserved. A disk of radius 113.4 has the area of the 201 x 201 world.
"""
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from radial_check import operator

WORLD = 201 / np.pi**.5


def growth(radius, dr=.125, size=WORLD, mult=1.6):
    K, edges = operator(dr, size, 8)
    n = K.shape[0]
    lost = np.clip(1 - np.asarray(K.sum(axis=1)).ravel(), 0, None)
    K = K + csr_matrix((lost, (np.arange(n), np.full(n, n - 1))), shape=(n, n))
    weight = np.where(edges[1:] <= radius + 1e-9, mult, 1.)
    return float(eigs(K.multiply(weight[None, :]).tocsr(), k=1, which='LR', v0=np.ones(n))[0][0].real)


if __name__ == '__main__':
    rows = []
    for radius in (.5, 1., 1.25, 1.5, 1.75, 2.):
        g = growth(radius)
        rows.append({'radius': radius, 'growth': g, '80-step factor': g**80, '80 ln growth': 80 * np.log(g),
                     'growth, annuli 1/16': growth(radius, .0625), 'growth, world of radius 60': growth(radius, size=60)})
        print(rows[-1], flush=True)
    json.dump(rows, open('results/growth_rate.json', 'w'), indent=1)
