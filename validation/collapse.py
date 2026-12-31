"""Core collapse of a Plummer cluster of equal stars, against published N-body runs.

Giersz & Heggie (1994, MNRAS 270, 298, table 2) followed 56 clusters of 500 stars. They
give the median times at which a pair bound by more than 1, 3 and 10 kT first appears
(3/2 kT is the mean kinetic energy of a star). The same times are measured here, in
N-body units. A pair that is bound for a moment only, in passing, does not count. Their "end of core collapse" (164) is something else, the minimum of the
central potential averaged over all runs, and has no published error.

    python collapse.py [runs]    writes collapse_500.json
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from gx3d.cluster import Cluster
from gx3d.equilibrium import Plummer, sphere_particles

STARS = 500
PUBLISHED = {1: 119, 3: 135, 10: 151}  # binding energy in kT: median time


def pairs(c):
    """Binding energy of each star to its nearest neighbour, in kT, and who that is."""
    distance, near = cKDTree(c.pos.T).query(c.pos.T, 2)
    i, j, r = np.arange(len(c)), near[:, 1], distance[:, 1]
    m = c.mass[0]
    speed2 = ((c.vel[:, i] - c.vel[:, j]) ** 2).sum(axis=0)
    return (m * m / r - 0.25 * m * speed2) / (0.25 / len(c) / 1.5), j


def one(seed):
    n = STARS
    p = sphere_particles(Plummer(1.0, 3 * np.pi / 16, 20.0), n, seed=seed)  # N-body units
    c = Cluster(p.pos - p.pos.mean(axis=1)[:, None], p.vel - p.vel.mean(axis=1)[:, None], 1 / n,
                softening=1e-4, threads=1)
    energy, first = c.energy(), {}
    before, partner = pairs(c)
    while c.time < 330 and len(first) < len(PUBLISHED):
        c.run(c.time + 0.5)
        now, near = pairs(c)
        # a true pair lasts: the same two stars half a unit (ten periods at 1 kT) earlier
        bound = np.where(near == partner, np.minimum(now, before), 0).max()
        before, partner = now, near
        first |= {level: c.time for level in PUBLISHED if level not in first and bound > level}
    return dict(seed=seed, first={k: first.get(k, 330.0) for k in PUBLISHED},
                energy_drift=float(c.energy() / energy - 1))


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 168
    with Pool() as pool:
        rows = []
        for row in pool.imap_unordered(one, range(1, runs + 1)):
            print(row, flush=True)
            rows.append(row)
    out, rng = dict(stars=STARS, runs=rows, median={}), np.random.default_rng(0)
    for level, published in PUBLISHED.items():
        times = np.array([r["first"][level] for r in rows])
        again = np.median(rng.choice(times, (4000, runs)), axis=1)  # bootstrap
        out["median"][level] = dict(gx3d=float(np.median(times)), error=float(again.std()), published=published)
        print(f"pair above {level:2} kT: median time {np.median(times):.0f} +- {again.std():.0f}, published {published}")
    Path(__file__).with_name("collapse_500.json").write_text(json.dumps(out, indent=1))
