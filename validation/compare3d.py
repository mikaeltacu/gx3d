"""Compare the 3D code with GALAXY, particle by particle.

    python compare3d.py prepare [work directory]    writes the common starts
    ./run_galaxy.sh galaxy.tar [work directory]     GALAXY evolves them
    python compare3d.py [work directory]            this code does, and compares
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from galaxy_files import read_pcs, write_pcs
from gx3d.cylinder import CylinderGrid
from gx3d.equilibrium import ExponentialDisc, Hernquist, Plummer, disc_particles, sphere_particles
from gx3d.simulation3d import Simulation3D
from gx3d.sphere import SphereGrid

HERE = Path(__file__).resolve().parent


DEVICE = "gpu" if "gpu" in sys.argv[1:] else "cpu"


def compare(work, names, **grids):
    start = dict(zip(names, read_pcs(work / "run100.pcs0")))
    end = dict(zip(names, read_pcs(work / "run100.pcs10")))
    exact = Simulation3D(start, 0.02, double=True, device="cpu", **grids).run(10).particles()
    sim = Simulation3D(start, 0.02, threads=1, device=DEVICE, **grids)
    clock = time.perf_counter()
    ours = sim.run(10).particles()
    out = dict(ns_per_particle_step=round((time.perf_counter() - clock) / 500 / len(sim) * 1e9))
    for k in names:
        gap = lambda a, b: np.sqrt(((a.pos - b.pos) ** 2).sum(axis=0))
        far = gap(ours[k], end[k])
        out[k] = dict(particles=len(start[k]), moved=float(np.median(gap(start[k], end[k]))),
                      median=float(np.median(far)), percentile_99=float(np.quantile(far, 0.99)),
                      double_precision_median=float(np.median(gap(exact[k], end[k]))))
    return out


def grids():
    return dict(
        sphere=dict(sphere=SphereGrid(301, 40, 0.1, 4)),
        hybrid=dict(sphere=SphereGrid(301, 60, 0.1, 4),
                    cylinder=CylinderGrid(76, 128, 45, 0.1, 0.05, 0.06)))


def prepare(work):
    ball = sphere_particles(Plummer(), 100_000)
    ball.pos = ball.pos * np.array([[1.2], [1.0], [0.8]])  # out of equilibrium: all terms matter
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    stars = disc_particles(disc, 60_000, grids()["hybrid"]["cylinder"], [halo], Q=1.2)
    dark = sphere_particles(halo, 100_000, [disc])
    for name, parts in (("sphere", [ball]), ("hybrid", [stars, dark])):
        folder = work / name
        folder.mkdir(parents=True, exist_ok=True)
        write_pcs(folder / "run100.pcs0", parts)
        text = (HERE / "cases" / f"{name}.dat").read_text()
        for k, part in enumerate(parts):
            text = text.replace(f"@N{k + 1}@", str(len(part)))
        (folder / "run100.dat").write_text(text)


if __name__ == "__main__":
    words = [w for w in sys.argv[1:] if w not in ("prepare", "gpu")]
    work = Path(words[0]) if words else HERE / "work"
    if "prepare" in sys.argv[1:]:
        prepare(work)
        sys.exit()
    options = grids()
    results = dict(sphere=compare(work / "sphere", ["cluster"], **options["sphere"]),
                   hybrid=compare(work / "hybrid", ["disc", "halo"], **options["hybrid"]))
    (HERE / f"comparison3d{'_gpu' * (DEVICE == 'gpu')}.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
