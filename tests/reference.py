"""Small runs in double precision whose results are stored in reference.json.

They pin down every convention of the code: another implementation of the same method
must give the same numbers. Write the file again, after a wanted change only, with
    python tests/reference.py
"""

import json
from pathlib import Path

import numpy as np

from gx3d import (Cluster, CylinderGrid, ExponentialDisc, Hernquist, King, KuzminToomre, LinearModes, Logarithmic,
                  Plummer, PolarGrid, Simulation, Simulation3D, SphereGrid, cold_disc, cool_disc, disc_particles,
                  sphere_particles, warm_disc)

FILE = Path(__file__).with_name("reference.json")


def _state(p):
    """A few stars, and sums that see them all."""
    pos = np.stack([p.x, p.y]) if hasattr(p, "x") else p.pos
    vel = np.stack([p.vx, p.vy]) if hasattr(p, "x") else p.vel
    return dict(first=[*pos[:, 0], *vel[:, 0]], last=[*pos[:, -1], *vel[:, -1]],
                size=np.sqrt((pos**2).sum(axis=0)).mean(), speed=np.sqrt((vel**2).sum(axis=0)).mean(), mass=p.mass)


def _integrals(sim):
    return {k: np.asarray(v).tolist() for k, v in sim.integrals().items()}


def starts():
    disc, halo = KuzminToomre(softening=0.1), Logarithmic(0.6, 1.0)
    grid = CylinderGrid(40, 48, 21, 0.15, 0.08, 0.1, range(3))
    thick, dark = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    return dict(cold=_state(cold_disc(disc, 3000)), cool=_state(cool_disc(disc, disc + halo, 2000)),
                warm=_state(warm_disc(2048)), plummer=_state(sphere_particles(Plummer(), 2000)),
                king=_state(sphere_particles(King(6.0, 1.0, 0.3), 2000)),
                halo=_state(sphere_particles(dark, 2000, [thick])),
                disc=_state(disc_particles(thick, 2000, grid, [dark])))


def flat():
    """Disc in a rigid halo: 25 steps."""
    disc, halo = KuzminToomre(softening=0.1), Logarithmic(0.6, 1.0)
    p = cool_disc(disc, disc + halo, 2000)
    sim = Simulation(p, PolarGrid(80, 64, 0.08, 0.1, range(5)), 0.04, rigid=halo, double=True).run(1)
    return dict(_state(sim.particles()), **_integrals(sim), ring_mass=sim.surface_mass.sum(axis=1)[:20].tolist())


def galaxy():
    """Disc in a live halo, with recentring: 25 steps."""
    grid = CylinderGrid(40, 48, 21, 0.15, 0.08, 0.1, range(3))
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    parts = {"disc": disc_particles(disc, 1000, grid, [halo]), "halo": sphere_particles(halo, 2000, [disc])}
    sim = Simulation3D(parts, 0.04, grid, SphereGrid(100, 60, 0.1, 3), recentre=0.2, double=True).run(1)
    end = sim.particles()
    return dict(disc=_state(end["disc"]), halo=_state(end["halo"]), centre=sim.centre.tolist(), **_integrals(sim))


def cluster():
    p = sphere_particles(Plummer(), 100)
    mass = np.linspace(0.5, 1.5, 100) / 100
    c = Cluster(p.pos, p.vel, mass, softening=0.05, device="cpu").run(1)
    return dict(first=c.pos[:, 0].tolist(), last=c.vel[:, -1].tolist(), energy=c.energy(), pairs=c.pairs,
                centre=c.centre().tolist(), radii=c.lagrangian_radii().tolist())


def modes():
    return {str(s): [w.real, w.imag] for s in (0.0, 0.05) for w in [LinearModes(s).solve(0.59 + 0.21j if s == 0 else
                                                                                         0.47 + 0.13j)]}


CASES = dict(starts=starts, flat=flat, galaxy=galaxy, cluster=cluster, modes=modes)

if __name__ == "__main__":
    FILE.write_text(json.dumps({k: f() for k, f in CASES.items()}, indent=1, default=float) + "\n")
