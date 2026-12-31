"""Particle sets: containers, initial conditions, and GALAXY .pcs files."""

from dataclasses import dataclass

import numpy as np

from .models import KuzminToomre


@dataclass
class Particles:
    """Positions and velocities at a common time, and the mass of one particle."""

    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    mass: float
    time: float = 0.0

    def __len__(self):
        return len(self.x)

    @property
    def radius(self):
        return np.hypot(self.x, self.y)

    @property
    def angular_momentum(self):
        return self.x * self.vy - self.y * self.vx

    @classmethod
    def from_polar(cls, r, phi, v_r, v_phi, mass):
        cos, sin = np.cos(phi), np.sin(phi)
        return cls(r * cos, r * sin, v_r * cos - v_phi * sin, v_r * sin + v_phi * cos, mass)

    def save(self, path):
        """Write a .npz file that `load` reads; use it to continue a run."""
        np.savez(path, x=self.x, y=self.y, vx=self.vx, vy=self.vy, mass=self.mass, time=self.time)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["x"], f["y"], f["vx"], f["vy"], float(f["mass"]), float(f["time"]))

    @classmethod
    def read_pcs(cls, path):
        """Read a 2D particle file written by GALAXY (mkpcs or dmp2pcs)."""
        raw = np.fromfile(path, np.uint8)
        records, at = [], 0
        while at < len(raw):
            length = int(raw[at:at + 4].view("<i4")[0])
            records.append(raw[at + 4:at + 4 + length])
            at += length + 8
        head_i, head_f = records[0].view("<i4"), records[0].view("<f4")
        count, width = int(head_i[:3].sum()), int(head_i[3])
        if width != 4:
            raise ValueError("only 2D files of equal-mass particles are supported")
        # head: n1 n2 n3 width block time mass perturbed centred ...
        if head_i[7] or head_i[8]:
            raise ValueError("files with a perturber or a moving grid centre are not supported")
        data = np.concatenate([r.view("<f4") for r in records[1:]])[: count * 4].reshape(count, 4)
        return cls(*data.T.astype(float), mass=float(head_f[6]), time=float(head_f[5]))


def _rings(r, v_r, v_phi, mass, copies, symmetry, rng):
    """Quiet start: spread `copies` images of each particle evenly over a sector."""
    n = len(r)
    first = rng.uniform(0, 2 * np.pi / symmetry, n)
    phi = first[:, None] + 2 * np.pi / (symmetry * copies) * np.arange(copies)
    spread = lambda a: np.repeat(a, copies)
    return Particles.from_polar(spread(r), phi.ravel(), spread(v_r), spread(v_phi),
                                mass / (n * copies))


def cold_disc(disc: KuzminToomre, n, copies=3, symmetry=1, r_max=None, seed=1):
    """Kuzmin-Toomre disc on circular orbits, with a quiet start.

    Radii are spaced evenly in enclosed mass; no random numbers but the ring
    phases are used.
    """
    r_max = r_max or 8 * disc.scale
    active = float(disc.enclosed_mass(r_max))
    n_rings = n // copies
    fraction = (np.arange(n_rings) + 0.5) / n_rings * active / disc.mass
    r = disc.scale * np.sqrt(1 / (1 - fraction) ** 2 - 1)
    speed = disc.circular_speed(r)
    return _rings(r, np.zeros_like(r), speed, active, copies, symmetry,
                  np.random.default_rng(seed))


def cool_disc(disc: KuzminToomre, total, n, Q=1.2, r_max=None, seed=1):
    """Disc with random motions set by Toomre's Q, in the field of `total`.

    Velocities follow the epicyclic approximation with asymmetric drift: the
    disc is close to equilibrium, not exactly in it.
    """
    rng = np.random.default_rng(seed)
    r_max = r_max or 5 * disc.scale
    active = float(disc.enclosed_mass(r_max))
    fraction = (rng.permutation(n) + rng.uniform(size=n)) / n * active / disc.mass
    r = disc.scale * np.sqrt(1 / (1 - fraction) ** 2 - 1)

    table = np.linspace(1e-3, r_max, 2000)
    omega, kappa = total.frequencies(table)
    density = disc.surface_density(table)
    v_circ = table * omega
    sigma_r = np.minimum(Q * 3.36 * density / kappa, 0.5 * v_circ.max())
    ratio2 = (kappa / (2 * omega)) ** 2
    gradient = np.gradient(np.log(density * sigma_r**2), np.log(table))
    mean2 = v_circ**2 + sigma_r**2 * (1 - ratio2 + gradient)
    mean = np.sqrt(np.maximum(mean2, 0))
    look = lambda column: np.interp(r, table, column)
    v_r = look(sigma_r) * rng.standard_normal(n)
    v_phi = look(mean) + look(sigma_r * np.sqrt(ratio2)) * rng.standard_normal(n)
    return Particles.from_polar(r, rng.uniform(0, 2 * np.pi, n), v_r, v_phi, active / n)
