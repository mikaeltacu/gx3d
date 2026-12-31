"""Time integration in 3D: discs, live halos and clusters."""

from dataclasses import dataclass

import numba
import numpy as np

from . import gpu
from . import kernels3d as kernels
from .cylinder import CylinderGrid
from .sphere import SphereGrid


@dataclass
class Particles3D:
    """Positions and velocities, arrays of shape (3, n), at a common time.

    `mass` is the mass of one particle.
    """

    pos: np.ndarray
    vel: np.ndarray
    mass: float
    time: float = 0.0

    def __len__(self):
        return self.pos.shape[1]

    @property
    def radius(self):
        """Distance to the origin."""
        return np.sqrt((self.pos**2).sum(axis=0))

    @property
    def angular_momentum(self):
        """Specific angular momentum about the z axis."""
        return self.pos[0] * self.vel[1] - self.pos[1] * self.vel[0]

    def save(self, path):
        np.savez(path, pos=self.pos, vel=self.vel, mass=self.mass, time=self.time)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["pos"], f["vel"], float(f["mass"]), float(f["time"]))


class Simulation3D:
    """Evolve several live components in their common gravity.

    Parameters
    ----------
    components : dict of name -> Particles3D.
    dt : time step.
    cylinder : CylinderGrid for the flat components. Their particles that leave
        this grid are passed to the spherical one until they come back.
    sphere : SphereGrid for the round components, and for the pull of the flat
        ones on them.
    flat : names of the components that use the cylindrical grid.
    rigid : fixed spherical model added to the field (needs `sphere`).
    recentre : keep the grids on the densest point, found at this time interval.
        Needed with a live halo or a cluster, since both drift.
    centre_scale : size of the region that defines the centre.
    double : float64 particles, for checks. threads : all cores by default.
    device : "cpu", "gpu", or "auto" for the graphics card, if there is one and the
        particles are many. Both follow the same method.

    The integrator is that of `Simulation`: velocities half a step behind.
    """

    def __init__(self, components, dt, cylinder: CylinderGrid = None, sphere: SphereGrid = None,
                 flat=("disc",), rigid=None, recentre=None, centre_scale=0.5, double=False,
                 threads=None, device="auto"):
        self.dt, self.cylinder, self.sphere = float(dt), cylinder, sphere
        self.flat = {name for name in components if name in flat and cylinder is not None}
        if sphere is None and (len(self.flat) < len(components) or rigid or recentre):
            raise ValueError("round components, rigid models and recentring need a SphereGrid")
        if rigid and recentre:
            raise ValueError("a rigid model stays at the origin: no recentring")
        times = {p.time for p in components.values()}
        if len(times) != 1:
            raise ValueError("the components must be at the same time")
        self._behind = False  # True when the arrays here are older than those of the card
        self.start, self.steps = times.pop(), 0
        most = numba.config.NUMBA_NUM_THREADS
        self.threads = min(threads or most, most)
        self._real, self._exact = (np.float64 if double else np.float32), double
        self.names = list(components)
        self.mass = {k: p.mass for k, p in components.items()}
        self._pos = {k: np.array(p.pos, self._real, order="C") for k, p in components.items()}
        self._vel = {k: np.array(p.vel, self._real, order="C") for k, p in components.items()}
        self.centre, self._scale = np.zeros(3), centre_scale
        self._every = max(1, round(recentre / dt)) if recentre else 0
        self.rigid = rigid
        self._rigid = sphere.rigid(rigid) if rigid else 0.0
        self._layout()
        if self._every:
            self._recentre(iterations=20)
        self._pass(kernels.DEPOSIT)
        acceleration, _ = self._read()
        for k in self.names:
            self._vel[k] -= (0.5 * self.dt * acceleration[k]).astype(self._real)
        self.device = gpu.pick(device, double, len(self), 100_000)
        self._card = gpu.GalaxyOnCard(self) if self.device == "gpu" else None

    @property
    def centre(self):
        """Point on which the grids are centred."""
        self._fetch()
        return self._centre

    @centre.setter
    def centre(self, value):
        self._centre = value

    def _fetch(self):
        if self._behind:
            self._card.fetch(self)
            self._behind = False

    def _layout(self):
        c, s = self.cylinder, self.sphere
        self._cylinder = (c.unit, c.alpha, c.dz, c.n_r, c.n_z) if c else (1.0, 1.0, 1.0, 2, 3)
        self._n_phi = c.n_phi if c else 2
        self._sphere = (s.unit, s.beta) if s else (1.0, 1.0)
        self._radii = np.asarray(s.radii if s else [0.0, 1.0], self._real)
        self._l_max = s.l_max if s else 0

    def _pass(self, mode, new_centre=None):
        """Send all particles through the kernels; after a deposit, solve for the field."""
        numba.set_num_threads(self.threads)
        new_centre = self.centre if new_centre is None else new_centre
        c, s, n = self.cylinder, self.sphere, self.threads
        shells = s.empty().shape if s else (2, 2, 1, 2)
        grid = (c.n_r, c.n_phi + 1, c.n_z) if self.flat else (2, 2, 2)
        mass, own, spill = np.zeros(grid), np.zeros(shells), np.zeros(shells)
        if self.flat:
            mass = mass[:, :-1]
        out = {}
        for k in self.names:
            read, size = mode == kernels.READ, len(self._pos[k][0])
            acc = np.zeros((3, size if read else 0), self._real)
            phi = np.zeros(size if read and s else 0, self._real)
            grids = np.zeros((n, *grid))
            owns, spills = np.zeros((n, *shells)), np.zeros((n, *shells))
            field, near, far = self._field if mode != kernels.DEPOSIT else self._no_field(shells)
            kernels.sweep(self._pos[k], self._vel[k], self.dt, mode, k in self.flat, self.centre,
                          new_centre, field, self._cylinder, self._n_phi, near, far, self._radii,
                          self._sphere, self._l_max, self._exact, acc, phi, grids, owns, spills, n)
            out[k] = acc, phi
            if k in self.flat and not read:
                mass += self.mass[k] * kernels.fold_grid(grids)
            own += self.mass[k] * owns.sum(axis=0)
            spill += self.mass[k] * spills.sum(axis=0)
        if mode == kernels.READ:
            return out
        self.centre = new_centre
        self._disc_mass = mass  # mass on each point of the cylindrical grid
        self._solve(mass, own, spill, shells)

    @property
    def disc_mass(self):
        """Mass on each point of the cylindrical grid."""
        self._fetch()
        return self._disc_mass

    def _no_field(self, shells):
        empty = np.zeros(shells, self._real)
        return np.zeros((2, 2, 2, 3), np.float32), empty, empty

    def _solve(self, mass, own, spill, shells):
        field, near, far = self._no_field(shells)
        if self.flat:
            field = self.cylinder.acceleration(mass)
        if self.sphere:
            near = self.sphere.sweep(spill) + self._rigid
            far = (near + self.sphere.sweep(own)).astype(self._real)
            near = near.astype(self._real)
        self._field = field, near, far

    def _read(self):
        self._fetch()
        out = self._pass(kernels.READ)
        return {k: a for k, (a, _) in out.items()}, {k: p for k, (_, p) in out.items()}

    def _recentre(self, iterations=3):
        self.centre = self._find_centre(iterations)

    def _find_centre(self, iterations=3):
        centre = self.centre.copy()
        for _ in range(iterations):
            total = np.zeros(4)
            for k in self.names:
                total += self.mass[k] * kernels.weighted_centre(
                    self._pos[k], centre, self._scale, self.threads).sum(axis=0)
            centre = centre + total[1:] / total[0]
        return centre

    @property
    def time(self):
        return self.start + self.steps * self.dt

    def __len__(self):
        return sum(p.shape[1] for p in self._pos.values())

    def step(self, n=1):
        """Advance by n time steps."""
        if self._card:
            self._card.step(n, self.steps)
            self.steps += n
            self._behind = True
            return
        for _ in range(n):
            new = None
            if self._every and self.steps % self._every == 0:
                new = self._find_centre()
            self._pass(kernels.ADVANCE, new)
            self.steps += 1

    def run(self, until, every=None, callback=None):
        """Advance to time `until`, calling callback(self) every `every` time units."""
        stride = max(1, round((every or until - self.time) / self.dt))
        last = round((until - self.start) / self.dt)
        if callback:
            callback(self)
        while self.steps < last:
            self.step(min(stride, last - self.steps))
            if callback:
                callback(self)
        return self

    def positions(self, name):
        """Current positions of a component relative to the centre, shape (3, n)."""
        self._fetch()
        return self._pos[name] - self.centre[:, None].astype(self._real)

    def particles(self):
        """Current state of every component, positions and velocities at the same time."""
        acceleration, _ = self._read()
        return {k: Particles3D(self._pos[k].astype(float),
                               self._vel[k] + 0.5 * self.dt * acceleration[k],
                               self.mass[k], self.time) for k in self.names}

    def integrals(self):
        """Total energy, its two parts, and the angular momentum vector."""
        acceleration, shells = self._read()
        kinetic = potential = 0.0
        spin = np.zeros(3)
        for k in self.names:
            pos = self._pos[k].astype(float)
            vel = self._vel[k] + 0.5 * self.dt * acceleration[k]
            phi = shells[k].astype(float) if self.sphere else np.zeros(pos.shape[1])
            if k in self.flat:
                phi = phi + kernels.interpolate_grid(
                    self._pos[k], self.centre, self.cylinder.potential(self.disc_mass),
                    self._cylinder, self._n_phi)
            kinetic += 0.5 * self.mass[k] * np.sum(vel**2)
            potential += 0.5 * self.mass[k] * phi.sum()
            if self.rigid:  # a fixed body: its whole potential counts, not half as for pairs
                radius = np.sqrt((pos**2).sum(axis=0))
                potential += 0.5 * self.mass[k] * np.sum(self.rigid.potential(radius))
            spin += self.mass[k] * np.cross(pos, vel, axis=0).sum(axis=1)
        return dict(time=self.time, energy=kinetic + potential, kinetic=kinetic,
                    potential=potential, angular_momentum=spin)
