"""Time integration."""

import numba
import numpy as np

from . import gpu, kernels
from .grid import PolarGrid
from .particles import Particles


class Simulation:
    """Evolve particles in their own gravity, plus an optional rigid field.

    Parameters
    ----------
    particles : initial state.
    grid : PolarGrid that computes the self-gravity.
    dt : time step.
    rigid : model of a rigid axisymmetric component. Use it for a halo, or to
        replace the m = 0 self-gravity of the disc when 0 is not among the
        grid harmonics.
    double : integrate in float64 instead of float32 (slower, for checks).
    threads : number of processor threads; all cores by default.
    device : "cpu", "gpu", or "auto" for the graphics card, if there is one and the
        particles are many. Both follow the same method.

    The integrator is GALAXY's leapfrog: velocities are kept half a step behind
    positions. `particles()` gives both at the same time.
    """

    TABLE = 32  # points of the rigid-force table per grid ring

    def __init__(self, particles: Particles, grid: PolarGrid, dt, rigid=None,
                 double=False, threads=None, device="auto"):
        self.grid, self.dt, self.rigid = grid, float(dt), rigid
        self._behind = False  # True when the arrays here are older than those of the card
        self.start, self.steps = particles.time, 0
        self.mass = particles.mass
        self.threads = min(threads or numba.config.NUMBA_NUM_THREADS, numba.config.NUMBA_NUM_THREADS)
        self._real = np.float64 if double else np.float32
        self._exact = double
        self._x, self._y, self._vx, self._vy = (
            np.array(a, self._real) for a in (particles.x, particles.y, particles.vx, particles.vy))
        self._ring, self._spoke = np.empty_like(self._x), np.empty_like(self._x)
        self._rigid_table = self._tabulate_rigid()
        numba.set_num_threads(self.threads)
        g = grid
        self._geometry = (g.unit, g.alpha, g.n_r, g.n_phi, g.n_sector, self._exact, self.threads)
        self._counts = kernels.deposit(self._x, self._y, self._ring, self._spoke, *self._geometry)
        self._solve()
        self._kick(-0.5 * self.dt)
        self.device = gpu.pick(device, double, len(self), 100_000)
        self._card = gpu.DiscOnCard(self) if self.device == "gpu" else None

    def _fetch(self):
        if self._behind:
            self._card.fetch(self)
            self._behind = False

    def _tabulate_rigid(self):
        rings = self.grid.n_r + self.grid.n_phi // 2  # up to 23 times the grid radius
        u = np.arange(rings * self.TABLE) / self.TABLE
        r = np.maximum(self.grid.unit * np.expm1(self.grid.alpha * u), 1e-6)
        table = np.zeros_like(r) if self.rigid is None else self.rigid.radial_force(r) / r
        return np.asarray(table, self._real)

    def _far_mass(self):
        """Mass that attracts particles outside the grid."""
        return self._counts.sum() * self.mass if self.grid.harmonics[0] == 0 else 0.0

    def _solve(self):
        self._field = self.grid.acceleration(self._counts * self.mass).astype(self._real)

    def _kick(self, dt):
        a = self._acceleration()
        self._vx += (dt * a[:, 0]).astype(self._real)
        self._vy += (dt * a[:, 1]).astype(self._real)

    def _acceleration(self):
        g = self.grid
        x, y = self._x.astype(float), self._y.astype(float)
        a = kernels.interpolate(x, y, self._field, g.unit, g.alpha, g.n_r, g.n_phi)
        if self.rigid is not None:
            r = np.maximum(np.hypot(x, y), 1e-6)
            pull = self.rigid.radial_force(r) / r
            a += np.stack([pull * x, pull * y], axis=1)
        r2 = x**2 + y**2
        out = np.flatnonzero(r2 > g.edge**2)
        pull = -self._far_mass() / (r2[out] + g.softening**2) ** 1.5
        a[out] += np.stack([pull * x[out], pull * y[out]], axis=1)
        return a

    @property
    def time(self):
        return self.start + self.steps * self.dt

    @property
    def surface_mass(self):
        """Mass on each grid point, shape (ring, sector spoke)."""
        self._fetch()
        return self._counts * self.mass

    def step(self, n=1):
        """Advance by n time steps."""
        if self._card:
            self._card.step(n)
            self.steps += n
            self._behind = True
            return
        numba.set_num_threads(self.threads)
        for _ in range(n):
            far = self._real(self._far_mass())
            self._counts = kernels.advance(
                self._x, self._y, self._vx, self._vy, self._ring, self._spoke,
                self._real(self.dt), self._field, self._rigid_table, self.TABLE, far,
                self._real(self.grid.softening), *self._geometry)
            self._solve()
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

    def particles(self):
        """Current state, with positions and velocities at the same time."""
        self._fetch()
        a = self._acceleration()
        half = 0.5 * self.dt
        return Particles(self._x.astype(float), self._y.astype(float),
                         self._vx + half * a[:, 0], self._vy + half * a[:, 1],
                         self.mass, self.time)

    def __len__(self):
        return len(self._x)

    def positions(self):
        """Current positions, without copying."""
        self._fetch()
        return self._x, self._y

    def integrals(self):
        """Total energy, angular momentum, and the kinetic and potential parts."""
        p, g = self.particles(), self.grid
        phi = kernels.interpolate(p.x, p.y, g.potential(self.surface_mass)[..., None],
                                  g.unit, g.alpha, g.n_r, g.n_phi)[:, 0]
        kinetic = 0.5 * self.mass * np.sum(p.vx**2 + p.vy**2)
        potential = 0.5 * self.mass * phi.sum()
        # particles outside the grid feel it but do not act on it: whole pair energy
        out = p.radius > g.edge
        potential -= self.mass * np.sum(self._far_mass() / np.hypot(p.radius[out], g.softening))
        if self.rigid is not None:
            potential += self.mass * np.sum(self.rigid.potential(p.radius))
        return dict(time=self.time, energy=kinetic + potential, kinetic=kinetic,
                    potential=potential, angular_momentum=self.mass * p.angular_momentum.sum())
