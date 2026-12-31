"""Equilibrium starts in 3D: spheres of stars or dark matter, and thick discs.

Spheres draw their velocities from the isotropic distribution function f(E) that
Eddington's formula gives in the total potential, disc included. Units: G = 1.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator

from .cylinder import CylinderGrid
from .models import Model
from .simulation3d import Particles3D


class Sphere(Model):
    """Shared behaviour of spherical models: only density(r) and r_max are needed."""

    def __post_init__(self):
        r = np.concatenate([[0], np.geomspace(1e-5, 1, 4000) * self.r_max])
        shells = cumulative_trapezoid(4 * np.pi * r**2 * self.density(r), r, initial=0)
        outside = cumulative_trapezoid((4 * np.pi * r * self.density(r))[::-1], -r[::-1], initial=0)[::-1]
        self._tables = r, shells, outside

    def enclosed_mass(self, r):
        table, mass, _ = self._tables
        return np.interp(r, table, mass)

    def radial_force(self, r):
        r = np.asarray(r, float)
        return -self.enclosed_mass(r) / np.maximum(r, 1e-12) ** 2

    def potential(self, r):
        table, _, outside = self._tables
        r = np.asarray(r, float)
        inner = self.enclosed_mass(r) / np.maximum(r, table[1])
        return -inner - np.interp(r, table, outside)

    @property
    def total_mass(self):
        return self._tables[1][-1]


def _taper(r, r_max):
    """1 inside, falling smoothly to 0 between 0.8 r_max and r_max."""
    s = np.clip((np.asarray(r, float) / r_max - 0.8) / 0.2, 0, 1)
    return (1 - s) ** 3 * (1 + 3 * s + 6 * s**2)


@dataclass
class Plummer(Sphere):
    """Plummer sphere, cut off smoothly at r_max. `mass` is that without the cut."""

    mass: float = 1.0
    scale: float = 1.0
    r_max: float = 15.0

    def density(self, r):
        a = self.scale
        full = 3 * self.mass / (4 * np.pi * a**3) * (1 + (np.asarray(r) / a) ** 2) ** -2.5
        return full * _taper(r, self.r_max)


@dataclass
class Hernquist(Sphere):
    """Hernquist sphere: density in 1/r at the centre, 1/r^4 outside."""

    mass: float = 1.0
    scale: float = 1.0
    r_max: float = 20.0

    def density(self, r):
        r, a = np.maximum(r, 1e-6 * self.scale), self.scale
        return self.mass * a / (2 * np.pi * r * (r + a) ** 3) * _taper(r, self.r_max)


@dataclass
class King(Sphere):
    """King model, the usual description of a globular cluster.

    `depth` is the central potential W0: about 3 for a loose cluster, 9 for a very
    concentrated one. `core` is the King radius. The tidal radius follows: `r_max`.
    """

    depth: float = 6.0
    mass: float = 1.0
    core: float = 1.0

    def __post_init__(self):
        from scipy.special import erf

        def shape(w):
            w = np.maximum(w, 0)
            return np.exp(w) * erf(np.sqrt(w)) - np.sqrt(4 * w / np.pi) * (1 + 2 * w / 3)

        def slope(r, y):
            return [y[1], -2 * y[1] / r - 9 * shape(y[0]) / shape(self.depth)]

        def edge(r, y):
            return y[0]
        edge.terminal = True
        r0 = 1e-4
        run = solve_ivp(slope, (r0, 1e4), [self.depth - 1.5 * r0**2, -3 * r0], events=edge,
                        rtol=1e-9, atol=1e-11, dense_output=True)
        self.r_max = run.t[-1] * self.core
        table = np.concatenate([[0], np.geomspace(r0, run.t[-1], 4000)])
        w = np.concatenate([[self.depth], run.sol(table[1:])[0]])
        self._profile = table * self.core, shape(w)
        self._norm = 1.0
        super().__post_init__()
        self._norm = self.mass / self.total_mass
        super().__post_init__()

    def density(self, r):
        return self._norm * np.interp(r, *self._profile, right=0.0)


@dataclass
class ExponentialDisc:
    """Surface density exp(-R / scale), sech^2(z / height) vertically, cut at r_max."""

    mass: float = 1.0
    scale: float = 1.0
    height: float = 0.1
    r_max: float = 5.0

    def surface_density(self, r):
        s = np.asarray(r, float) / self.scale
        edge = self.r_max / self.scale
        inside = 1 - (1 + edge) * np.exp(-edge)
        return np.where(s <= edge, np.exp(-s), 0) * self.mass / (2 * np.pi * self.scale**2 * inside)

    def enclosed_mass(self, r):
        s, edge = np.asarray(r, float) / self.scale, self.r_max / self.scale
        s = np.minimum(s, edge)
        return self.mass * (1 - (1 + s) * np.exp(-s)) / (1 - (1 + edge) * np.exp(-edge))


def _directions(n, rng):
    c, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - c * c)
    return np.stack([s * np.cos(phi), s * np.sin(phi), c])


def distribution_function(sphere, others=()):
    """Eddington's f(E) of `sphere` in its own potential plus that of `others`.

    `others` need enclosed_mass(r); a disc counts as if spread over spheres. Returns
    the radii, the relative potential Psi there (0 at r_max), and f(E) as a function.
    """
    r = np.concatenate([[0], np.geomspace(1e-4, 1, 3000) * sphere.r_max])
    mass = sphere.enclosed_mass(r) + sum(o.enclosed_mass(r) for o in others)
    pull = np.divide(mass, r**2, out=np.zeros_like(r), where=r > 0)
    psi = -cumulative_trapezoid(pull[::-1], r[::-1], initial=0)[::-1]
    # d rho / d Psi, then f = 1 / (sqrt 8 pi^2) d/dE of the integral of it / sqrt(E - Psi)
    order = np.argsort(psi)
    p, density = psi[order], sphere.density(r)[order]
    keep = np.concatenate([[True], np.diff(p) > 1e-12 * p[-1]])
    p, density = p[keep], density[keep]
    slope = PchipInterpolator(p, density).derivative()
    energy = p[-1] * np.linspace(0, 1, 800) ** 1.5
    x, w = np.polynomial.legendre.leggauss(200)
    u, w = (x + 1) / 2, w / 2
    # Psi = E (1 - u^2) removes the singularity
    inner = np.array([2 * np.sqrt(e) * np.sum(w * slope(e * (1 - u * u))) for e in energy])
    f = PchipInterpolator(energy, inner).derivative()(energy) / (np.sqrt(8) * np.pi**2)
    if f.min() < -0.02 * np.median(f[f > 0]):
        bad = energy[f < 0].max() / energy[-1]
        if bad > 0.3:
            raise ValueError("no isotropic equilibrium: f(E) < 0 (try a less massive disc)")
    return r, psi, lambda e: np.interp(e, energy, np.maximum(f, 0))


def sphere_particles(sphere, n, others=(), seed=1):
    """`n` particles of a Sphere in equilibrium in the total potential, as Particles3D."""
    rng = np.random.default_rng(seed)
    table, psi, f = distribution_function(sphere, others)
    enclosed = sphere.enclosed_mass(table)
    fraction = (rng.permutation(n) + rng.uniform(size=n)) / n
    keep = np.concatenate([[True], np.diff(enclosed) > 0])
    r = np.interp(fraction * enclosed[-1], enclosed[keep], table[keep])
    depth = np.interp(r, table, psi)
    # speeds: table of the cumulative v^2 f(Psi - v^2 / 2) for a set of depths
    x = np.linspace(0, 1, 400)
    depths = psi[0] * np.linspace(1e-6, 1, 600) ** 1.5
    weight = x**2 * f(depths[:, None] * (1 - x**2))
    cumulative = cumulative_trapezoid(weight, x, axis=1, initial=0)
    cumulative /= np.maximum(cumulative[:, -1:], 1e-300)
    row = np.clip(np.searchsorted(depths, depth) - 1, 0, len(depths) - 2)
    q, share = rng.uniform(size=n), (depth - depths[row]) / (depths[row + 1] - depths[row])
    row = row + (rng.uniform(size=n) < share)
    speed = np.empty(n)
    order = np.argsort(row)
    for k, members in enumerate(np.split(order, np.searchsorted(row[order], np.arange(1, len(depths))))):
        speed[members] = np.interp(q[members], cumulative[k], x)
    speed *= np.sqrt(2 * depth)
    return Particles3D(r * _directions(n, rng), speed * _directions(n, rng), sphere.total_mass / n)


def disc_field(disc, grid: CylinderGrid, others=()):
    """Axisymmetric force of the disc and the spheres: a_R and a_z on (ring, plane)."""
    own = grid
    if 0 not in grid.harmonics:
        raise ValueError("the grid needs harmonic 0, the axisymmetric part of the disc")
    if tuple(grid.harmonics) != (0,):
        own = CylinderGrid(grid.n_r, 32, grid.n_z, grid.unit, grid.dz, grid.softening, [0], grid.kernel)
        own.alpha = grid.alpha
        own.radii = grid.radii
        own._green = grid._green[:, list(grid.harmonics).index(0)][:, None] * 32 / grid.n_phi
    # mass of a ring: that between the middles of its neighbours
    middle = np.append(0, (own.radii[1:] + own.radii[:-1]) / 2)
    rings = np.diff(disc.enclosed_mass(np.append(middle, 2 * own.radii[-1] - middle[-1])))
    z = own.planes
    walls = np.tanh(np.append(z - own.dz / 2, z[-1] + own.dz / 2) / disc.height) / 2
    planes = np.diff(walls) / (walls[-1] - walls[0])
    mass = rings[:, None, None] * planes / own.n_phi * np.ones((1, own.n_phi, 1))
    field = own.acceleration(mass)[:, 0]
    a_r, a_z = field[..., 0].astype(float), field[..., 2].astype(float)
    r3 = np.sqrt(own.radii[:, None] ** 2 + z**2)
    for sphere in others:
        pull = sphere.radial_force(r3) / np.maximum(r3, 1e-9)
        a_r += pull * own.radii[:, None]
        a_z += pull * z
    return a_r, a_z


def disc_particles(disc, n, grid, others=(), Q=1.3, seed=1):
    """`n` particles of an ExponentialDisc close to equilibrium, as Particles3D.

    Moments come from the Jeans equations in the field of the grid, so the
    softening is accounted for. `Q` is Toomre's parameter wherever the epicyclic
    approximation holds; near the centre the dispersion is limited.
    """
    rng = np.random.default_rng(seed)
    a_r, a_z = disc_field(disc, grid, others)
    radii, z = grid.radii, grid.planes
    # vertical dispersion, from the weight of the column above each point
    density = np.cosh(np.minimum(np.abs(z) / disc.height, 300)) ** -2.0
    weight = density * np.abs(a_z)
    middle = grid.n_z // 2
    above = weight[:, middle:]
    column = cumulative_trapezoid(above[:, ::-1], dx=grid.dz, axis=1, initial=0)[:, ::-1]
    sigma_z = np.sqrt(column / density[middle:])

    r = np.linspace(0.02 * disc.scale, min(disc.r_max, 0.98 * grid.edge), 800)
    # force in the plane, averaged over the thickness of the disc
    mean_force = CubicSpline(radii, (a_r * density).sum(axis=1) / density.sum())(r)
    omega2 = np.maximum(-mean_force / r, 1e-12)
    kappa = np.sqrt(np.maximum(4 * omega2 + r * np.gradient(omega2, r), omega2))
    omega, v_circ = np.sqrt(omega2), r * np.sqrt(omega2)
    surface = disc.surface_density(r)
    sigma_r = np.minimum(Q * 3.36 * surface / kappa, 0.45 * v_circ.max())
    ratio2 = (kappa / (2 * omega)) ** 2
    slope = -1 / disc.scale + np.gradient(np.log(sigma_r**2), r)
    mean = np.sqrt(np.maximum(v_circ**2 + sigma_r**2 * (1 - ratio2 + r * slope), 0))

    fraction = (rng.permutation(n) + rng.uniform(size=n)) / n
    table = np.linspace(0, disc.r_max, 4000)
    R = np.interp(fraction * disc.mass, disc.enclosed_mass(table), table)
    limit = np.tanh(0.95 * grid.half_height / disc.height)
    height = disc.height * np.arctanh(rng.uniform(-limit, limit, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    look = lambda column: np.interp(R, r, column)
    v_r = look(sigma_r) * rng.standard_normal(n)
    v_phi = look(mean) + look(sigma_r * np.sqrt(ratio2)) * rng.standard_normal(n)
    i = np.clip(np.searchsorted(radii, R) - 1, 0, grid.n_r - 2)
    s = np.maximum(np.abs(height) - z[middle], 0) / grid.dz  # z[middle] is dz / 2 if n_z is even
    k = np.minimum(s.astype(int), sigma_z.shape[1] - 2)
    f = np.minimum((R - radii[i]) / (radii[i + 1] - radii[i]), 1)
    g = s - k
    v_z = ((1 - f) * ((1 - g) * sigma_z[i, k] + g * sigma_z[i, k + 1])
           + f * ((1 - g) * sigma_z[i + 1, k] + g * sigma_z[i + 1, k + 1])) * rng.standard_normal(n)
    # beyond the grid, sigma_z^2 follows the surface density
    v_z *= np.sqrt(disc.surface_density(R) / disc.surface_density(np.minimum(R, grid.edge)))
    cos, sin = np.cos(phi), np.sin(phi)
    pos = np.stack([R * cos, R * sin, height])
    vel = np.stack([v_r * cos - v_phi * sin, v_r * sin + v_phi * cos, v_z])
    return Particles3D(pos, vel, disc.mass / n)
