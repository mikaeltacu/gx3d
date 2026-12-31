"""The warm isochrone disc of Kalnajs: distribution function, particles, linear modes.

The distribution function is that of Kalnajs (1976, ApJ 205, 751) with index 12
and his rule for retrograde stars, the one GALAXY uses for its warm-disc test.
Units: G = mass = scale = 1. Orbits are labelled by the radial action J and the
angular momentum L; every orbital quantity of the isochrone is analytic in them.
"""

import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import CubicSpline
from scipy.special import eval_genlaguerre, gammaln, jv
from scipy.stats import qmc

from .models import Isochrone
from .particles import _rings

INDEX = 12


def _nodes(n, start, stop):
    x, w = legendre.leggauss(n)
    return start + (stop - start) * (x + 1) / 2, w * (stop - start) / 2


def _tabulate_g():
    """The factor g(x) of the distribution function, equation (27) of Kalnajs."""
    m = INDEX

    def source(y):
        r = 2 * y / (1 - y * y)
        return (r / 2) ** m * _surface_density(r)

    eta, weight = _nodes(80, 0, 1)
    curvature = legendre.legval(eta, legendre.legder(np.eye(m)[m - 1], 2))
    x = np.concatenate([np.linspace(1e-3, 0.97, 1500), 1 - np.geomspace(0.0299, 1e-3, 300)])
    h = 1e-4 * np.minimum(x, 1 - x)
    slope = (source(x + h) - source(x - h)) / (2 * h)
    g = (source(x[:, None] * eta) * curvature) @ weight + x * slope - m * (m - 1) / 2 * source(x)
    g *= (2 / x) ** m / np.pi
    return CubicSpline(np.append(0, x), np.log(np.append(m / (3 * np.pi**2), g)))


def _surface_density(r):
    series = (1 / 3 - 0.3 * r**2 + 0.267857 * r**4) / (2 * np.pi)
    return np.where(r < 0.03, series, Isochrone().surface_density(np.maximum(r, 0.03)))


_log_g = _tabulate_g()


def energy(J, L):
    a = np.abs(L)
    return -0.5 / (J + a / 2 + np.sqrt(a * a / 4 + 1)) ** 2


def radial_action(E, L):
    a = np.abs(L)
    return np.maximum(1 / np.sqrt(-2 * E) - a / 2 - np.sqrt(a * a / 4 + 1), 0)


def distribution(J, L):
    """Phase-space density of the disc, for both signs of L."""
    a, e = np.abs(L), -energy(J, L)
    retrograde = 0.5 * (J + a + 1) ** (2.0 - 2 * INDEX) * np.exp(_log_g(0.0))
    x = np.minimum(a * np.sqrt(2 * e), 0.999)
    direct = (2 * e) ** (INDEX - 1) * np.exp(_log_g(x)) - retrograde
    return np.where(np.asarray(L) > 0, direct, retrograde)


def warm_disc(n, copies=2, symmetry=2, r_max=4.0, seed=1):
    """Particles of the isochrone disc, with a quiet start. Returns `Particles`.

    Orbits come from a low-discrepancy (Sobol) sequence in the actions and the
    radial phase, so their density follows the distribution function far more
    closely than random draws do. Orbits that go beyond `r_max` are left out.
    `n // copies` orbits are drawn, a power of two works best.
    """
    model, orbits = Isochrone(), n // copies
    speed = float(model.circular_speed(r_max))
    L_max, floor = r_max * speed, float(model.potential(r_max))
    edges = np.linspace(-L_max, L_max, 1201)
    L = (edges[1:] + edges[:-1]) / 2
    J_max = lambda L: radial_action(floor + L**2 / (2 * r_max**2), L)
    # J = J_max u^2 crowds the table towards circular orbits
    u = np.linspace(0, 1, 801)
    density = distribution(J_max(L)[:, None] * u**2, L[:, None]) * 2 * u * J_max(L)[:, None]
    within = np.cumsum((density[:, 1:] + density[:, :-1]) / 2, axis=1) * u[1]
    within = np.pad(within, ((0, 0), (1, 0)))
    total = np.append(0, np.cumsum(within[:, -1]))
    mass = 4 * np.pi**2 * total[-1] * (edges[1] - edges[0])

    q = qmc.Sobol(3, seed=seed).random(orbits)
    l = np.interp(q[:, 0], total / total[-1], edges)
    column = np.clip(np.searchsorted(edges, l) - 1, 0, len(L) - 1)
    j = np.empty(orbits)
    order = np.argsort(column)
    for k, members in enumerate(np.split(order, np.searchsorted(column[order], np.arange(1, len(L))))):
        j[members] = np.interp(q[members, 1], within[k] / within[k, -1], u)
    j = J_max(l) * j**2

    E, size, ecc = _shape(j, l)
    theta = 2 * np.pi * q[:, 2]
    tilt = ecc * size / (size + 1)
    eta = theta.copy()
    for _ in range(30):  # Kepler's equation
        eta -= (eta - tilt * np.sin(eta) - theta) / (1 - tilt * np.cos(eta))
    s = 1 + size * (1 - ecc * np.cos(eta))  # sqrt(1 + r^2)
    r = np.sqrt(s * s - 1 + 1e-12)
    v_phi = l / r
    v_r = np.sqrt(np.maximum(2 * (E + 1 / (1 + s)) - v_phi**2, 0)) * np.sign(np.sin(eta))
    return _rings(r, v_r, v_phi, mass, copies, symmetry, np.random.default_rng(seed))


def _shape(J, L):
    """Energy, size and eccentricity of an orbit (Binney & Tremaine, section 3.5.2)."""
    E = energy(J, L)
    size = -0.5 / E - 1
    ecc2 = 1 - L * L * (1 + 1 / np.maximum(size, 1e-12)) / np.maximum(size, 1e-12)
    return E, size, np.sqrt(np.clip(ecc2, 1e-14, 1))


class LinearModes:
    """Exact growing modes of the infinite disc, in linear theory.

    Matrix method of Kalnajs (1977). The perturbed density is expanded in
    r^m L_n^m(r^2 / s^2) exp(-r^2 / 2 s^2), whose Hankel transforms are known, so
    that Plummer softening is a factor exp(-k softening) and zero softening costs
    no more. Only the self-gravity of the perturbation is softened, as in
    simulations with a rigid axisymmetric field.
    """

    def __init__(self, softening=0.0, m=2, functions=24, scale=0.55, resonances=10):
        self.m, self.softening = m, softening
        k, dk = _nodes(400, 0, 1.35 * np.sqrt(4 * functions + 2 * m + 20) / scale)
        n = np.arange(functions)[:, None]
        x = k * scale
        norm = np.exp((np.log(2) + gammaln(n + 1) - gammaln(n + m + 1) - x * x) / 2)
        transform = (-1.0) ** n * scale**2 * norm * x**m * eval_genlaguerre(n, m, x * x)
        damped = transform * np.exp(-k * softening) * dk
        self._overlap = -(2 * np.pi) ** 2 * damped @ transform.T
        self._r = np.linspace(0, 12, 2401)
        self._potentials = -2 * np.pi * damped @ jv(m, np.outer(k, self._r))
        self._project_on_orbits(resonances)

    def _project_on_orbits(self, resonances, n_J=60, n_L=70, n_eta=200, L_max=6.0):
        m = self.m
        t, dt = _nodes(n_L, 0, 1)
        u, du = _nodes(n_J, 0, 1)
        L = np.repeat(L_max * t**2, n_J)
        J = 1.8 * (1 + L) * np.tile(u**2, n_L)
        area = np.repeat(2 * L_max * t * dt, n_J) * 1.8 * (1 + L) * np.tile(2 * u * du, n_L)
        E, size, ecc = _shape(J, L)
        eta = (np.arange(n_eta) + 0.5) * np.pi / n_eta
        r = np.sqrt((1 + size[:, None] * (1 - ecc[:, None] * np.cos(eta))) ** 2 - 1)
        tilt = (ecc * size / (size + 1))[:, None]
        theta = eta - tilt * np.sin(eta)
        weight = (1 - tilt * np.cos(eta)) / n_eta
        slow = L / np.sqrt(L * L + 4)
        ratio = (1 + slow) / 2  # Omega_phi / Omega_r
        half = np.tan(eta / 2)
        outer = np.sqrt((1 + ecc + 2 / size) / (1 - ecc + 2 / size))
        # azimuth of the star minus its angle variable
        offset = (np.arctan(np.sqrt((1 + ecc) / (1 - ecc))[:, None] * half) - ratio[:, None] * theta
                  + slow[:, None] * np.arctan(outer[:, None] * half))
        radial_frequency = (-2 * E) ** 1.5
        at_r = CubicSpline(self._r, self._potentials.T)(np.minimum(r, self._r[-1])).astype(np.float32)
        h_J, h_L = 1e-4 * (J + 1e-3), 1e-4 * (L + 1e-3)
        self._terms = []
        for sign in (1, -1):
            f = lambda J, L: distribution(J, sign * L)
            f_J = (f(J + h_J, L) - f(J - h_J, L)) / (2 * h_J)
            f_L = (f(J, L + h_L) - f(J, L - h_L)) / (2 * h_L)
            for l in range(-resonances, resonances + 1):
                wave = (np.cos(m * sign * offset - l * theta) * weight).astype(np.float32)
                shape = np.einsum("oe,oen->on", wave, at_r).astype(float)
                frequency = (l + m * sign * ratio) * radial_frequency
                self._terms.append((frequency, area * (l * f_J + m * sign * f_L), shape))

    def _response(self, omega):
        total = sum((shape * (slope / (frequency - omega))[:, None]).T @ shape
                    for frequency, slope, shape in self._terms)
        return np.linalg.solve(self._overlap, (2 * np.pi) ** 2 * total)

    def _mismatch(self, omega):
        values = np.linalg.eigvals(self._response(omega))
        return values[np.argmin(np.abs(values - 1))] - 1

    def solve(self, guess=0.59 + 0.21j):
        """The frequency omega = m Omega_p + i gamma of the mode nearest to `guess`."""
        a, b = guess, 1.01 * guess
        fa, fb = self._mismatch(a), self._mismatch(b)
        for _ in range(40):
            a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
            fb = self._mismatch(b) if abs(b) < 100 else np.inf  # lost
            if not np.isfinite(fb):
                break
            if abs(b - a) < 1e-8:
                break
        if not abs(fb) < 1e-6 or b.imag <= 0:
            raise ValueError(f"no growing mode found near {guess}")
        return complex(b)

    def potential(self, omega):
        """Radii, and the complex radial shape of the mode's potential (peak 1)."""
        values, vectors = np.linalg.eig(self._response(omega))
        shape = vectors[:, np.argmin(np.abs(values - 1))] @ self._potentials
        return self._r, shape / np.abs(shape).max()

    def excite(self, particles, omega, amplitude=1e-5):
        """Kick the velocities by the gradient of the mode's potential.

        The mode then leads from the start and grows far above particle noise.
        """
        shape = CubicSpline(*self.potential(omega))
        r, m = np.maximum(particles.radius, 1e-6), self.m
        cos, sin = particles.x / r, particles.y / r
        wave = (cos + 1j * sin) ** m
        d_r = (shape(r, 1) * wave).real
        d_phi = (1j * m * shape(r) * wave).real / r
        particles.vx = particles.vx - amplitude * (d_r * cos - d_phi * sin)
        particles.vy = particles.vy - amplitude * (d_r * sin + d_phi * cos)
        return particles
