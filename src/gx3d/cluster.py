"""Star clusters with encounters: every star attracts every other one directly.

Grids smooth out the pull of single stars. In a globular cluster that pull drives
the evolution (core collapse, mass segregation, escape), so it is summed here
without a grid. The integrator is the fourth-order Hermite scheme with individual
time steps in powers of two (Makino & Aarseth 1992). The cost grows as N^2: up to
some tens of thousands of stars, more with a good graphics card.
"""

import math
import time

import numba
import numpy as np
from numba import njit, prange

from . import gpu

_OPTIONS = dict(fastmath=True, error_model="numpy", cache=True)
SMALL = 300_000  # below this number of pairs, threads cost more than they bring


@njit(**_OPTIONS)
def _pull(i, x, y, z, u, v, w, mass, eps2, out):
    """Acceleration, its time derivative, and the potential at star i."""
    ax = ay = az = jx = jy = jz = phi = 0.0
    xi, yi, zi, ui, vi, wi = x[i], y[i], z[i], u[i], v[i], w[i]
    for k in range(len(x)):
        dx, dy, dz = x[k] - xi, y[k] - yi, z[k] - zi
        du, dv, dw = u[k] - ui, v[k] - vi, w[k] - wi
        r2 = dx * dx + dy * dy + dz * dz + eps2
        inverse = 1 / r2 if k != i else 0.0
        pot = mass[k] * math.sqrt(inverse)
        q = pot * inverse
        s = 3 * (dx * du + dy * dv + dz * dw) * inverse
        phi -= pot
        ax += q * dx
        ay += q * dy
        az += q * dz
        jx += q * (du - s * dx)
        jy += q * (dv - s * dy)
        jz += q * (dw - s * dz)
    out[0], out[1], out[2], out[3], out[4], out[5], out[6] = ax, ay, az, jx, jy, jz, phi


@njit(parallel=True, **_OPTIONS)
def _pull_threads(active, x, y, z, u, v, w, mass, eps2, out):
    for n in prange(len(active)):
        _pull(active[n], x, y, z, u, v, w, mass, eps2, out[n])


@njit(**_OPTIONS)
def _pull_serial(active, x, y, z, u, v, w, mass, eps2, out):
    for n in range(len(active)):
        _pull(active[n], x, y, z, u, v, w, mass, eps2, out[n])


@njit(cache=True)
def _due(t, dt, active):
    """Next time at which stars are due, and who they are."""
    soonest = np.inf
    for i in range(len(t)):
        soonest = min(soonest, t[i] + dt[i])
    n = 0
    for i in range(len(t)):
        if t[i] + dt[i] == soonest:
            active[n] = i
            n += 1
    return soonest, n


@njit(**_OPTIONS)
def _predict(now, t, pos, vel, acc, jerk, p, q):
    for i in range(len(t)):
        h = now - t[i]
        for c in range(3):
            p[c, i] = pos[c, i] + h * (vel[c, i] + h * (acc[c, i] / 2 + h * jerk[c, i] / 6))
            q[c, i] = vel[c, i] + h * (acc[c, i] + h * jerk[c, i] / 2)


@njit(cache=True, error_model="numpy")
def _correct(now, active, new, t, dt, pos, vel, acc, jerk, phi, eta, longest, total):
    for n in range(len(active)):
        i = active[n]
        h = dt[i]
        a2 = j2 = s2 = c2 = 0.0
        for c in range(3):
            a0, a1, j0, j1 = acc[c, i], new[n, c], jerk[c, i], new[n, 3 + c]
            v0 = vel[c, i]
            v1 = v0 + h * (a0 + a1) / 2 + h * h * (j0 - j1) / 12
            pos[c, i] += h * (v0 + v1) / 2 + h * h * (a0 - a1) / 12
            vel[c, i], acc[c, i], jerk[c, i] = v1, a1, j1
            crackle = (12 * (a0 - a1) + 6 * h * (j0 + j1)) / h**3
            snap = (-6 * (a0 - a1) - h * (4 * j0 + 2 * j1)) / h**2 + h * crackle
            a2 += a1 * a1
            j2 += j1 * j1
            s2 += snap * snap
            c2 += crackle * crackle
        phi[i] = new[n, 6]
        t[i] = now
        least = phi[i] ** 2 / total  # size of the pulls on this star, even if they cancel out
        if a2 < (1e-12 * least) ** 2:  # what is left is rounding, useless as a scale
            a2 = least**2
        slow, fast = math.sqrt(a2 * s2) + j2, math.sqrt(j2 * c2) + s2
        wanted = math.sqrt(eta * slow / fast) if fast > 0 else 2 * h
        if wanted < h:
            while h > wanted:
                h /= 2
        elif wanted > 2 * h and 2 * h <= longest and now % (2 * h) == 0:
            h *= 2
        dt[i] = h


@njit(cache=True)
def _run(until, t, dt, pos, vel, mass, acc, jerk, phi, eps2, eta, longest, several, large, due, p, q):
    """Advance everyone to `until`; returns the number of pairs computed.

    Stops early at a block of more than `large` pairs, left to the graphics card:
    also returns its time and its number of stars, listed in `due`, or 0.
    """
    n_stars, total = len(t), mass.sum()
    new, pairs = np.empty((n_stars, 7)), 0
    while True:
        now, n = _due(t, dt, due)
        if now > until:
            return pairs, now, 0
        active = due[:n]
        _predict(now, t, pos, vel, acc, jerk, p, q)
        pull = n * n_stars
        if pull > large:
            return pairs, now, n
        if several and pull > SMALL:
            _pull_threads(active, p[0], p[1], p[2], q[0], q[1], q[2], mass, eps2, new)
        else:
            _pull_serial(active, p[0], p[1], p[2], q[0], q[1], q[2], mass, eps2, new)
        _correct(now, active, new, t, dt, pos, vel, acc, jerk, phi, eta, longest, total)
        pairs += pull


class Cluster:
    """Evolve stars by direct summation.

    Parameters
    ----------
    pos, vel : arrays of shape (3, n). mass : one value, or one per star.
    softening : short length that keeps close pairs from stopping the run. It must
        be much smaller than the distance between stars in the core.
    accuracy : time step parameter eta; the energy error falls as eta^2 or faster.
    longest : longest time step, a power of two.
    device : "cpu", "gpu", or "auto" for the graphics card if there is one. The card
        gets the blocks of stars that are large enough for it to be faster.
    """

    def __init__(self, pos, vel, mass, softening=1e-3, accuracy=0.01, longest=1 / 16, threads=None,
                 device="auto"):
        self.pos, self.vel = np.array(pos, float, order="C"), np.array(vel, float, order="C")
        n = self.pos.shape[1]
        self.mass = np.broadcast_to(np.asarray(mass, float), n).copy()
        self.softening, self.accuracy, self.longest = softening, accuracy, longest
        most = numba.config.NUMBA_NUM_THREADS
        self.threads = min(threads or most, most)
        self.time, self.pairs = 0.0, 0
        numba.set_num_threads(self.threads)
        new = np.empty((n, 7))
        _pull_threads(np.arange(n), *self.pos, *self.vel, self.mass, softening**2, new)
        self._acc, self._jerk = new[:, :3].T.copy(), new[:, 3:6].T.copy()
        self.potential = new[:, 6].copy()
        self._t, self._dt = np.zeros(n), self._first_steps()
        self.device, self._card, self.large = gpu.pick(device, False, n, 2000), None, 2**62
        if self.device == "gpu":
            self._card = gpu.StarsOnCard(self.mass, softening)
            self.large = self._fair_share()

    def _first_steps(self):
        """Powers of two below 0.1 sqrt(accuracy) times the shortest time scale of each star."""
        # pulls may cancel out at a star: phi^2 / M is the least they add up to in size
        pull = np.maximum(np.sqrt((self._acc**2).sum(axis=0)), self.potential**2 / self.mass.sum())
        change = np.sqrt((self._jerk**2).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            # time for the pull to change; time to fall, for stars at rest
            shortest = np.minimum(pull / change, np.sqrt(-self.potential) / pull)
        first = 0.1 * self.accuracy**0.5 * np.where(pull > 0, shortest, np.inf)
        return np.minimum(self.longest, 2.0 ** np.floor(np.log2(first)))

    def _fair_share(self):
        """Number of pairs above which the card is faster than the processor."""
        n, eps2 = len(self), self.softening**2
        out, times = np.empty((n, 7)), {}
        for stars in (min(64, n), min(4096, n)):
            active = np.arange(stars)
            sums = (lambda: _pull_threads(active, *self.pos, *self.vel, self.mass, eps2, out),
                    lambda: self._card.pull(active, self.pos, self.vel))
            for side, work in enumerate(sums):
                work()
                spent = []
                for _ in range(3):
                    clock = time.perf_counter()
                    work()
                    spent.append(time.perf_counter() - clock)
                times[side, stars] = min(spent)
        few, many = min(64, n), min(4096, n)
        if times[1, many] >= times[0, many]:
            return 2**62
        if times[1, few] < times[0, few] or few == many:
            return few * n
        gain = [times[0, k] - times[1, k] for k in (few, many)]  # taken as linear in the size
        return int(n * (few - gain[0] * (many - few) / (gain[1] - gain[0])))

    def __len__(self):
        return len(self.mass)

    def run(self, until, every=None, callback=None):
        """Advance to `until`, a multiple of `longest`, calling callback(self) at intervals."""
        every = every or until - self.time
        for name, value in (("until", until), ("every", every)):
            if value % self.longest:
                raise ValueError(f"{name} must be a multiple of the longest step, {self.longest}")
        if callback:
            callback(self)
        while self.time < until:
            self._advance(min(self.time + every, until))
            if callback:
                callback(self)
        return self

    def _advance(self, until):
        numba.set_num_threads(self.threads)
        n = len(self)
        due, p, q = np.empty(n, np.int64), np.empty((3, n)), np.empty((3, n))
        while True:
            pairs, now, stars = _run(until, self._t, self._dt, self.pos, self.vel, self.mass, self._acc,
                                     self._jerk, self.potential, self.softening**2, self.accuracy,
                                     self.longest, self.threads > 1, self.large, due, p, q)
            self.pairs += pairs + stars * n
            if stars == 0:
                break
            active = due[:stars]
            _correct(now, active, self._card.pull(active, p, q), self._t, self._dt, self.pos, self.vel,
                     self._acc, self._jerk, self.potential, self.accuracy, self.longest, self.mass.sum())
        self.time = until  # every step is a fraction of `longest`: all stars are at this time

    def energy(self):
        kinetic = 0.5 * np.sum(self.mass * (self.vel**2).sum(axis=0))
        return kinetic + 0.5 * np.sum(self.mass * self.potential)

    def centre(self):
        """Density centre: mean position weighted by the local density (Casertano & Hut 1985)."""
        from scipy.spatial import cKDTree
        distance, near = cKDTree(self.pos.T).query(self.pos.T, 7)
        density = self.mass[near[:, 1:-1]].sum(axis=1) / distance[:, -1] ** 3
        return (self.pos * density).sum(axis=1) / density.sum()

    def lagrangian_radii(self, fractions=(0.01, 0.1, 0.5, 0.9), stars=None):
        """Radii that hold these fractions of the mass, for all or some of the stars."""
        chosen = slice(None) if stars is None else stars
        r = np.sqrt(((self.pos - self.centre()[:, None]) ** 2).sum(axis=0))[chosen]
        order = np.argsort(r)
        held = np.cumsum(self.mass[chosen][order])
        return np.interp(np.asarray(fractions) * held[-1], held, r[order])
