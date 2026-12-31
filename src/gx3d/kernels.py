"""Particle loops, compiled by Numba.

This is the only performance-critical file. Particles are processed in blocks
that fit in cache: a first loop finds the grid cell of each particle and is
vectorised by the compiler, others read the field, move the particle and add
its mass to the grid. Memory is thus read once per step. The grid position of
each particle (`ring`, `spoke`) is kept from one step to the next, since the
cell that receives its mass is also the one where it reads the field. Each
thread fills its own mass grid; the grids are summed at the end.

Arrays may be float32 (fast) or float64 (`exact=True`, for checks).
"""

import math

import numpy as np
from numba import njit, prange

BLOCK = 512
_OPTIONS = dict(fastmath=True, error_model="numpy", cache=True)


@njit(inline="always", **_OPTIONS)
def _log(x):
    """Natural log of a positive float32; relative error of about 1e-7."""
    bits = np.float32(x).view(np.int32)
    shifted = bits - np.int32(0x3F3504F3)            # puts the mantissa in [0.707, 1.414)
    exponent = shifted >> np.int32(23)
    mantissa = np.int32(bits - (exponent << np.int32(23))).view(np.float32)
    s = (mantissa - np.float32(1)) / (mantissa + np.float32(1))
    z = s * s
    series = np.float32(2) + z * (np.float32(0.6666667) + z * (
        np.float32(0.4) + z * (np.float32(0.28571429) + z * np.float32(0.22222222))))
    return s * series + np.float32(exponent) * np.float32(0.6931471805599453)


@njit(inline="always", **_OPTIONS)
def _turn(y, x):
    """Angle of (x, y) as a fraction of a turn in [0, 1], in float32."""
    ax, ay = abs(x), abs(y)
    big, small = max(ax, ay), min(ax, ay)
    t = small / (big + np.float32(1e-30))
    z = t * t
    # minimax polynomial for atan(t) / t on [0, 1], error 1e-7
    p = np.float32(0.0028662257)
    p = p * z - np.float32(0.0161657367)
    p = p * z + np.float32(0.0429096138)
    p = p * z - np.float32(0.0752896400)
    p = p * z + np.float32(0.1065626393)
    p = p * z - np.float32(0.1420889944)
    p = p * z + np.float32(0.1999355085)
    p = p * z - np.float32(0.3333314528)
    a = (t + t * z * p) * np.float32(0.15915494309189535)
    a = np.float32(0.25) - a if ay > ax else a
    a = np.float32(0.5) - a if x < np.float32(0) else a
    return np.float32(1) - a if y < np.float32(0) else a


@njit(inline="always", **_OPTIONS)
def _locate(x, y, ring, spoke, unit, alpha, n_phi, exact, u, s):
    """Fractional ring and spoke number of each particle of a block.

    The local arrays `u` and `s` cannot overlap the others: without them the
    compiler does not vectorise the loop.
    """
    n = len(x)
    if exact:
        for k in range(n):
            u[k] = math.log1p(math.sqrt(x[k] * x[k] + y[k] * y[k]) / unit) / alpha
            angle = math.atan2(y[k], x[k]) / (2 * math.pi)
            s[k] = (angle + 1 if angle < 0 else angle) * n_phi
    else:
        inverse, scale, turns = np.float32(1 / unit), np.float32(1 / alpha), np.float32(n_phi)
        for k in range(n):
            r = np.sqrt(x[k] * x[k] + y[k] * y[k]) * inverse
            u[k] = _log(np.float32(1) + r) * scale
            s[k] = _turn(y[k], x[k]) * turns
    for k in range(n):
        ring[k] = u[k]
        spoke[k] = s[k]


@njit(inline="always", **_OPTIONS)
def _deposit(ring, spoke, start, n, last, n_sector, grid):
    for k in range(start, start + n):
        u = ring[k]
        if u < last:
            i = int(u)
            j = int(spoke[k])
            du, dt = u - i, spoke[k] - j
            j %= n_sector
            grid[i, j] += (1 - du) * (1 - dt)
            grid[i, j + 1] += (1 - du) * dt
            grid[i + 1, j] += du * (1 - dt)
            grid[i + 1, j + 1] += du * dt


@njit(parallel=True, **_OPTIONS)
def _fold(partial):
    """Sum the grids of all threads and wrap the extra spoke onto the first."""
    n_threads, n_r, width = partial.shape
    total = np.zeros((n_r, width - 1))
    for i in prange(n_r):
        for t in range(n_threads):
            for j in range(width - 1):
                total[i, j] += partial[t, i, j]
            total[i, 0] += partial[t, i, width - 1]
    return total


@njit(**_OPTIONS)
def _deposit_range(first, end, x, y, ring, spoke, unit, alpha, n_r, n_phi, n_sector,
                   exact, grid):
    u, s = np.empty(BLOCK, x.dtype), np.empty(BLOCK, x.dtype)
    for start in range(first, end, BLOCK):
        n = min(BLOCK, end - start)
        b = slice(start, start + n)
        _locate(x[b], y[b], ring[b], spoke[b], unit, alpha, n_phi, exact, u, s)
        _deposit(ring, spoke, start, n, n_r - 1, n_sector, grid)


@njit(**_OPTIONS)
def _kick_drift(x, y, vx, vy, ring, spoke, start, n, dt, field, rigid, per_ring, far_mass,
                softening, last, n_phi):
    one = np.float32(1)
    end = len(rigid) - 2
    for p in range(start, start + n):
        u = ring[p]
        f = u * np.float32(per_ring)
        q = min(int(f), end)
        pull = rigid[q] + min(f - np.float32(q), one) * (rigid[q + 1] - rigid[q])
        if u < last:
            i, j = int(u), min(int(spoke[p]), n_phi - 1)
            du, dp = u - np.float32(i), spoke[p] - np.float32(j)
            w00, w01 = (one - du) * (one - dp), (one - du) * dp
            w10, w11 = du * (one - dp), du * dp
            ax = (w00 * field[i, j, 0] + w01 * field[i, j + 1, 0]
                  + w10 * field[i + 1, j, 0] + w11 * field[i + 1, j + 1, 0] + pull * x[p])
            ay = (w00 * field[i, j, 1] + w01 * field[i, j + 1, 1]
                  + w10 * field[i + 1, j, 1] + w11 * field[i + 1, j + 1, 1] + pull * y[p])
        else:
            # beyond the grid, the disc attracts as a point mass
            r2 = x[p] * x[p] + y[p] * y[p] + softening * softening
            pull -= far_mass / (r2 * np.sqrt(r2))
            ax, ay = pull * x[p], pull * y[p]
        vx[p] += dt * ax
        vy[p] += dt * ay
        x[p] += dt * vx[p]
        y[p] += dt * vy[p]


@njit(**_OPTIONS)
def _advance_range(first, end, x, y, vx, vy, ring, spoke, dt, field, rigid, per_ring,
                   far_mass, softening, unit, alpha, n_r, n_phi, n_sector, exact, grid):
    u, s = np.empty(BLOCK, x.dtype), np.empty(BLOCK, x.dtype)
    for start in range(first, end, BLOCK):
        n = min(BLOCK, end - start)
        _kick_drift(x, y, vx, vy, ring, spoke, start, n, dt, field, rigid, per_ring,
                    far_mass, softening, n_r - 1, n_phi)
        b = slice(start, start + n)
        _locate(x[b], y[b], ring[b], spoke[b], unit, alpha, n_phi, exact, u, s)
        _deposit(ring, spoke, start, n, n_r - 1, n_sector, grid)


@njit(parallel=True, **_OPTIONS)
def deposit(x, y, ring, spoke, unit, alpha, n_r, n_phi, n_sector, exact, n_threads):
    """Set `ring` and `spoke`; return the cloud-in-cell particle counts."""
    partial = np.zeros((n_threads, n_r, n_sector + 1))
    size = len(x)
    for t in prange(n_threads):
        _deposit_range(size * t // n_threads, size * (t + 1) // n_threads, x, y, ring, spoke,
                       unit, alpha, n_r, n_phi, n_sector, exact, partial[t])
    return _fold(partial)


@njit(parallel=True, **_OPTIONS)
def advance(x, y, vx, vy, ring, spoke, dt, field, rigid, per_ring, far_mass, softening,
            unit, alpha, n_r, n_phi, n_sector, exact, n_threads):
    """Kick, drift, and return the new particle counts on the grid.

    `field` is the acceleration on the grid. `rigid[k]` tabulates a_R / R of
    the rigid components, `per_ring` points per grid ring, well beyond the grid.
    `far_mass` is the mass that attracts particles outside the grid.
    """
    partial = np.zeros((n_threads, n_r, n_sector + 1))
    size = len(x)
    for t in prange(n_threads):
        _advance_range(size * t // n_threads, size * (t + 1) // n_threads, x, y, vx, vy,
                       ring, spoke, dt, field, rigid, per_ring, far_mass, softening, unit,
                       alpha, n_r, n_phi, n_sector, exact, partial[t])
    return _fold(partial)


@njit(parallel=True, **_OPTIONS)
def interpolate(x, y, field, unit, alpha, n_r, n_phi):
    """Bilinear interpolation of a grid field (ring, spoke + 1, component)."""
    out = np.zeros((len(x), field.shape[2]))
    for p in prange(len(x)):
        u = math.log1p(math.hypot(x[p], y[p]) / unit) / alpha
        if u < n_r - 1:
            angle = math.atan2(y[p], x[p]) / (2 * math.pi)
            s = (angle + 1 if angle < 0 else angle) * n_phi
            i, j = int(u), min(int(s), n_phi - 1)
            du, dp = u - i, s - j
            for c in range(field.shape[2]):
                out[p, c] = ((1 - du) * ((1 - dp) * field[i, j, c] + dp * field[i, j + 1, c])
                             + du * ((1 - dp) * field[i + 1, j, c] + dp * field[i + 1, j + 1, c]))
    return out


@njit(parallel=True, **_OPTIONS)
def log_spirals(x, y, m, n_side, step, n_threads):
    """Mean of exp(i m (phi + p step ln R)) for p = -n_side .. n_side."""
    size, width = len(x), 2 * n_side + 1
    real, imag = np.zeros((n_threads, width)), np.zeros((n_threads, width))
    for t in prange(n_threads):
        for k in range(size * t // n_threads, size * (t + 1) // n_threads):
            r2 = float(x[k]) ** 2 + float(y[k]) ** 2
            if r2 == 0:
                continue
            turn = m * step * 0.5 * math.log(r2)
            cos_step, sin_step = math.cos(turn), math.sin(turn)
            phase = m * math.atan2(y[k], x[k]) - n_side * turn
            c, s = math.cos(phase), math.sin(phase)
            for p in range(width):
                real[t, p] += c
                imag[t, p] += s
                c, s = c * cos_step - s * sin_step, s * cos_step + c * sin_step
    out = np.zeros(width, np.complex128)
    for t in range(n_threads):
        for p in range(width):
            out[p] += complex(real[t, p], imag[t, p])
    return out / size
