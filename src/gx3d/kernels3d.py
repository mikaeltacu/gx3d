"""Particle loops in 3D, compiled by Numba. See kernels.py for the principles.

Particles go through in blocks: the acceleration of a block is computed, its
particles move, and their mass goes to the grids, all while the block is in cache.
"""

import math

import numpy as np
from numba import njit, prange

from .kernels import _log, _turn

BLOCK = 256
ADVANCE, READ, DEPOSIT = 0, 1, 2
_OPTIONS = dict(fastmath=True, error_model="numpy", cache=True)


@njit(**_OPTIONS)
def _find_cell(x, y, z, u, s, w, n, unit, alpha, dz, n_phi, n_z, exact):
    """Fractional ring, spoke and plane numbers."""
    middle = (n_z - 1) / 2
    if exact:
        for k in range(n):
            u[k] = math.log1p(math.sqrt(x[k] * x[k] + y[k] * y[k]) / unit) / alpha
            angle = math.atan2(y[k], x[k]) / (2 * math.pi)
            s[k] = (angle + 1 if angle < 0 else angle) * n_phi
            w[k] = z[k] / dz + middle
    else:
        inverse, scale, turns = np.float32(1 / unit), np.float32(1 / alpha), np.float32(n_phi)
        per_plane, mid = np.float32(1 / dz), np.float32(middle)
        for k in range(n):
            u[k] = _log(np.float32(1) + np.sqrt(x[k] * x[k] + y[k] * y[k]) * inverse) * scale
            s[k] = _turn(y[k], x[k]) * turns
            w[k] = z[k] * per_plane + mid


@njit(**_OPTIONS)
def _inside(u, w, n, n_r, n_z, inside):
    for k in range(n):
        inside[k] = (u[k] < n_r - 1) & (w[k] >= 0) & (w[k] < n_z - 1)


@njit(**_OPTIONS)
def _cylinder_pull(u, s, w, inside, n, field, n_phi, ax, ay, az):
    for p in range(n):
        if not inside[p]:
            continue
        i, j, k = int(u[p]), min(int(s[p]), n_phi - 1), int(w[p])
        du, dt, dw = u[p] - np.float32(i), s[p] - np.float32(j), w[p] - np.float32(k)
        eu, et, ew = np.float32(1) - du, np.float32(1) - dt, np.float32(1) - dw
        a, b, c, d = eu * et, eu * dt, du * et, du * dt
        for t, weight in ((k, ew), (k + 1, dw)):
            q0, q1, q2, q3 = a * weight, b * weight, c * weight, d * weight
            ax[p] += (q0 * field[i, j, t, 0] + q1 * field[i, j + 1, t, 0]
                      + q2 * field[i + 1, j, t, 0] + q3 * field[i + 1, j + 1, t, 0])
            ay[p] += (q0 * field[i, j, t, 1] + q1 * field[i, j + 1, t, 1]
                      + q2 * field[i + 1, j, t, 1] + q3 * field[i + 1, j + 1, t, 1])
            az[p] += (q0 * field[i, j, t, 2] + q1 * field[i, j + 1, t, 2]
                      + q2 * field[i + 1, j, t, 2] + q3 * field[i + 1, j + 1, t, 2])


@njit(**_OPTIONS)
def _cylinder_deposit(u, s, w, inside, n, n_phi, grid):
    for p in range(n):
        if not inside[p]:
            continue
        i, j, k = int(u[p]), min(int(s[p]), n_phi - 1), int(w[p])
        du, dt, dw = u[p] - i, s[p] - j, w[p] - k
        for a, wu in ((i, 1 - du), (i + 1, du)):
            for b, wt in ((j, wu * (1 - dt)), (j + 1, wu * dt)):
                grid[a, b, k] += wt * (1 - dw)
                grid[a, b, k + 1] += wt * dw


@njit(**_OPTIONS)
def _directions(x, y, z, n, r, nx, ny, nz):
    tiny = x.dtype.type(1e-20)
    for p in range(n):
        r[p] = np.sqrt(x[p] * x[p] + y[p] * y[p] + z[p] * z[p] + tiny)
        nx[p], ny[p], nz[p] = x[p] / r[p], y[p] / r[p], z[p] / r[p]


@njit(**_OPTIONS)
def _find_shell(r, n, unit, beta, n_shells, exact, shell):
    if exact:
        for p in range(n):
            shell[p] = min(int(math.log1p(r[p] / unit) / beta), n_shells - 2)
    else:
        inverse, scale, last = np.float32(1 / unit), np.float32(1 / beta), np.int32(n_shells - 2)
        for p in range(n):
            shell[p] = min(np.int32(_log(np.float32(1) + r[p] * inverse) * scale), last)


@njit(**_OPTIONS)
def _powers(base, factor, n, l_max, out):
    """out[l] = factor base^l"""
    for p in range(n):
        out[0, p] = factor[p]
    for l in range(1, l_max + 1):
        for p in range(n):
            out[l, p] = out[l - 1, p] * base[p]


# The loops below stand alone because the compiler vectorises a loop only when it can
# tell that its arrays do not overlap, which it checks for a few arrays at a time.

@njit(**_OPTIONS)
def _gather(near, far, column, shell, n, out):
    """out = near * column[shell] + far * column[shell + 1]"""
    for p in range(n):
        out[p] = near[p] * column[shell[p]] + far[p] * column[shell[p] + 1]


@njit(**_OPTIONS)
def _accumulate(value, slope, inward, outward, down, up, n, s0, s1, s2):
    for p in range(n):
        s0[p] += value[p] * (inward[p] + outward[p])
    for p in range(n):
        s1[p] += slope[p] * (inward[p] + outward[p])
    for p in range(n):
        s2[p] += value[p] * (down * inward[p] + up * outward[p])


@njit(**_OPTIONS)
def _next_degree(l, m, c, n, a0, a1):
    """Legendre recurrence: a0, a1 hold degrees l - 2, l - 1, and get l - 1, l."""
    f1, f2 = c.dtype.type((2 * l - 1) / (l - m)), c.dtype.type((l + m - 1) / (l - m))
    for p in range(n):
        a = f1 * c[p] * a1[p] - f2 * a0[p]
        a0[p] = a1[p]
        a1[p] = a


@njit(**_OPTIONS)
def _next_slope(l, m, c, a1, n, d0, d1):
    """The same for the derivatives; to be called before _next_degree."""
    f1, f2 = c.dtype.type((2 * l - 1) / (l - m)), c.dtype.type((l + m - 1) / (l - m))
    for p in range(n):
        d = f1 * (a1[p] + c[p] * d1[p]) - f2 * d0[p]
        d0[p] = d1[p]
        d1[p] = d


@njit(**_OPTIONS)
def _product(a, b, c, n, out):
    for p in range(n):
        out[p] = a[p] * b[p] * c[p]


@njit(**_OPTIONS)
def _rotate(c, s, nx, ny, n):
    """Multiply c + i s by nx + i ny."""
    for p in range(n):
        t = c[p] * nx[p] - s[p] * ny[p]
        s[p] = s[p] * nx[p] + c[p] * ny[p]
        c[p] = t


@njit(**_OPTIONS)
def _sphere_pull(nx, ny, nz, r, shell, n, coef, radii, l_max, work, flags, ax, ay, az, phi):
    """Add the acceleration of the shells' coefficients; the potential too if phi has size n."""
    one, zero = r.dtype.type(1), r.dtype.type(0)
    last = len(radii) - 2
    q1, q2, t1, t2 = work[0], work[1], work[2], work[3]
    w1, w2, inv = work[4, 0], work[4, 1], work[4, 2]
    b0, b1, b2, b3 = work[4, 3], work[4, 4], work[4, 5], work[4, 6]
    b4, b5 = work[5, 6], work[5, 7]
    for p in range(n):
        k = shell[p]
        low, high = radii[k], radii[k + 1]
        inv[p] = one / r[p]
        f = (r[p] - low) / (high - low)
        f = min(max(f, zero), one)  # all the mass is inside, beyond the last shell
        w1[p], w2[p] = one - f, f
        b0[p], b1[p] = low * inv[p], high * inv[p]
        b2[p] = r[p] / low if k > 0 else zero
        b3[p] = r[p] / high
    for p in range(n):
        b4[p], b5[p] = w1[p] * b0[p], w2[p] * b1[p]
    for p in range(n):
        if shell[p] == 0:  # the mass inside the first shell fades towards the centre as r^(l+2)
            b1[p] = b3[p]
            b5[p] = min(b3[p] * b3[p], one)
    _powers(b0, b4, n, l_max, q1)
    _powers(b1, b5, n, l_max, q2)
    _powers(b2, w1, n, l_max, t1)
    _powers(b3, w2, n, l_max, t2)
    sums = work[5]
    cm, sm, cl, sl = work[6, 0], work[6, 1], work[6, 2], work[6, 3]
    a0, a1, d0, d1 = work[6, 4], work[6, 5], work[6, 6], work[6, 7]
    radial, gx, gy, gz = work[7, 0], work[7, 1], work[7, 2], work[7, 3]
    for p in range(n):
        cm[p], sm[p], cl[p], sl[p] = one, zero, zero, zero
        radial[p] = gx[p] = gy[p] = gz[p] = zero
    term, first = 0, 1.0
    with_phi = len(phi) >= n
    for m in range(l_max + 1):
        for c in range(6):
            for p in range(n):
                sums[c, p] = zero
        for l in range(m, l_max + 1):
            if l == m:
                for p in range(n):
                    a1[p], a0[p], d1[p], d0[p] = r.dtype.type(first), zero, zero, zero
            else:
                _next_slope(l, m, nz, a1, n, d0, d1)
                _next_degree(l, m, nz, n, a0, a1)
            up, down = r.dtype.type(l), r.dtype.type(-(l + 1))
            for part in range(1 if m == 0 else 2):
                inner, outer = coef[0, part, term], coef[1, part, term]
                _gather(q1[l], q2[l], inner, shell, n, b0)
                _gather(t1[l], t2[l], outer, shell, n, b1)
                _accumulate(a1, d1, b0, b1, down, up, n,
                            sums[3 * part], sums[3 * part + 1], sums[3 * part + 2])
            term += 1
        fm = r.dtype.type(m)
        for p in range(n):
            radial[p] += cm[p] * sums[2, p] + sm[p] * sums[5, p]
            gx[p] += fm * (cl[p] * sums[0, p] + sl[p] * sums[3, p])
            gy[p] += fm * (cl[p] * sums[3, p] - sl[p] * sums[0, p])
            gz[p] += cm[p] * sums[1, p] + sm[p] * sums[4, p]
        if with_phi:
            for p in range(n):
                if flags[p]:
                    phi[p] -= cm[p] * sums[0, p] + sm[p] * sums[3, p]
        cl[:n] = cm[:n]
        sl[:n] = sm[:n]
        _rotate(cm, sm, nx, ny, n)
        first *= 2 * m + 1
    for p in range(n):
        along = radial[p] - (nx[p] * gx[p] + ny[p] * gy[p] + nz[p] * gz[p])
        on = inv[p] if flags[p] else zero
        ax[p] += on * (along * nx[p] + gx[p])
        ay[p] += on * (along * ny[p] + gy[p])
        az[p] += on * (along * nz[p] + gz[p])


@njit(**_OPTIONS)
def _sphere_deposit(nx, ny, nz, r, shell, n, flags, radii, l_max, work, out):
    """Share each particle between the interior and exterior sums of nearby shells."""
    one, zero = r.dtype.type(1), r.dtype.type(0)
    last = len(radii) - 1
    # radius ratios and weights of the four contributions
    p0, p1, p2, p3 = work[0], work[1], work[2], work[3]
    b0, b1, b2, b3 = work[4, 0], work[4, 1], work[4, 2], work[4, 3]
    w0, w1, w2, w3 = work[4, 4], work[4, 5], work[4, 6], work[4, 7]
    for p in range(n):
        k = shell[p]
        if r[p] - radii[k] > radii[k + 1] - r[p]:
            k += 1
        shell[p] = k  # now the nearest shell
        inv = one / r[p]
        if k == 0:
            b0[p], w0[p], b2[p], w2[p] = zero, zero, zero, zero
            b1[p] = r[p] / radii[1]
            w1[p] = one / radii[1]
            b3[p], w3[p] = zero, inv
        elif k == last:
            b0[p] = r[p] / radii[k]
            w0[p] = one / radii[k]
            b2[p] = radii[k - 1] * inv
            w2[p] = inv
            b1[p], w1[p], b3[p], w3[p] = zero, zero, zero, zero
        else:
            half, f = r.dtype.type(0.5), (r[p] - radii[k]) / (radii[k + 1] - radii[k - 1])
            low, high = half - 2 * f, half + 2 * f
            b0[p], w0[p] = r[p] / radii[k], low / radii[k]
            b1[p], w1[p] = r[p] / radii[k + 1], high / radii[k + 1]
            b2[p], w2[p] = radii[k - 1] * inv, low * inv
            b3[p], w3[p] = radii[k] * inv, high * inv
        if not flags[p] or r[p] > radii[last]:
            w0[p] = w1[p] = w2[p] = w3[p] = zero
    _powers(b0, w0, n, l_max, p0)
    _powers(b1, w1, n, l_max, p1)
    _powers(b2, w2, n, l_max, p2)
    _powers(b3, w3, n, l_max, p3)
    cm, sm, a0, a1 = work[6, 0], work[6, 1], work[6, 2], work[6, 3]
    c0, c1, c2, c3 = work[5, 0], work[5, 1], work[5, 2], work[5, 3]
    for p in range(n):
        cm[p], sm[p] = one, zero
    term, first = 0, 1.0
    for m in range(l_max + 1):
        for l in range(m, l_max + 1):
            if l == m:
                for p in range(n):
                    a1[p], a0[p] = r.dtype.type(first), zero
            else:
                _next_degree(l, m, nz, n, a0, a1)
            for part in range(1 if m == 0 else 2):
                wave = work[6, part]  # cosine or sine
                _product(a1, wave, p0[l], n, c0)
                _product(a1, wave, p1[l], n, c1)
                _product(a1, wave, p2[l], n, c2)
                _product(a1, wave, p3[l], n, c3)
                inner, outer = out[0, part, term], out[1, part, term]
                for p in range(n):
                    k = shell[p]
                    inner[k] += c0[p]
                    inner[min(k + 1, last)] += c1[p]
                    outer[max(k - 1, 0)] += c2[p]
                    outer[k] += c3[p]
            term += 1
        _rotate(cm, sm, nx, ny, n)
        first *= 2 * m + 1


@njit(**_OPTIONS)
def _range(first, end, pos, vel, dt, mode, in_disc, centre, new_centre,
           field, cylinder, n_phi, near, far, radii, sphere, l_max, exact,
           acc, phi, grid, own, spill):
    """Process particles first .. end.

    mode: ADVANCE them and deposit their mass, READ their accelerations, or DEPOSIT.
    in_disc: these particles belong to the cylindrical grid when they are inside it.
    near: shell coefficients felt inside the cylinder; far: those felt elsewhere.
    grid, own: mass of the particles inside the cylinder, on both kinds of grid.
    spill: shell sums of all other particles.
    """
    unit, alpha, dz, n_r, n_z = cylinder
    shell_unit, beta = sphere
    kind = pos.dtype.type
    rows = np.empty((13, BLOCK), pos.dtype)
    x, y, z, u, s, w = rows[0], rows[1], rows[2], rows[3], rows[4], rows[5]
    r, nx, ny, nz, ax, ay, az = rows[6], rows[7], rows[8], rows[9], rows[10], rows[11], rows[12]
    inside, outside = np.zeros(BLOCK, np.bool_), np.ones(BLOCK, np.bool_)
    shell = np.empty(BLOCK, np.int32)
    work = np.empty((8, max(l_max + 1, 8), BLOCK), pos.dtype)
    X, Y, Z, VX, VY, VZ = pos[0], pos[1], pos[2], vel[0], vel[1], vel[2]
    store, energies = acc.shape[1] > 0, len(phi) > 0
    has_shells = len(radii) > 2
    step = kind(dt)
    potential = np.empty(BLOCK if energies else 0, pos.dtype)
    for start in range(first, end, BLOCK):
        n = min(BLOCK, end - start)
        for origin, moving in ((centre, True), (new_centre, False)):
            if (not moving and mode == READ) or (moving and mode == DEPOSIT):
                continue
            o0, o1, o2 = kind(origin[0]), kind(origin[1]), kind(origin[2])
            for p in range(n):
                x[p], y[p], z[p] = X[start + p] - o0, Y[start + p] - o1, Z[start + p] - o2
            if in_disc:
                _find_cell(x, y, z, u, s, w, n, unit, alpha, dz, n_phi, n_z, exact)
                _inside(u, w, n, n_r, n_z, inside)
                for p in range(n):
                    outside[p] = not inside[p]
            if has_shells:
                _directions(x, y, z, n, r, nx, ny, nz)
                _find_shell(r, n, shell_unit, beta, len(radii), exact, shell)
            if moving:
                ax[:n] = ay[:n] = az[:n] = kind(0)
                if energies:
                    potential[:n] = kind(0)
                if in_disc:
                    _cylinder_pull(u, s, w, inside, n, field, n_phi, ax, ay, az)
                    if has_shells:
                        _sphere_pull(nx, ny, nz, r, shell, n, near, radii, l_max, work, inside,
                                     ax, ay, az, potential)
                        if outside[:n].any():
                            _sphere_pull(nx, ny, nz, r, shell, n, far, radii, l_max, work, outside,
                                         ax, ay, az, potential)
                else:
                    _sphere_pull(nx, ny, nz, r, shell, n, far, radii, l_max, work, outside,
                                 ax, ay, az, potential)
                if store:
                    for p in range(n):
                        acc[0, start + p], acc[1, start + p], acc[2, start + p] = ax[p], ay[p], az[p]
                    if energies:
                        for p in range(n):
                            phi[start + p] = potential[p]
                if mode == ADVANCE:
                    for p in range(n):
                        VX[start + p] += step * ax[p]
                        VY[start + p] += step * ay[p]
                        VZ[start + p] += step * az[p]
                        X[start + p] += step * VX[start + p]
                        Y[start + p] += step * VY[start + p]
                        Z[start + p] += step * VZ[start + p]
            else:
                if in_disc:
                    _cylinder_deposit(u, s, w, inside, n, n_phi, grid)
                    if has_shells:
                        if outside[:n].any():
                            _sphere_deposit(nx, ny, nz, r, shell, n, outside, radii, l_max, work, spill)
                            _find_shell(r, n, shell_unit, beta, len(radii), exact, shell)
                        _sphere_deposit(nx, ny, nz, r, shell, n, inside, radii, l_max, work, own)
                else:
                    _sphere_deposit(nx, ny, nz, r, shell, n, outside, radii, l_max, work, spill)


@njit(parallel=True, **_OPTIONS)
def sweep(pos, vel, dt, mode, in_disc, centre, new_centre, field, cylinder, n_phi,
          near, far, radii, sphere, l_max, exact, acc, phi, grids, owns, spills, n_threads):
    """Advance the particles of one component, read their accelerations, or deposit them.

    `grids`, `owns` and `spills` hold one mass array per thread; mass is added to them.
    """
    size = pos.shape[1]
    for t in prange(n_threads):
        _range(size * t // n_threads, size * (t + 1) // n_threads, pos, vel, dt, mode,
               in_disc, centre, new_centre, field, cylinder, n_phi, near, far, radii, sphere,
               l_max, exact, acc, phi, grids[t], owns[t], spills[t])


@njit(parallel=True, **_OPTIONS)
def fold_grid(grids):
    """Sum the grids of all threads and wrap the extra spoke onto the first."""
    n_threads, n_r, width, n_z = grids.shape
    total = np.zeros((n_r, width - 1, n_z))
    for i in prange(n_r):
        for t in range(n_threads):
            for j in range(width):
                for k in range(n_z):
                    total[i, j if j < width - 1 else 0, k] += grids[t, i, j, k]
    return total


@njit(parallel=True, **_OPTIONS)
def interpolate_grid(pos, centre, values, cylinder, n_phi):
    """Trilinear interpolation of a scalar on the grid; zero outside."""
    unit, alpha, dz, n_r, n_z = cylinder
    out = np.zeros(pos.shape[1])
    for p in prange(pos.shape[1]):
        x, y, z = pos[0, p] - centre[0], pos[1, p] - centre[1], pos[2, p] - centre[2]
        u = math.log1p(math.hypot(x, y) / unit) / alpha
        w = z / dz + (n_z - 1) / 2
        if u < n_r - 1 and 0 <= w < n_z - 1:
            angle = math.atan2(y, x) / (2 * math.pi)
            s = (angle + 1 if angle < 0 else angle) * n_phi
            i, j, k = int(u), min(int(s), n_phi - 1), int(w)
            du, dt, dw = u - i, s - j, w - k
            for a, wa in ((i, 1 - du), (i + 1, du)):
                for b, wb in ((j, 1 - dt), (j + 1, dt)):
                    for c, wc in ((k, 1 - dw), (k + 1, dw)):
                        out[p] += wa * wb * wc * values[a, b, c]
    return out


@njit(parallel=True, **_OPTIONS)
def weighted_centre(pos, centre, scale, n_threads):
    """Sums of w and w (x, y, z), with w = (1 + d^2 / scale^2)^-2 around `centre`."""
    sums = np.zeros((n_threads, 4))
    size = pos.shape[1]
    for t in prange(n_threads):
        a, b, c, d = 0.0, 0.0, 0.0, 0.0
        for p in range(size * t // n_threads, size * (t + 1) // n_threads):
            x, y, z = pos[0, p] - centre[0], pos[1, p] - centre[1], pos[2, p] - centre[2]
            f = 1 / (1 + (x * x + y * y + z * z) / scale**2)
            f *= f
            a += f
            b += f * x
            c += f * y
            d += f * z
        sums[t, 0], sums[t, 1], sums[t, 2], sums[t, 3] = a, b, c, d
    return sums
