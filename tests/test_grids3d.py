"""Cylindrical grid, spherical shells and particle loops in 3D."""

import math

import numpy as np
import pytest
from scipy.special import eval_legendre

from gx3d import CylinderGrid, Particles3D, Plummer, Simulation3D, SphereGrid, sphere_particles
from gx3d import kernels3d as kernels
from gx3d.sphere import _weight


def lumpy_disc(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    r, phi = 0.2 + 2 * rng.uniform(size=n), rng.uniform(0, 2 * np.pi, n)
    pos = np.stack([r * np.cos(phi) + 0.2, r * np.sin(phi), 0.15 * rng.standard_normal(n)])
    return Particles3D(pos, np.zeros((3, n)), 1 / n)


def ball(n=400, seed=2):
    rng = np.random.default_rng(seed)
    return Particles3D(rng.normal(size=(3, n)) * np.array([[1.3], [1.0], [0.7]]), rng.normal(size=(3, n)) / 3, 1 / n)


# ---- cylindrical grid ----

@pytest.mark.parametrize("options", [dict(n_phi=31), dict(n_z=2), dict(kernel="gauss"), dict(harmonics=[]),
                                     dict(harmonics=[16])])
def test_grid_refuses_nonsense(options):
    with pytest.raises(ValueError):
        CylinderGrid(**(dict(n_r=10, n_phi=32, n_z=9, harmonics=range(3)) | options))


def test_geometry():
    grid = CylinderGrid(20, 32, 9, unit=0.2, dz=0.1, harmonics=[0])
    assert (grid.half_height, grid.planes[0], grid.planes[4], grid.planes[-1]) == pytest.approx((0.4, -0.4, 0, 0.4))
    assert grid.edge == pytest.approx(0.2 * (math.exp(2 * math.pi * 19 / 32) - 1))


def test_spline_kernel():
    grid = CylinderGrid(3, 8, 3, softening=0.5, harmonics=[0])
    d = np.array([1e-3, 0.2, 0.499999, 0.500001, 0.8, 0.999999, 1.000001, 3.0])
    pull, phi = grid._pull(d**2)
    h = 1e-6
    slope = (grid._pull((d + h) ** 2)[1] - grid._pull((d - h) ** 2)[1]) / (2 * h)
    assert pull * d == pytest.approx(slope, rel=1e-3)                          # force = slope of the potential
    assert (pull[-1], phi[-1]) == pytest.approx((3.0**-3, -1 / 3))             # Newton beyond two lengths
    assert pull[2] == pytest.approx(pull[3], rel=1e-4) and pull[5] == pytest.approx(pull[6], rel=1e-4)
    assert (pull[0], phi[0]) == pytest.approx((4 / 3 / 0.5**3, -1.4 / 0.5), rel=1e-4)
    # mass of the kernel (Monaghan & Lattanzio 1985) inside d gives the same force
    s = np.linspace(0, 0.8, 4001) / 0.5
    w = np.where(s < 1, 1 - 1.5 * s**2 + 0.75 * s**3, 0.25 * np.maximum(2 - s, 0) ** 3) / (np.pi * 0.5**3)
    held = np.trapezoid(4 * np.pi * (s * 0.5) ** 2 * w, s * 0.5)
    assert pull[4] == pytest.approx(held / 0.8**3, rel=1e-5)


@pytest.mark.parametrize("kernel", ["plummer", "spline"])
def test_cylinder_field_equals_direct_sum(kernel):
    eps = 0.3
    grid = CylinderGrid(30, 32, 9, 0.2, 0.1, eps, range(16), kernel)
    mass = np.zeros((30, 32, 9))
    x = np.stack(np.broadcast_arrays(grid.radii[:, None, None] * np.cos(grid.angles)[None, :, None],
                                     grid.radii[:, None, None] * np.sin(grid.angles)[None, :, None], grid.planes))
    expected, potential = np.zeros_like(x), np.zeros(x.shape[1:])
    for at, m in (((4, 3, 0), 1.0), ((12, 20, 8), 0.5), ((0, 0, 4), 0.2)):
        mass[at] = m
        d = x[(slice(None), *at)][:, None, None, None] - x
        if kernel == "plummer":
            d2 = (d**2).sum(axis=0) + eps**2
            pull, phi = d2**-1.5, -(d2**-0.5)
        else:
            pull, phi = grid._pull(np.maximum((d**2).sum(axis=0), 1e-20))
        expected += m * pull * d
        potential += m * phi
    a = np.moveaxis(grid.acceleration(mass), -1, 0)
    assert np.array_equal(a[:, :, 0], a[:, :, -1])
    # the Nyquist harmonic is missing: hence the tolerance
    scale = np.abs(expected).max()
    assert np.abs(a[:, :, :-1] - expected).max() < 1e-2 * scale
    assert np.median(np.abs(a[:, :, :-1] - expected)) < 2e-4 * scale
    assert np.abs(grid.potential(mass)[:, :-1] - potential).max() < 1e-2 * np.abs(potential).max()


def test_cylinder_matches_direct_sum_for_particles():
    p, eps = lumpy_disc(), 0.15
    grid = CylinderGrid(80, 128, 45, 0.1, 0.05, eps, range(64), kernel="plummer")
    found = Simulation3D({"disc": p}, 0.01, grid)._read()[0]["disc"]
    d = p.pos[:, None, :] - p.pos[:, :, None]
    exact = (p.mass * d * ((d**2).sum(axis=0) + eps**2) ** -1.5).sum(axis=2)
    error = np.sqrt(((found - exact) ** 2).sum(axis=0) / (exact**2).sum(axis=0))
    assert np.median(error) < 0.02


# ---- shells ----

def test_weights_and_terms():
    for l, m in ((0, 0), (3, 0), (2, 1), (4, 4), (5, 2)):
        expected = (1 if m == 0 else 2) * math.factorial(l - m) / math.factorial(l + m)
        assert _weight(l, m) == pytest.approx(expected)
    grid = SphereGrid(10, 5.0, 0.1, 3)
    assert len(grid.terms) == 10 and grid.terms[:5] == [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1)]
    assert (grid.radii[0], grid.radii[-1]) == pytest.approx((0, 5))


def test_sweep_against_the_double_sum():
    grid = SphereGrid(12, 5.0, 0.3, 2)
    partial = np.random.default_rng(0).normal(size=grid.empty().shape)
    inside, outside = grid.sweep(partial)
    r = grid.radii
    for t, (l, m) in enumerate(grid.terms):
        for k in range(1, 12):
            low = sum(partial[0, 1, t, j] * (r[j] / r[k]) ** (l + 1) for j in range(k + 1))
            high = sum(partial[1, 1, t, j] * (r[k] / r[j]) ** l for j in range(k, 12))
            assert inside[1, t, k] == pytest.approx(_weight(l, m) * low)
            assert outside[1, t, k] == pytest.approx(_weight(l, m) * high)


def test_rigid_model_on_the_shells():
    model, grid = Plummer(2.0, 1.0, 10.0), SphereGrid(400, 20.0, 0.1, 2)
    star = Particles3D(np.array([[0.6], [-0.8], [1.1]]), np.zeros((3, 1)), 0.0)
    a, phi = Simulation3D({"star": star}, 0.01, sphere=grid, rigid=model)._read()
    r = float(star.radius[0])
    assert a["star"][:, 0] == pytest.approx(model.radial_force(r) * star.pos[:, 0] / r, rel=1e-3)
    assert phi["star"][0] == pytest.approx(model.potential(r), rel=1e-3)


@pytest.mark.parametrize("l_max", [0, 1, 4, 6])
def test_shells_against_the_multipole_series(l_max):
    """Pull of one star on others, with Legendre polynomials instead of the code's recurrences."""
    source, feel = np.array([0.7, -0.5, 0.9]), np.random.default_rng(3).normal(size=(3, 40)) * 1.5
    r0, size = np.linalg.norm(source), lambda x: np.sqrt((x**2).sum(axis=0))
    feel = feel[:, np.abs(size(feel) / r0 - 1) > 0.1]
    # test stars weigh nothing: a component of their own
    parts = {"heavy": Particles3D(source[:, None], np.zeros((3, 1)), 2.0),
             "light": Particles3D(feel, np.zeros_like(feel), 0.0)}
    a, phi = Simulation3D(parts, 0.01, sphere=SphereGrid(3000, 20.0, 0.1, l_max), double=True)._read()

    def series(x):
        r = size(x)
        cos = source @ x / (r * r0)
        low, high = np.minimum(r, r0), np.maximum(r, r0)
        return -2 * sum(low**l / high ** (l + 1) * eval_legendre(l, cos) for l in range(l_max + 1))
    assert phi["light"] == pytest.approx(series(feel), rel=2e-3)
    h = 1e-5
    for c in range(3):
        step = h * np.eye(3)[c][:, None]
        slope = (series(feel + step) - series(feel - step)) / (2 * h)
        assert a["light"][c] == pytest.approx(-slope, abs=5e-3 * size(a["light"]).max())


def test_sphere_attracts_as_it_should():
    model = Plummer(r_max=30.0)
    p = sphere_particles(model, 200_000)
    a, phi = Simulation3D({"halo": p}, 0.01, sphere=SphereGrid(300, 40, 0.1, 2), device="cpu")._read()
    chosen = (p.radius > 0.3) & (p.radius < 10)
    inward = (-(a["halo"] * p.pos).sum(axis=0) / p.radius)[chosen]
    r = p.radius[chosen]
    assert np.median(np.abs(-inward / model.radial_force(r) - 1)) < 0.01  # particle noise
    assert np.median(np.abs(phi["halo"][chosen] / model.potential(r) - 1)) < 0.003


def test_stars_beyond_the_last_shell():
    """They are attracted by all the mass inside, and attract nobody."""
    pos = np.array([[0.5, 9.0], [0.0, 0.0], [0.0, 12.0]])
    a, phi = Simulation3D({"halo": Particles3D(pos, np.zeros((3, 2)), 0.5)}, 0.01,
                          sphere=SphereGrid(500, 10.0, 0.1, 0), double=True)._read()
    assert a["halo"][:, 1] == pytest.approx(-0.5 * pos[:, 1] / 15.0**3, rel=1e-3)
    assert phi["halo"][1] == pytest.approx(-0.5 / 15, rel=1e-3)
    inside = Simulation3D({"halo": Particles3D(pos[:, :1], np.zeros((3, 1)), 0.5)}, 0.01,
                          sphere=SphereGrid(500, 10.0, 0.1, 0), double=True)._read()[1]
    assert phi["halo"][0] == pytest.approx(inside["halo"][0])


# ---- loops ----

@pytest.mark.parametrize("double", [True, False])
def test_mass_shared_between_eight_points(double):
    grid = CylinderGrid(20, 32, 9, 0.2, 0.1, harmonics=[0])
    r, phi, z = 0.2 * np.expm1(grid.alpha * 6.25), grid.alpha * 31.4, 0.1 * (2.7 - 4)
    p = Particles3D(np.array([[r * np.cos(phi)], [r * np.sin(phi)], [z]]), np.zeros((3, 1)), 2.0)
    mass = Simulation3D({"disc": p}, 0.01, grid, double=double).disc_mass
    expected = np.zeros_like(mass)
    for i, a in ((6, 0.75), (7, 0.25)):
        for j, b in ((31, 0.6), (0, 0.4)):
            for k, c in ((2, 0.3), (3, 0.7)):
                expected[i, j, k] = 2 * a * b * c
    assert mass == pytest.approx(expected, abs=1e-4)


def test_grid_interpolation_is_trilinear():
    grid = CylinderGrid(20, 32, 9, 0.2, 0.1, harmonics=[0])
    i, j, k = np.meshgrid(np.arange(20), np.arange(33), np.arange(9), indexing="ij")
    u, s, w = 6.25, 30.4, 2.7
    r, centre = 0.2 * np.expm1(grid.alpha * u), np.array([0.3, -0.2, 0.1])
    pos = np.array([[r * np.cos(grid.alpha * s)], [r * np.sin(grid.alpha * s)], [0.1 * (w - 4)]]) + centre[:, None]
    args = (grid.unit, grid.alpha, grid.dz, 20, 9), 32
    assert kernels.interpolate_grid(pos, centre, i + 2.0 * j - 0.5 * i * k, *args)[0] == pytest.approx(
        u + 2 * s - 0.5 * u * w)
    assert kernels.interpolate_grid(pos + 100, centre, i * 1.0, *args)[0] == 0


@pytest.mark.parametrize("n", [1, 255, 256, 257, 700])
def test_blocks_and_threads(n):
    p, grid = ball(n), SphereGrid(100, 20, 0.1, 3)
    cylinder = CylinderGrid(40, 32, 21, 0.1, 0.1, 0.2, range(3))
    runs = [Simulation3D({"disc": p}, 0.02, cylinder, grid, threads=t, double=True).run(0.1).particles()["disc"]
            for t in (1, 3)]
    assert np.abs(runs[0].pos - runs[1].pos).max() < 1e-12
    assert np.isfinite(runs[0].pos).all() and np.abs(runs[0].pos - p.pos).max() > 0


def test_weighted_centre():
    p, c = ball(1000), np.array([0.2, -0.1, 0.3])
    d = p.pos - c[:, None]
    w = (1 + (d**2).sum(axis=0) / 0.5**2) ** -2.0
    found = kernels.weighted_centre(p.pos, c, 0.5, 3).sum(axis=0)
    assert found == pytest.approx([w.sum(), *(w * d).sum(axis=1)])


def test_mass_shared_between_the_nearest_shells():
    """A star near shell k counts as partly inside it: 1/2 when on it, linear in the radius."""
    grid = SphereGrid(20, 10.0, 0.5, 0)
    r = grid.radii
    for radius in (r[8], 0.6 * r[8] + 0.4 * r[9], 0.6 * r[8] + 0.4 * r[7]):
        star = Particles3D(np.array([[0.0], [0.6 * radius], [0.8 * radius]]), np.zeros((3, 1)), 2.0)
        sim = Simulation3D({"halo": star}, 0.01, sphere=grid, double=True)
        inside, outside = sim._field[2][:, 0, 0]
        share = 0.5 - 2 * (radius - r[8]) / (r[9] - r[7])
        assert inside[7:10] * r[7:10] == pytest.approx([0, 2 * share, 2], abs=1e-12)
        assert outside[7:10] * radius == pytest.approx([2, 2 * (1 - share), 0], abs=1e-12)


def test_pull_fades_towards_the_centre():
    """Below the first shell the pull of the mass there goes to zero, for every degree."""
    grid = SphereGrid(20, 10.0, 0.5, 4)
    first = grid.radii[1]
    way = np.array([0.48, -0.6, 0.64])
    probes = way[:, None] * first * np.array([1e-4, 1e-2, 0.5, 1 - 1e-9, 1 + 1e-9])
    lumps = Particles3D(first * np.array([[0.8, 0.1], [0.3, 0.2], [0.1, 0.7]]), np.zeros((3, 2)), 1.0)
    parts = {"lumps": lumps, "probes": Particles3D(probes, 0 * probes, 0.0)}
    a = Simulation3D(parts, 0.01, sphere=grid, double=True)._read()[0]["probes"]
    size = np.linalg.norm(a, axis=0)
    assert size[0] < 1e-3 * size[3] and size[1] < 0.05 * size[3]
    assert a[:, 3] == pytest.approx(a[:, 4], rel=1e-6)
