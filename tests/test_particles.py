"""Containers, files and initial conditions of flat discs."""

import numpy as np
import pytest

from gx3d import Isochrone, KuzminToomre, Logarithmic, Particles, cold_disc, cool_disc, warm_disc
from gx3d import isochrone


def test_polar_velocities():
    p = Particles.from_polar(np.array([2.0]), np.array([np.pi / 2]), np.array([0.3]), np.array([0.5]), 1.0)
    assert (p.x[0], p.y[0], p.vx[0], p.vy[0]) == pytest.approx((0, 2, -0.5, 0.3))
    assert (p.radius[0], p.angular_momentum[0], len(p)) == pytest.approx((2, 1, 1))


def test_save_and_load(tmp_path):
    p = Particles(*np.random.default_rng(0).normal(size=(4, 10)), mass=0.25, time=3.5)
    p.save(tmp_path / "p.npz")
    q = Particles.load(tmp_path / "p.npz")
    assert (q.mass, q.time) == (0.25, 3.5)
    for name in ("x", "y", "vx", "vy"):
        assert np.array_equal(getattr(p, name), getattr(q, name))


def pcs_bytes(rows, width=4, time=2.5, mass=0.125, flags=(0, 0), block=3):
    head = np.zeros(20, "<f4")
    head.view("<i4")[:5] = [len(rows), 0, 0, width, block]
    head[5:7] = time, mass
    head.view("<i4")[7:9] = flags
    out = b""
    for data in [head] + [rows[k:k + block].astype("<f4") for k in range(0, len(rows), block)]:
        raw = data.tobytes()
        size = np.array([len(raw)], "<i4").tobytes()
        out += size + raw + size
    return out


def test_read_galaxy_file(tmp_path):
    rows, path = np.arange(28.0).reshape(7, 4), tmp_path / "run1.pcs0"
    path.write_bytes(pcs_bytes(rows))
    p = Particles.read_pcs(path)
    assert (len(p), p.time, p.mass) == (7, 2.5, 0.125)
    assert np.array_equal(np.stack([p.x, p.y, p.vx, p.vy], axis=1), rows)
    path.write_bytes(pcs_bytes(rows, width=6))
    with pytest.raises(ValueError, match="2D"):
        Particles.read_pcs(path)
    path.write_bytes(pcs_bytes(rows, flags=(1, 0)))
    with pytest.raises(ValueError, match="perturber"):
        Particles.read_pcs(path)


def test_cold_disc_is_quiet_and_circular():
    disc = KuzminToomre(2.0, 1.5)
    p = cold_disc(disc, 3000, copies=3, symmetry=2, r_max=9.0)
    assert len(p) * p.mass == pytest.approx(disc.enclosed_mass(9.0))
    r, inner = np.sort(p.radius), p.radius.reshape(-1, 3)
    held = (np.arange(3000) + 0.5) * p.mass
    assert np.abs(disc.enclosed_mass(r) - held).max() < 3 * p.mass          # mass profile, to one ring
    assert np.ptp(inner, axis=1).max() < 1e-12                             # images share their radius
    phase = np.exp(6j * np.arctan2(p.y, p.x)).reshape(-1, 3)
    assert np.abs(phase - phase[:, :1]).max() < 1e-9                       # and divide half a turn in three
    assert p.angular_momentum / p.radius == pytest.approx(disc.circular_speed(p.radius))
    assert np.abs(p.x * p.vx + p.y * p.vy).max() < 1e-12


def test_cool_disc_has_the_asked_stability():
    disc, halo = KuzminToomre(), Logarithmic(0.6, 1.0)
    p = cool_disc(disc, disc + halo, 200_000, Q=1.4)
    assert len(p) * p.mass == pytest.approx(disc.enclosed_mass(5.0))
    r = p.radius
    near = np.abs(r - 2.0) < 0.05
    v_r = (p.x * p.vx + p.y * p.vy)[near] / r[near]
    v_phi = p.angular_momentum[near] / r[near]
    omega, kappa = (disc + halo).frequencies(2.0)
    sigma = 1.4 * 3.36 * disc.surface_density(2.0) / kappa
    assert v_r.std() == pytest.approx(sigma, rel=0.05)
    assert v_phi.std() / v_r.std() == pytest.approx(kappa / (2 * omega), rel=0.05)
    assert abs(v_r.mean()) < 0.05 * sigma
    assert 0.8 * 2 * omega < v_phi.mean() < 2 * omega                      # asymmetric drift


def test_seeds():
    disc = KuzminToomre()
    a, b, c = (cool_disc(disc, disc, 100, seed=s) for s in (1, 1, 2))
    assert np.array_equal(a.x, b.x) and not np.array_equal(a.x, c.x)


# ---- the isochrone disc ----

def test_actions_and_energy_are_inverse():
    J, L = np.array([0.0, 0.2, 1.5]), np.array([0.7, -0.3, 2.0])
    assert isochrone.radial_action(isochrone.energy(J, L), L) == pytest.approx(J, abs=1e-12)
    # circular orbit: E = Phi + v^2 / 2, L = R v
    model, r = Isochrone(), 1.3
    v = model.circular_speed(r)
    assert isochrone.energy(0.0, r * v) == pytest.approx(model.potential(r) + v * v / 2)


def test_radial_action_is_the_integral_over_the_orbit():
    model, E, L = Isochrone(), -0.25, 0.4
    r = np.linspace(1e-3, 6, 2_000_001)
    v2 = 2 * (E - model.potential(r)) - (L / r) ** 2
    J = np.sqrt(np.maximum(v2, 0)).sum() * (r[1] - r[0]) / np.pi
    assert isochrone.radial_action(E, L) == pytest.approx(J, rel=1e-4)


@pytest.mark.parametrize("r", [0.3, 1.0, 2.0])
def test_distribution_function_gives_back_the_surface_density(r):
    model = Isochrone()
    top = np.sqrt(-2 * model.potential(r))
    x, w = np.polynomial.legendre.leggauss(300)
    v, dv = top * (x + 1) / 2, top * w / 2
    angle = (np.arange(400) + 0.5) * 2 * np.pi / 400
    speed, a = np.meshgrid(v, angle, indexing="ij")
    L = r * speed * np.sin(a)
    J = isochrone.radial_action(model.potential(r) + speed**2 / 2, L)
    total = (isochrone.distribution(J, L) * speed).sum(axis=1) @ dv * 2 * np.pi / 400
    assert total == pytest.approx(model.surface_density(r), rel=2e-3)


def test_warm_disc_has_the_right_density_and_orbits():
    disc, p = Isochrone(), warm_disc(2**17)
    edges = np.array([0.2, 0.5, 1.0, 1.5])  # the cut at r_max is not felt here
    r = np.linspace(edges[:-1], edges[1:], 200)
    expected = np.mean(2 * np.pi * r * disc.surface_density(r), axis=0) * np.diff(edges)
    assert np.histogram(p.radius, edges)[0] * p.mass == pytest.approx(expected, rel=0.01)
    E = disc.potential(p.radius) + (p.vx**2 + p.vy**2) / 2
    # apocentre: E = Phi + L^2 / 2 r^2 at 4 is an upper bound for orbits kept inside
    assert (E <= disc.potential(4.0) + p.angular_momentum**2 / 32 + 1e-9).all()
    assert p.radius.max() < 4.0 + 1e-6
    v_r = (p.x * p.vx + p.y * p.vy) / p.radius
    assert abs(v_r.mean()) < 0.002
    assert p.x[1::2] == pytest.approx(-p.y[::2], abs=1e-12)                 # images a quarter turn apart
