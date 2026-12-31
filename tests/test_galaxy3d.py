"""Equilibrium starts and time integration in 3D."""

import numpy as np
import pytest

from gx3d import (CylinderGrid, ExponentialDisc, Hernquist, King, Particles3D, Plummer, Simulation3D,
                  SphereGrid, disc_particles, distribution_function, sphere_particles)
from gx3d.equilibrium import disc_field

SHELLS = SphereGrid(200, 40, 0.1, 2)


def spread(x):
    return np.quantile(np.sqrt((x**2).sum(axis=0)), [0.1, 0.5, 0.9])


def random_ball(n=300, seed=2):
    rng = np.random.default_rng(seed)
    return Particles3D(rng.normal(size=(3, n)), rng.normal(size=(3, n)) / 3, 1 / n)


# ---- starts ----

def test_eddington_gives_the_plummer_distribution_function():
    _, psi, f = distribution_function(Plummer(r_max=300.0))
    e = np.array([0.2, 0.5, 0.8])
    assert f(e + psi[0] - 1) == pytest.approx(24 * np.sqrt(2) / (7 * np.pi**3) * e**3.5, rel=1e-3)


def test_eddington_with_another_mass():
    """f integrates to the density, in the potential of everything."""
    halo, disc = Hernquist(2.0, 1.0, 20.0), ExponentialDisc(0.3, 0.5)
    r, psi, f = distribution_function(halo, [disc])
    for k in (1200, 2000, 2500):
        v = np.linspace(0, np.sqrt(2 * psi[k]), 4001)
        density = np.trapezoid(4 * np.pi * v**2 * f(psi[k] - v**2 / 2), v)
        assert density == pytest.approx(halo.density(r[k]), rel=0.01)


def test_impossible_equilibrium_is_refused():
    with pytest.raises(ValueError, match="no isotropic equilibrium"):
        distribution_function(Plummer(0.01, 3.0, 20.0), [ExponentialDisc(5.0, 0.3)])


def test_plummer_velocities():
    p = sphere_particles(Plummer(r_max=60.0), 200_000)
    assert len(p) * p.mass == pytest.approx(1, rel=2e-3)
    near = np.abs(p.radius - 1) < 0.05
    sigma = p.vel[:, near].std(axis=1)
    assert sigma == pytest.approx(np.full(3, np.sqrt(1 / (6 * np.sqrt(2)))), rel=0.02)  # Jeans, isotropic
    assert np.sort(p.radius)[100_000] == pytest.approx(1.305, rel=0.01)                # half-mass radius
    assert np.abs(p.pos.mean(axis=1)).max() < 0.05 and np.abs(p.vel.mean(axis=1)).max() < 0.005


@pytest.mark.parametrize("model", [Plummer(), Hernquist(1.0, 1.0, 20.0), King(6.0, 1.0, 0.5)],
                         ids=["Plummer", "Hernquist", "King"])
def test_spheres_stay_in_equilibrium(model):
    p = sphere_particles(model, 40_000)
    sim = Simulation3D({"halo": p}, 0.02, sphere=SHELLS, device="cpu")
    before, start = sim.integrals(), spread(p.pos)
    assert -2 * before["kinetic"] / before["potential"] == pytest.approx(1, abs=0.02)
    after = sim.run(5).integrals()
    assert spread(sim.positions("halo")) == pytest.approx(start, rel=0.04)
    assert after["energy"] == pytest.approx(before["energy"], rel=2e-3)


def test_cuspy_halo_keeps_its_energy():
    """Stars pass very close to the centre, below the first shell. No recentring."""
    p = sphere_particles(Hernquist(1.0, 1.0, 20.0), 40_000, seed=1)
    sim = Simulation3D({"halo": p}, 0.02, sphere=SphereGrid(300, 40, 0.1, 4), device="cpu")
    energy = sim.integrals()["energy"]
    assert sim.run(5).integrals()["energy"] == pytest.approx(energy, rel=2e-3)


def test_disc_wider_than_its_grid():
    """The vertical speeds go on falling beyond the edge, as on a wide grid."""
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    small, wide = (disc_particles(disc, 200_000, CylinderGrid(n, 128, 45, 0.1, 0.05, 0.06, [0]), [halo])
                   for n in (76, 95))
    R = np.hypot(small.pos[0], small.pos[1])  # the same in both: same random numbers
    for low, high in ((3.0, 3.6), (3.6, 3.86), (3.9, 4.4), (4.4, 5.0)):  # the edge is at 3.87
        ring = (R > low) & (R < high)
        assert small.vel[2][ring].std() == pytest.approx(wide.vel[2][ring].std(), rel=0.15)


def test_even_number_of_planes():
    """No plane then lies at z = 0; the vertical speeds must not notice."""
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    odd, even = (disc_particles(disc, 100_000, CylinderGrid(76, 128, n, 0.1, 0.1, 0.06, [0]), [halo])
                 for n in (23, 22))
    ring = np.abs(np.hypot(odd.pos[0], odd.pos[1]) - 1) < 0.5
    assert even.vel[2][ring].std() == pytest.approx(odd.vel[2][ring].std(), rel=0.02)


def test_disc_particles_have_the_asked_shape():
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    grid = CylinderGrid(76, 96, 45, 0.1, 0.05, 0.06, [0, 2])
    p = disc_particles(disc, 200_000, grid, [halo], Q=1.3)
    R = np.hypot(p.pos[0], p.pos[1])
    assert len(p) * p.mass == pytest.approx(1)
    assert np.mean(R < 2.0) == pytest.approx(disc.enclosed_mass(2.0), abs=0.004)
    assert np.mean(np.abs(p.pos[2]) < 0.1) == pytest.approx(np.tanh(1), abs=0.005)     # sech^2
    near = np.abs(R - 2) < 0.1
    v_r = (p.pos[0] * p.vel[0] + p.pos[1] * p.vel[1])[near] / R[near]
    v_phi = p.angular_momentum[near] / R[near]
    a_r, _ = disc_field(disc, grid, [halo])
    # the field is averaged over the sech^2 thickness, as the code says
    w = np.cosh(grid.planes / 0.1) ** -2.0
    force = np.interp([1.9, 2, 2.1], grid.radii, a_r @ w / w.sum())
    omega2 = -force / [1.9, 2, 2.1]
    kappa = np.sqrt(4 * omega2[1] + 2 * (omega2[2] - omega2[0]) / 0.2)
    sigma = 1.3 * 3.36 * float(disc.surface_density(2.0)) / kappa
    assert v_r.std() == pytest.approx(sigma, rel=0.05)
    assert v_phi.std() / v_r.std() == pytest.approx(kappa / 2 / np.sqrt(omega2[1]), rel=0.05)
    v_c = 2 * np.sqrt(omega2[1])
    assert 0.8 * v_c < v_phi.mean() < v_c


def test_disc_field_is_that_of_the_disc():
    """Force in the plane against that of a thin exponential disc (Freeman 1970)."""
    from scipy.special import i0, i1, k0, k1
    disc = ExponentialDisc(1.0, 1.0, 0.02, 12.0)
    grid = CylinderGrid(95, 96, 21, 0.1, 0.02, 0.03, [0])
    a_r, a_z = disc_field(disc, grid)
    r = np.array([1.0, 2.0, 4.0])
    y = r / 2
    v2 = 2 * y**2 * (i0(y) * k0(y) - i1(y) * k1(y))
    assert -np.interp(r, grid.radii, a_r[:, 10]) * r == pytest.approx(v2, rel=0.03)
    # just above the disc the pull is 2 pi Sigma
    assert -np.interp(1.0, grid.radii, a_z[:, -1]) == pytest.approx(2 * np.pi * disc.surface_density(1.0), rel=0.12)
    assert a_z[:, ::-1] == pytest.approx(-a_z, abs=1e-5)


def test_disc_field_from_any_grid():
    """The axisymmetric part of a grid with many harmonics is that of a grid with one."""
    disc = ExponentialDisc()
    a, b = (disc_field(disc, CylinderGrid(60, 64, 21, 0.12, 0.05, 0.06, m)) for m in ([0], [0, 1, 2, 3]))
    assert a[0] == pytest.approx(b[0], abs=1e-5) and a[1] == pytest.approx(b[1], abs=1e-5)


# ---- integration ----

def test_particles3d_round_trip(tmp_path):
    p = random_ball(10)
    p.time = 2.5
    p.save(tmp_path / "p.npz")
    q = Particles3D.load(tmp_path / "p.npz")
    assert np.array_equal(p.pos, q.pos) and np.array_equal(p.vel, q.vel) and (q.mass, q.time) == (0.1, 2.5)
    assert p.angular_momentum == pytest.approx(np.cross(p.pos, p.vel, axis=0)[2])
    assert p.radius == pytest.approx(np.linalg.norm(p.pos, axis=0))


def test_refusals():
    p, grid = random_ball(10), CylinderGrid(20, 32, 9, harmonics=[0])
    for components, options in (({"halo": p}, dict(cylinder=grid)), ({"disc": p}, dict(cylinder=grid, recentre=0.1)),
                                ({"halo": p}, dict(sphere=SHELLS, rigid=Plummer(), recentre=0.1)),
                                ({"a": p, "b": Particles3D(p.pos, p.vel, p.mass, 1.0)}, dict(sphere=SHELLS))):
        with pytest.raises(ValueError):
            Simulation3D(components, 0.01, **options)


def test_first_velocities_come_back():
    parts = {"disc": random_ball(200), "halo": random_ball(200, 5)}
    grid = CylinderGrid(40, 32, 21, 0.1, 0.1, 0.2, range(3))
    out = Simulation3D(parts, 0.05, grid, SHELLS, double=True).particles()
    for name, p in parts.items():
        assert out[name].vel == pytest.approx(p.vel, abs=1e-12)
        assert out[name].pos == pytest.approx(p.pos, abs=1e-15)


def test_one_step_by_hand():
    parts, dt = {"disc": random_ball(200), "halo": random_ball(200, 5)}, 0.05
    grid = CylinderGrid(40, 32, 21, 0.1, 0.1, 0.2, range(3))
    sim = Simulation3D(parts, dt, grid, SHELLS, double=True)
    a = sim._read()[0]
    sim.step()
    for name, p in parts.items():
        assert sim.positions(name) == pytest.approx(p.pos + dt * (p.vel + dt / 2 * a[name]), abs=1e-10)


def test_orbit_in_a_rigid_halo():
    halo, r = Hernquist(4.0, 2.0, 30.0), 2.0
    v = float(halo.circular_speed(r))
    tilt = np.array([[np.cos(0.5)], [0], [np.sin(0.5)]])
    star = Particles3D(r * tilt, np.array([[0], [v], [0]]), 0.0)
    turn = 2 * np.pi * r / v
    end = Simulation3D({"halo": star}, turn / 1000, sphere=SphereGrid(1000, 40, 0.1, 0), rigid=halo,
                       double=True).run(turn).particles()["halo"]
    assert end.pos == pytest.approx(star.pos, abs=0.01) and end.vel == pytest.approx(star.vel, abs=0.01)


def test_energy_in_a_rigid_halo():
    """The energy of light stars is that of their orbits, and does not change."""
    halo = Plummer(10.0, 1.0, 30.0)
    pos, vel = np.array([[1.0, 0.0], [0.0, 2.0], [0.2, 0.0]]), np.array([[0.0, 1.0], [1.2, 0.0], [0.0, 0.5]])
    grid, m = CylinderGrid(40, 32, 21, 0.15, 0.1, 0.1, [0]), 1e-9
    exact = m * (0.5 * np.sum(vel**2) + halo.potential(np.linalg.norm(pos, axis=0)).sum())
    for name in ("disc", "halo"):  # on the cylinder and on the shells
        sim = Simulation3D({name: Particles3D(pos, vel, m)}, 0.005, grid, SphereGrid(1000, 40, 0.1, 0), rigid=halo,
                           double=True)
        for _ in range(8):
            assert sim.integrals()["energy"] == pytest.approx(exact, rel=1e-3)
            sim.run(sim.time + 0.5)


def test_each_mass_is_felt_once():
    """Stars of a disc and of a halo, some of the disc's off its grid: total pull against the direct sum."""
    rng = np.random.default_rng(4)
    r, phi = rng.uniform(0.5, 2, 400), rng.uniform(0, 2 * np.pi, 400)
    flat = np.stack([r * np.cos(phi), r * np.sin(phi), rng.uniform(-0.3, 0.3, 400)])
    flat[2, ::4] += 4 * np.sign(flat[2, ::4])  # above and below the grid, mixed in every block
    way = rng.normal(size=(3, 400))
    round_ = way / np.linalg.norm(way, axis=0) * rng.uniform(7, 9, 400)
    probes = np.array([[0.1, 0.05, 0.0], [0.0, 0.0, -0.1], [14.0, 3.0, 5.0], [0.0, -16.0, 1.0]]).T
    parts = {"disc": Particles3D(flat, 0 * flat, 1 / 400), "halo": Particles3D(round_, 0 * round_, 3 / 400),
             "low": Particles3D(probes, 0 * probes, 0.0), "high": Particles3D(probes, 0 * probes, 0.0)}
    grid = CylinderGrid(60, 64, 41, 0.12, 0.05, 0.05, range(8))
    sim = Simulation3D(parts, 0.01, grid, SphereGrid(1500, 40, 0.1, 10), flat=("disc", "low"), double=True)
    assert sim.disc_mass.sum() == pytest.approx(0.75)
    a = sim._read()[0]
    pos, mass = np.hstack([flat, round_]), np.repeat([1 / 400, 3 / 400], 400)
    d = pos[:, None] - probes[:, :, None]
    exact = (mass * d / np.sqrt((d**2).sum(axis=0)) ** 3).sum(axis=2)
    scale = np.linalg.norm(exact, axis=0)
    for name in ("low", "high"):  # two routes for the same field
        assert (np.linalg.norm(a[name] - exact, axis=0) / scale)[2:].max() < 0.005
        assert np.linalg.norm(a[name] - exact, axis=0)[:2].max() < 0.02


def test_disc_needs_the_axisymmetric_harmonic():
    with pytest.raises(ValueError, match="harmonic 0"):
        disc_particles(ExponentialDisc(), 100, CylinderGrid(30, 32, 9, harmonics=[2]))


def test_leapfrog_is_second_order():
    halo = Hernquist(4.0, 2.0, 30.0)
    star = Particles3D(np.array([[2.0], [0], [0.3]]), np.array([[0.1], [0.8], [0.2]]), 0.0)
    ends = [Simulation3D({"halo": star}, dt, sphere=SphereGrid(2000, 40, 0.1, 0), rigid=halo, double=True)
            .run(4).particles()["halo"].pos[0, 0] for dt in (0.1, 0.05, 0.025)]
    assert (ends[0] - ends[1]) / (ends[1] - ends[2]) == pytest.approx(4, rel=0.2)


def test_disc_star_that_leaves_the_cylinder():
    """It passes to the shells: its mass leaves the grid, and it is felt from there everywhere.

    Test stars have no mass, since a star alone on the shells also attracts itself.
    """
    grid = CylinderGrid(30, 32, 9, 0.2, 0.1, 0.1, [0, 1, 2])  # half height 0.4
    inside, above = np.array([1.0, 0.0, 0.1]), np.array([1.0, 0.5, 2.0])
    probes = np.array([[0.4, -0.5, 0.2], [-1.0, 0.3, 6.0]]).T  # in the cylinder, above it
    r = np.linalg.norm(probes, axis=0)
    for star, on_grid in ((inside, 2.0), (above, 0.0)):
        parts = {"disc": Particles3D(star[:, None], np.zeros((3, 1)), 2.0),
                 "probe": Particles3D(probes, np.zeros((3, 2)), 0.0)}
        sim = Simulation3D(parts, 0.01, grid, SphereGrid(2000, 40, 0.1, 8), flat=("disc", "probe"),
                           rigid=Hernquist(4.0, 2.0, 30.0), double=True)
        assert sim.disc_mass.sum() == pytest.approx(on_grid)
        d = star[:, None] - probes
        exact = 2 * d / np.linalg.norm(d, axis=0) ** 3 + Hernquist(4.0, 2.0, 30.0).radial_force(r) * probes / r
        found = sim._read()[0]["probe"]
        # one probe reads the coarse grid when the star is on it too: only its shells are exact
        for k in (0, 1) if on_grid == 0 else (1,):
            assert found[:, k] == pytest.approx(exact[:, k], abs=0.01)


def test_centre_follows_a_moving_cluster():
    p, drift = sphere_particles(Plummer(), 20_000), np.array([[0.5], [-0.3], [0.2]])
    still, moving = (Simulation3D({"halo": Particles3D(p.pos + s, p.vel + v, p.mass)}, 0.02, sphere=SHELLS,
                                  recentre=0.1, double=True) for s, v in ((0, 0), (0.7, drift)))
    assert moving.centre == pytest.approx(still.centre + 0.7, abs=1e-3)
    still.run(4), moving.run(4)
    assert moving.centre - still.centre == pytest.approx(0.7 + 4 * drift[:, 0], abs=0.12)
    assert spread(moving.positions("halo")) == pytest.approx(spread(still.positions("halo")), rel=0.01)


def test_single_double_and_restart(tmp_path):
    parts = {"disc": random_ball(500), "halo": random_ball(500, 5)}
    grid = CylinderGrid(40, 32, 21, 0.1, 0.1, 0.2, range(3))
    a, b = (Simulation3D(parts, 0.02, grid, SHELLS, double=d).run(1).particles() for d in (True, False))
    half = Simulation3D(parts, 0.02, grid, SHELLS, double=True).run(0.5).particles()
    c = Simulation3D(half, 0.02, grid, SHELLS, double=True).run(1).particles()
    for name in parts:
        assert np.median(np.abs(a[name].pos - b[name].pos)) < 1e-5
        assert np.median(np.abs(a[name].pos - c[name].pos)) < 1e-9 and c[name].time == pytest.approx(1)


def test_energy_is_that_of_the_pairs():
    p = random_ball(300)
    parts = Simulation3D({"disc": p}, 0.01, CylinderGrid(60, 64, 121, 0.1, 0.1, 0.3, range(32), "plummer"),
                         double=True).integrals()
    d2 = ((p.pos[:, :, None] - p.pos[:, None]) ** 2).sum(axis=0) + 0.3**2
    pairs = -0.5 * p.mass**2 * np.sum(d2**-0.5)
    assert parts["potential"] == pytest.approx(pairs, rel=0.01)
    assert parts["kinetic"] == pytest.approx(0.5 * p.mass * np.sum(p.vel**2), rel=1e-6)
    assert parts["angular_momentum"] == pytest.approx(p.mass * np.cross(p.pos, p.vel, axis=0).sum(axis=1), rel=1e-6)


def test_disc_in_live_halo_stays_in_equilibrium():
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    grid = CylinderGrid(62, 96, 41, 0.12, 0.05, 0.06, [0])
    parts = {"disc": disc_particles(disc, 40_000, grid, [halo], Q=1.5),
             "halo": sphere_particles(halo, 80_000, [disc])}
    sim = Simulation3D(parts, 0.04, grid, SphereGrid(200, 60, 0.1, 2), recentre=0.2, device="cpu")
    size = lambda x: np.quantile(np.hypot(x[0], x[1]), [0.2, 0.5, 0.8])
    before, first, thick = sim.integrals(), size(parts["disc"].pos), parts["disc"].pos[2].std()
    after, last = sim.run(6).integrals(), sim.positions("disc")
    assert -2 * before["kinetic"] / before["potential"] == pytest.approx(1, abs=0.02)
    assert after["energy"] == pytest.approx(before["energy"], rel=1e-3)
    assert after["angular_momentum"][2] == pytest.approx(before["angular_momentum"][2], rel=2e-3)
    assert size(last) == pytest.approx(first, rel=0.04)
    assert last[2].std() == pytest.approx(thick, rel=0.1)
