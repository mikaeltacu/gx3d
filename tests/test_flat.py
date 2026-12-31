"""Polar grid, particle loops and time integration in 2D."""

import math

import numpy as np
import pytest

from gx3d import (Isochrone, KuzminToomre, LinearModes, Logarithmic, LogSpirals, Particles, PolarGrid, Simulation,
                  checks, cold_disc, cool_disc, fit_modes, gpu, kernels, warm_disc)


def small_grid(**options):
    return PolarGrid(**(dict(n_r=60, n_phi=64, unit=0.1, softening=0.3, harmonics=range(32)) | options))


def random_particles(n=300, seed=0):
    x, y, vx, vy = np.random.default_rng(seed).normal(size=(4, n))
    return Particles(x, y, 0.3 * vx, 0.3 * vy, mass=1 / n)


def lay_down(x, y, grid, exact=True, threads=1):
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    if not exact:
        x, y = x.astype("f4"), y.astype("f4")
    ring, spoke = np.empty_like(x), np.empty_like(x)
    counts = kernels.deposit(x, y, ring, spoke, grid.unit, grid.alpha, grid.n_r, grid.n_phi, grid.n_sector,
                             exact, threads)
    return counts, ring, spoke


# ---- grid ----

def test_geometry():
    grid = PolarGrid(50, 64, unit=0.1, symmetry=2, harmonics=[2])
    ratio = (grid.radii[2:] + 0.1) / (grid.radii[1:-1] + 0.1)
    assert ratio == pytest.approx(np.exp(2 * np.pi / 64))
    assert (grid.radii[0], grid.n_sector) == (0, 32)
    assert grid.edge == pytest.approx(0.1 * (np.exp(2 * np.pi * 49 / 64) - 1))


@pytest.mark.parametrize("options", [dict(n_phi=63), dict(harmonics=[]), dict(harmonics=[-1]), dict(harmonics=[32]),
                                     dict(symmetry=2, harmonics=[1]), dict(symmetry=3, harmonics=[3])])
def test_grid_refuses_nonsense(options):
    with pytest.raises(ValueError):
        small_grid(**options)


def test_field_equals_direct_sum():
    grid = small_grid()
    mass = np.zeros((grid.n_r, grid.n_phi))
    sources = [(5, 3, 1.0), (20, 40, 0.5), (0, 0, 0.2)]
    x, y = grid.radii[:, None] * np.cos(grid.angles), grid.radii[:, None] * np.sin(grid.angles)
    expected, potential = np.zeros((*x.shape, 2)), np.zeros_like(x)
    for i, j, m in sources:
        mass[i, j] = m
        dx, dy = x[i, j] - x, y[i, j] - y
        d2 = dx**2 + dy**2 + grid.softening**2
        expected += m * np.stack([dx, dy], -1) / d2[..., None] ** 1.5
        potential -= m / np.sqrt(d2)
    # only the Nyquist harmonic is missing
    assert np.abs(grid.acceleration(mass)[:, :-1] - expected).max() < 2e-3
    assert np.abs(grid.potential(mass)[:, :-1] - potential).max() < 2e-3
    for field in (grid.acceleration(mass), grid.potential(mass)):
        assert np.array_equal(field[:, 0], field[:, -1])


def test_only_the_chosen_harmonics_attract():
    grid = small_grid(harmonics=[0, 3])
    mass = np.random.default_rng(0).uniform(size=(grid.n_r, grid.n_phi))
    waves = np.abs(np.fft.rfft(grid.potential(mass)[:, :-1], axis=1)).max(axis=0)
    assert set(np.flatnonzero(waves > 1e-9 * waves.max())) == {0, 3}


def test_disc_force_matches_theory():
    disc = KuzminToomre(softening=0.2)
    grid = PolarGrid(150, 128, unit=0.05, softening=0.2, harmonics=[0])
    p = cold_disc(disc, 300_000, r_max=60)
    force = grid.acceleration(lay_down(p.x, p.y, grid)[0] * p.mass)[:, 0, 0]
    inside = (grid.radii > 0.3) & (grid.radii < 3)
    assert np.allclose(force[inside], disc.radial_force(grid.radii[inside]), rtol=0.01)


# ---- loops ----

def test_fast_logarithm_and_angle():
    x = np.geomspace(1e-6, 1e6, 20001).astype("f4")
    log = np.array([kernels._log(v) for v in x])
    assert np.abs(log - np.log(x.astype(float))).max() < 1.5e-6
    small = 1 + np.geomspace(1e-5, 1, 2001).astype("f4")
    exact = np.log(small.astype(float))
    assert np.abs(np.array([kernels._log(v) for v in small]) - exact).max() < 2e-7
    a = np.linspace(0, 2 * np.pi, 5001)[:-1] + 1e-4
    c, s = (3 * np.cos(a)).astype("f4"), (3 * np.sin(a)).astype("f4")
    turn = np.array([kernels._turn(q, p) for p, q in zip(c, s)])
    assert np.abs(turn - a / (2 * np.pi)).max() < 2e-7
    zero = np.float32(0)
    assert kernels._turn(zero, zero) == 0


@pytest.mark.parametrize("exact", [True, False])
def test_mass_shared_between_four_points(exact):
    grid = small_grid()
    r, phi = 0.1 * np.expm1(grid.alpha * 7.25), grid.alpha * 63.4  # between the last spoke and the first
    counts, ring, spoke = lay_down(r * math.cos(phi), r * math.sin(phi), grid, exact)
    assert (ring[0], spoke[0]) == pytest.approx((7.25, 63.4), abs=1e-4)
    expected = np.zeros_like(counts)
    expected[7, 63], expected[7, 0], expected[8, 63], expected[8, 0] = 0.45, 0.3, 0.15, 0.1
    assert counts == pytest.approx(expected, abs=1e-4)


def test_sector_folds_the_disc():
    whole, half = small_grid(harmonics=[2]), small_grid(harmonics=[2], symmetry=2)
    p = random_particles(1000)
    a, b = lay_down(p.x, p.y, whole)[0], lay_down(p.x, p.y, half)[0]
    assert b == pytest.approx(a[:, :32] + a[:, 32:])


def test_particles_outside_the_grid_leave_no_mass():
    grid = small_grid(n_r=20)
    inside, outside = 0.999 * grid.edge, 1.001 * grid.edge
    assert lay_down([inside, outside], [0, 0], grid)[0].sum() == pytest.approx(1)


@pytest.mark.parametrize("n", [1, 511, 512, 513, 1537])
def test_every_particle_counts_whatever_the_block(n):
    p, grid = random_particles(n), small_grid(n_r=90)
    for threads in (1, 2):
        assert lay_down(p.x, p.y, grid, False, threads)[0].sum() == pytest.approx(n, rel=1e-5)


def test_interpolation_is_exact_for_a_bilinear_field():
    grid = small_grid()
    i, j = np.arange(grid.n_r)[:, None], np.arange(grid.n_phi + 1)
    field = np.stack([2 + 3 * i + 0.5 * j, 1 - i * j / 50.0], axis=-1)
    u, s = np.array([0.5, 10.25, 40.0]), np.array([0.1, 31.5, 62.9])
    r = grid.unit * np.expm1(grid.alpha * u)
    out = kernels.interpolate(r * np.cos(grid.alpha * s), r * np.sin(grid.alpha * s), field, grid.unit, grid.alpha,
                              grid.n_r, grid.n_phi)
    assert out[:, 0] == pytest.approx(2 + 3 * u + 0.5 * s)
    assert out[:, 1] == pytest.approx(1 - u * s / 50)
    far = np.array([2 * grid.edge])
    assert not kernels.interpolate(far, far, field, grid.unit, grid.alpha, grid.n_r, grid.n_phi).any()


def test_spiral_transform_against_its_definition():
    p, m, side, step = random_particles(500), 3, 5, 0.4
    r, phi = p.radius, np.arctan2(p.y, p.x)
    expected = [np.exp(1j * m * (phi + k * step * np.log(r))).mean() for k in range(-side, side + 1)]
    for threads in (1, 3):
        assert kernels.log_spirals(p.x, p.y, m, side, step, threads) == pytest.approx(np.array(expected))


# ---- modes ----

def test_spiral_recorder_finds_a_pitch():
    ln_r = np.linspace(-1, 1, 400)
    p = Particles.from_polar(np.exp(ln_r), -1.5 * ln_r, 0 * ln_r, 0 * ln_r, 1.0)

    class Frozen:
        time, threads = 4.0, 1

        def positions(self):
            return p.x, p.y
    spirals = LogSpirals(m=2)
    spirals(Frozen())
    times, values = spirals.arrays()
    assert (times[0], values.shape) == (4.0, (1, 61))
    assert spirals.tan_pitch[np.argmax(np.abs(values[0]))] == pytest.approx(1.5)
    assert np.abs(values[0]).max() == pytest.approx(1)


def test_fit_recovers_two_modes():
    t = np.arange(0, 40, 0.5)
    rng = np.random.default_rng(0)
    shapes = rng.normal(size=(2, 30)) + 1j * rng.normal(size=(2, 30))
    omega = np.array([0.6 + 0.2j, 0.4 + 0.1j])
    wave = np.exp(1j * np.outer(t, omega.real) + np.outer(t, omega.imag))
    fit = fit_modes(t, wave @ shapes, [0.55 + 0.25j, 0.45 + 0.05j], 5, 35)
    assert fit.omega == pytest.approx(omega, abs=1e-6)
    assert fit.residual < 1e-10
    assert np.abs(fit.shapes / (shapes * wave[10][:, None]) - 1).max() < 1e-4  # shapes at the start of the fit
    assert "0.6000+0.2000i" in str(fit)


def test_published_mode_of_the_cold_disc():
    assert checks.validate_cold(device="cpu")


def test_mode_of_the_warm_disc():
    assert checks.validate_warm(device="cpu")


def test_checks_can_fail():
    assert not checks._report("wrong mode", 0.5 + 0.2j, 0.5 + 0.23j, 0.1)
    assert not checks._report("wrong mode", 0.5 + 0.2j, 0.4 + 0.2j, 0.1)


def test_linear_theory_gives_the_published_mode_of_the_warm_disc():
    """Kalnajs (1978): 0.59 + 0.21i without softening. The rest checks convergence."""
    omega = LinearModes(0).solve()
    assert omega == pytest.approx(0.59 + 0.21j, abs=0.01)
    finer = LinearModes(0, functions=28, scale=0.6, resonances=12).solve()
    assert abs(finer - omega) < 2e-3


def test_softening_slows_the_mode_as_stored():
    assert LinearModes(0.05).solve() == pytest.approx(0.4669 + 0.1330j, abs=2e-4)
    with pytest.raises(ValueError, match="no growing mode"):
        LinearModes(0.5).solve(0.05 + 0.5j)


def test_kick_is_the_gradient_of_the_mode():
    theory = LinearModes(0.1)
    omega = theory.solve(0.40 + 0.10j)
    r, shape = theory.potential(omega)
    phi = lambda x, y: ((np.interp(np.hypot(x, y), r, shape.real) + 1j * np.interp(np.hypot(x, y), r, shape.imag))
                        * ((x + 1j * y) / np.hypot(x, y)) ** 2).real
    x, y, h = np.array([0.7, -0.4, 1.2]), np.array([0.2, 0.9, -1.1]), 0.02
    p = theory.excite(Particles(x, y, np.zeros(3), np.zeros(3), 1.0), omega, amplitude=1.0)
    assert p.vx == pytest.approx(-(phi(x + h, y) - phi(x - h, y)) / (2 * h), abs=0.01)
    assert p.vy == pytest.approx(-(phi(x, y + h) - phi(x, y - h)) / (2 * h), abs=0.01)
    assert np.abs(shape).max() == pytest.approx(1)


# ---- time integration ----

def test_mass_and_momentum():
    sim = Simulation(random_particles(), small_grid(n_r=90), 0.02)
    assert sim.surface_mass.sum() == pytest.approx(1)
    a = sim._acceleration()
    # same weights for the mass and for the force: no net force
    assert np.abs(a.mean(axis=0)).max() < 1e-3 * np.abs(a).mean()


def test_first_velocities_come_back():
    """Velocities are kept half a step behind; the caller must not see it."""
    p = random_particles()
    state = Simulation(p, small_grid(), 0.05, rigid=Logarithmic(), double=True).particles()
    assert state.vx == pytest.approx(p.vx, abs=1e-12) and state.vy == pytest.approx(p.vy, abs=1e-12)
    assert state.x == pytest.approx(p.x, abs=1e-15)


def test_one_step_by_hand_in_double():
    p, halo, dt = random_particles(50), Logarithmic(0.8, 0.5), 0.05
    sim = Simulation(p, small_grid(), dt, rigid=halo, double=True)
    a = sim._acceleration()
    half = p.vx + dt / 2 * a[:, 0], p.vy + dt / 2 * a[:, 1]
    sim.step()
    assert sim.time == pytest.approx(dt)
    x, y = sim.positions()
    # the rigid force is tabulated: hence the tolerance
    assert x == pytest.approx(p.x + dt * half[0], abs=1e-5) and y == pytest.approx(p.y + dt * half[1], abs=1e-5)


def test_circular_orbit_in_a_rigid_halo():
    halo, r = Logarithmic(1.0, 0.5), 2.0
    v = float(halo.circular_speed(r))
    p = Particles(*np.array([[r], [0.0], [0.0], [v]]), mass=0.0)
    turn = 2 * np.pi * r / v
    end = Simulation(p, small_grid(), turn / 1000, rigid=halo, double=True).run(turn).particles()
    assert (end.x[0], end.y[0]) == pytest.approx((r, 0), abs=2e-3)
    assert end.vy[0] == pytest.approx(v, abs=1e-3)


def test_outside_the_grid_the_disc_is_a_point():
    grid = small_grid(n_r=30)
    p = Particles(np.array([0.1, 3 * grid.edge]), np.zeros(2), np.zeros(2), np.zeros(2), mass=0.5)
    a = Simulation(p, grid, 0.01, double=True)._acceleration()[1]
    d2 = (3 * grid.edge) ** 2 + grid.softening**2
    assert a == pytest.approx([-0.5 * 3 * grid.edge / d2**1.5, 0], rel=1e-9)  # it does not attract itself
    rigid_disc = Simulation(p, small_grid(n_r=30, harmonics=[2]), 0.01, double=True)
    assert np.abs(rigid_disc._acceleration()[1]).max() == 0  # without m = 0, the rigid part stands for the disc


def test_single_and_double_precision_agree():
    p = random_particles()
    a, b = (Simulation(p, small_grid(), 0.02, double=d, device="cpu").run(1.0).particles() for d in (False, True))
    assert np.abs(a.x - b.x).max() < 1e-4


def test_threads_and_calls_do_not_change_the_result():
    p = random_particles(5000)
    one = Simulation(p, small_grid(), 0.02, threads=1).run(0.5).particles()
    two = Simulation(p, small_grid(), 0.02, threads=2)
    for _ in range(25):
        two.step()
    assert np.abs(one.x - two.particles().x).max() < 1e-4


def test_symmetric_sector_equals_full_disc():
    disc = KuzminToomre(softening=0.3)
    half = cold_disc(disc, 3000, symmetry=2)
    full = Particles(*(np.concatenate([a, -a]) for a in (half.x, half.y, half.vx, half.vy)), mass=half.mass / 2)
    a = Simulation(half, small_grid(harmonics=[2, 4], symmetry=2), 0.02, rigid=disc, double=True).run(2)
    b = Simulation(full, small_grid(harmonics=[2, 4]), 0.02, rigid=disc, double=True).run(2)
    assert np.abs(a.particles().x - b.particles().x[: len(half)]).max() < 1e-9


def test_energy_and_angular_momentum_are_conserved():
    disc, halo = KuzminToomre(softening=0.15), Logarithmic(0.6, 1.0)
    p = cool_disc(disc, disc + halo, 100_000, Q=1.5)
    sim = Simulation(p, PolarGrid(130, 128, unit=0.05, softening=0.15), 0.02, rigid=halo, device="cpu")
    before, after = sim.integrals(), sim.run(10).integrals()
    assert after["energy"] == pytest.approx(before["energy"], rel=2e-4)
    assert after["angular_momentum"] == pytest.approx(before["angular_momentum"], rel=2e-4)


def test_energy_is_that_of_the_pairs():
    p, eps = random_particles(200), 0.3
    parts = Simulation(p, small_grid(n_r=90, softening=eps), 0.02, rigid=Logarithmic(), double=True).integrals()
    kinetic = 0.5 * p.mass * np.sum(p.vx**2 + p.vy**2)
    d2 = (p.x[:, None] - p.x) ** 2 + (p.y[:, None] - p.y) ** 2 + eps**2
    pairs = -0.5 * p.mass**2 * np.sum(d2**-0.5) + p.mass * Logarithmic().potential(p.radius).sum()
    assert parts["kinetic"] == pytest.approx(kinetic, rel=1e-9)
    assert parts["potential"] == pytest.approx(pairs, abs=1.5e-3)
    assert parts["energy"] == pytest.approx(parts["kinetic"] + parts["potential"])
    assert parts["angular_momentum"] == pytest.approx(p.mass * p.angular_momentum.sum())


def test_energy_of_a_particle_that_leaves_the_grid():
    """A star on a wide orbit crosses the grid edge twice."""
    halo = Logarithmic(1.0, 0.5)
    p = Particles(*np.array([[3.0], [0.0], [0.0], [1.8]]), mass=0.0)
    sim = Simulation(p, small_grid(n_r=40), 0.01, rigid=halo, double=True)
    energy = lambda s: 0.5 * (s.vx**2 + s.vy**2)[0] + halo.potential(s.radius)[0]
    start, far = energy(sim.particles()), 0
    for _ in range(40):
        state = sim.run(sim.time + 1).particles()
        far = max(far, state.radius[0])
        assert energy(state) == pytest.approx(start, abs=1e-3)
    assert far > 1.3 * sim.grid.edge


def test_leapfrog_is_second_order():
    p = Particles(*np.array([[1.0], [0.0], [0.1], [0.4]]), mass=0.0)
    ends = [Simulation(p, small_grid(harmonics=[2]), dt, rigid=KuzminToomre(), double=True).run(8).particles().x[0]
            for dt in (0.04, 0.02, 0.01)]
    assert (ends[0] - ends[1]) / (ends[1] - ends[2]) == pytest.approx(4, rel=0.2)


def test_restart_continues_the_run(tmp_path):
    disc, p = KuzminToomre(softening=0.3), random_particles(1000)
    whole = Simulation(p, small_grid(), 0.02, rigid=disc, double=True).run(2)
    half = Simulation(p, small_grid(), 0.02, rigid=disc, double=True).run(1)
    half.particles().save(tmp_path / "state.npz")
    again = Simulation(Particles.load(tmp_path / "state.npz"), small_grid(), 0.02, rigid=disc, double=True).run(2)
    assert again.time == pytest.approx(2)
    assert np.abs(again.particles().x - whole.particles().x).max() < 1e-6


def test_callback_times():
    times = []
    Simulation(random_particles(), small_grid(), 0.05).run(1.0, 0.25, lambda s: times.append(s.time))
    assert times == pytest.approx([0, 0.25, 0.5, 0.75, 1.0])


def test_device_choice():
    p = random_particles()
    assert Simulation(p, small_grid(), 0.02).device == "cpu"  # too few particles for a card
    with pytest.raises(ValueError, match="device"):
        Simulation(p, small_grid(), 0.02, device="tpu")
    with pytest.raises(ValueError, match="32 bits"):
        Simulation(p, small_grid(), 0.02, device="gpu", double=True)


def test_isochrone_modes_need_the_isochrone():
    """Without self-gravity (m = 0 only, replaced by the model) the warm disc stays put."""
    p = warm_disc(2**14)
    end = Simulation(p, small_grid(harmonics=[2]), 0.05, rigid=Isochrone(), device="cpu").run(5).particles()
    assert np.quantile(end.radius, [0.2, 0.5, 0.8]) == pytest.approx(np.quantile(p.radius, [0.2, 0.5, 0.8]), rel=0.02)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_one_step_by_hand(device):
    """Inside the grid and outside, where the disc is a point mass."""
    if device == "gpu" and gpu._adapter() is None:
        pytest.skip("no graphics card, real or emulated")
    p, dt = random_particles(400), 0.05
    p = Particles(4 * p.x, 4 * p.y, p.vx, p.vy, 1 / 400)
    grid = small_grid(n_r=40)
    assert 20 < (p.radius > grid.edge).sum() < 380
    sim = Simulation(p, grid, dt, rigid=Logarithmic(1.0, 0.5), device=device)
    a = sim._acceleration()
    sim.step()
    assert sim.positions()[0] == pytest.approx(p.x + dt * (p.vx + dt / 2 * a[:, 0]), abs=3e-6)
    assert sim.positions()[1] == pytest.approx(p.y + dt * (p.vy + dt / 2 * a[:, 1]), abs=3e-6)
