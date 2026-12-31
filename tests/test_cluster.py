"""Star clusters: direct sums and the Hermite scheme."""

import numpy as np
import pytest

from gx3d import Cluster, King, Plummer, sphere_particles


def random_stars(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(3, n)), rng.normal(size=(3, n)), rng.uniform(0.5, 2, n) / n


def test_pull_jerk_and_potential_against_the_definition():
    pos, vel, mass = random_stars()
    c = Cluster(pos, vel, mass, softening=0.1)
    d, v = pos[:, None] - pos[:, :, None], vel[:, None] - vel[:, :, None]
    r2 = (d**2).sum(axis=0) + 0.01
    pull = mass * d * r2**-1.5
    assert c._acc == pytest.approx(pull.sum(axis=2))
    assert c._jerk == pytest.approx((mass * (v * r2**-1.5 - 3 * (d * v).sum(axis=0) * r2**-2.5 * d)).sum(axis=2))
    phi = -(mass * r2**-0.5)
    np.fill_diagonal(phi, 0)
    assert c.potential == pytest.approx(phi.sum(axis=1))
    assert c.energy() == pytest.approx(0.5 * (mass * (vel**2).sum(axis=0)).sum() + 0.5 * (mass * phi.sum(axis=1)).sum())


def test_two_stars_follow_kepler():
    e = 0.9
    pos = np.array([[(1 + e) / 2, -(1 + e) / 2], [0, 0], [0, 0]])
    speed = np.sqrt((1 - e) / (1 + e)) / 2
    pair = Cluster(pos, np.array([[0, 0], [speed, -speed], [0, 0]]), 0.5, softening=0, accuracy=0.002)
    energy = pair.energy()
    pair.run(12.5)  # two orbits, 4 pi = 12.566
    assert energy == pytest.approx(-0.125)
    assert pair.energy() == pytest.approx(energy, rel=1e-5)
    # 0.066 before the end of the second orbit, close to apocentre
    assert np.abs(pair.pos[0] - pos[0]).max() < 0.003 and np.abs(pair.pos[1]).max() < 0.02


def test_three_stars_draw_an_eight():
    """Chenciner & Montgomery (2000): back to the start after 6.32591398, positions swapped after a third."""
    x, v = np.array([0.97000436, -0.24308753, 0.0]), np.array([-0.93240737, -0.86473146, 0.0])
    pos, vel = np.stack([x, -x, 0 * x], axis=1), np.stack([-v / 2, -v / 2, v], axis=1)
    c = Cluster(pos, vel, 1.0, softening=0, accuracy=1e-3, longest=1 / 256)
    c.run(1619 / 256)  # 6.32421875
    late = 6.32591398 - 1619 / 256
    assert c.pos + late * c.vel == pytest.approx(pos, abs=2e-5)


def test_scheme_is_of_fourth_order():
    """All stars at the same fixed step: half the step, a sixteenth of the error."""
    pos, vel, mass = random_stars(20)
    ends = []
    for step in (1 / 64, 1 / 128, 1 / 256):
        c = Cluster(pos, vel, mass, softening=0.5, accuracy=1e4, longest=step)
        c._dt[:] = step
        ends.append(c.run(1).pos)
        assert np.all(c._dt == step)
    ratio = np.linalg.norm(ends[0] - ends[1]) / np.linalg.norm(ends[1] - ends[2])
    assert ratio == pytest.approx(16, rel=0.2)


def test_error_falls_fast_with_the_accuracy():
    pos, vel, mass = random_stars(30)
    drift = []
    for eta in (0.04, 0.01):
        c = Cluster(pos, vel, mass, softening=0.05, accuracy=eta)
        start = c.energy()
        drift.append(abs(c.run(2).energy() / start - 1))
    assert drift[1] < drift[0] / 4 and drift[1] < 1e-7


def test_cluster_conserves_energy_and_momentum():
    p = sphere_particles(King(5.0, 1.0, 0.3), 500)
    c = Cluster(p.pos, p.vel, p.mass)
    energy, push = c.energy(), (c.mass * c.vel).sum(axis=1)
    c.run(3)
    assert c.energy() == pytest.approx(energy, rel=1e-5)
    assert (c.mass * c.vel).sum(axis=1) == pytest.approx(push, abs=1e-6)
    assert np.all(np.log2(c._dt) % 1 == 0) and c._dt.max() <= c.longest  # steps are powers of two
    assert np.all(c._t == 3)


def test_threads_and_stops_do_not_change_the_result():
    p, seen = sphere_particles(Plummer(), 700), []
    one = Cluster(p.pos, p.vel, p.mass, threads=1).run(0.5)
    many = Cluster(p.pos, p.vel, p.mass).run(0.5, 0.125, lambda c: seen.append(c.time))
    assert seen == [0, 0.125, 0.25, 0.375, 0.5]
    assert np.abs(one.pos - many.pos).max() < 1e-9
    assert one.pairs == many.pairs >= 700**2


def test_run_wants_multiples_of_the_longest_step():
    pos, vel, mass = random_stars()
    for until, every in ((0.3, None), (1.0, 0.1)):
        with pytest.raises(ValueError, match="multiple"):
            Cluster(pos, vel, mass, softening=0.1).run(until, every)


def test_centre_and_radii():
    p = sphere_particles(Plummer(), 5000)
    shift = np.array([[3.0], [-2.0], [1.0]])
    c = Cluster(p.pos + shift, p.vel, p.mass)
    assert c.centre() == pytest.approx(shift[:, 0], abs=0.06)
    # Plummer: M(r) = r^3 / (1 + r^2)^(3/2)
    x = np.array([0.1, 0.5]) * c.mass.sum()
    expected = (x ** (-2 / 3) - 1) ** -0.5
    assert c.lagrangian_radii([0.1, 0.5]) == pytest.approx(expected, rel=0.06)
    heavy = np.argsort(p.radius)[:1000]
    assert c.lagrangian_radii([1.0], heavy)[0] == pytest.approx(np.sort(p.radius)[999], abs=0.1)


def test_unequal_masses_sink():
    """Radii count mass, not stars."""
    pos = np.array([[1.0, 2.0, 3.0, 4.0] + [0.0] * 8, [0.0] * 12, [0.0] * 4 + list(np.linspace(-0.01, 0.01, 8))])
    c = Cluster(pos, np.zeros((3, 12)), [1.0, 1.0, 1.0, 3.0] + [1e-9] * 8, softening=0.1)
    c.centre = lambda: np.zeros(3)
    assert c.lagrangian_radii([0.5])[0] == pytest.approx(3.0, abs=1e-6)


def test_first_step_of_a_star_whose_pulls_cancel():
    """Its acceleration is zero, or a rounding error: neither says anything about the step."""
    pos = np.array([[-1.0, 0.0, 1.0], [0.0] * 3, [0.0] * 3])
    vel = np.array([[0.0] * 3, [-0.5, 0.1, 0.5], [0.0] * 3])
    for tiny in (0.0, 1e-15):
        pos[0, 1] = tiny
        for speed in (0.0, 0.1):  # at rest, nothing ever changes there
            vel[1, 1] = speed
            c = Cluster(pos, vel, 1 / 3, softening=0.01)
            assert c._dt.min() > 1e-3
            assert c._dt[1] >= c._dt[0] / 4
            assert c.run(0.25).pairs < 10_000 and c._dt.min() > 1e-3


def test_pair_released_at_rest():
    """The pull does not change at first, but the stars fall on each other in 1e-3."""
    pos = np.array([[-0.005, 0.005], [0.0, 0.0], [0.0, 0.0]])
    c = Cluster(pos, 0 * pos, 0.5, softening=1e-3)
    energy = c.energy()
    assert c._dt.max() < 1e-4
    assert c.run(1 / 16).energy() == pytest.approx(energy, rel=1e-3)


def test_star_that_nothing_pulls():
    c = Cluster(np.zeros((3, 1)), np.array([[1.0], [0.0], [2.0]]), 1.0).run(0.5)
    assert c.pos[:, 0] == pytest.approx([0.5, 0, 1]) and c.pairs < 20
