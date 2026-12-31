"""The graphics card against the processor. A real card, or one emulated by Mesa's "lavapipe"."""

import numpy as np
import pytest

import gx3d
from gx3d import (Cluster, CylinderGrid, ExponentialDisc, Hernquist, KuzminToomre, Logarithmic, Particles, Particles3D,
                  Plummer, PolarGrid, Simulation, Simulation3D, SphereGrid, checks, disc_particles, gpu, runner,
                  sphere_particles)

needs_card = pytest.mark.skipif(gpu._adapter() is None, reason="no graphics card, real or emulated")


def gap(a, b):
    return np.sqrt(((a - b) ** 2).sum(axis=0))


@needs_card
@pytest.mark.parametrize("symmetry, harmonics, halo", [(1, range(9), True), (2, [2, 4], True), (1, [0, 3], False)])
def test_flat_disc(symmetry, harmonics, halo):
    disc, halo = KuzminToomre(softening=0.2), Logarithmic(0.6, 1.0) if halo else None
    p = gx3d.cool_disc(disc, disc + (halo or Logarithmic(0.1)), 5000)
    grid = PolarGrid(40, 64, 0.1, 0.2, harmonics, symmetry)  # small: some stars leave it
    a, b = (Simulation(p, grid, 0.04, rigid=halo, device=d).run(2) for d in ("cpu", "gpu"))
    assert (b.device, b.time, len(b)) == ("gpu", 2, 5000) and (p.radius > grid.edge).any()
    assert b.surface_mass == pytest.approx(a.surface_mass, abs=1e-6)
    assert np.abs(a.particles().x - b.particles().x).max() < 1e-4
    assert np.abs(a.particles().vy - b.particles().vy).max() < 1e-4
    assert b.integrals()["energy"] == pytest.approx(a.integrals()["energy"], rel=1e-5)


@needs_card
@pytest.mark.parametrize("n", [1, 63, 64, 65, 1000])
def test_any_number_of_particles(n):
    x, y, vx, vy = np.random.default_rng(1).normal(size=(4, n))
    p, grid = Particles(x, y, vx, vy, 1 / n), PolarGrid(60, 32, 0.1, 0.3, range(4))
    a, b = (Simulation(p, grid, 0.04, device=d).run(0.4) for d in ("cpu", "gpu"))
    assert np.abs(a.particles().x - b.particles().x).max() < 1e-5
    q, shells = Particles3D(np.stack([x, y, vx]), np.stack([vy, x, y]) / 3, 1 / n), SphereGrid(80, 20, 0.1, 2)
    a, b = (Simulation3D({"halo": q}, 0.04, sphere=shells, device=d).run(0.4) for d in ("cpu", "gpu"))
    assert gap(a.positions("halo"), b.positions("halo")).max() < 1e-4


CASES = {
    "disc alone": (("disc",), dict(cylinder=True)),
    "disc partly off its grid": (("disc",), dict(cylinder=True, sphere=4, thick=12)),
    "disc in a rigid halo": (("disc",), dict(cylinder=True, sphere=4, rigid=Hernquist(8.0, 6.0, 30.0))),
    "sphere": (("halo",), dict(sphere=4)),
    "round": (("halo",), dict(sphere=0)),
    "high degree": (("halo",), dict(sphere=6)),
    "disc in a live halo": (("disc", "halo"), dict(cylinder=True, sphere=4, recentre=0.2)),
}


@needs_card
@pytest.mark.parametrize("case", CASES)
def test_galaxy(case):
    names, options = CASES[case]
    disc, halo = ExponentialDisc(1.0, 1.0, 0.1, 5.0), Hernquist(8.0, 6.0, 30.0)
    cylinder = CylinderGrid(56, 64, 25, 0.12, 0.06, 0.07, range(5))
    parts = {"disc": disc_particles(disc, 5000, cylinder, [halo], Q=1.2),
             "halo": sphere_particles(halo, 8000, [disc], seed=2)}
    parts["halo"].pos *= np.array([[1.2], [1.0], [0.8]])  # every harmonic takes part
    parts = {k: parts[k] for k in names}
    options = dict(options)
    if "disc" in parts:
        parts["disc"].pos[2] *= options.pop("thick", 1)
    if "cylinder" in options:
        options["cylinder"] = cylinder
    if "sphere" in options:
        options["sphere"] = SphereGrid(150, 60, 0.1, options["sphere"])
    a, b = (Simulation3D(parts, 0.04, device=d, **options).run(1) for d in ("cpu", "gpu"))
    assert b.centre == pytest.approx(a.centre, abs=1e-5)
    assert b.disc_mass == pytest.approx(a.disc_mass, abs=1e-6)
    for name, state in b.particles().items():
        far = gap(state.pos, a.particles()[name].pos)
        assert np.median(far) < 3e-6 and np.quantile(far, 0.99) < 1e-4
    assert b.integrals()["energy"] == pytest.approx(a.integrals()["energy"], rel=2e-5)


@needs_card
def test_stars_below_the_first_shell():
    pos = np.random.default_rng(0).normal(size=(3, 300)) * 0.03
    p, grid = Particles3D(pos, 0 * pos, 1 / 300), SphereGrid(30, 10.0, 0.5, 4)
    assert (p.radius < grid.radii[1]).mean() > 0.5
    a, b = (Simulation3D({"halo": p}, 0.002, sphere=grid, device=d).run(0.04) for d in ("cpu", "gpu"))
    assert gap(a.positions("halo"), p.pos).max() > 1e-3
    assert gap(a.positions("halo"), b.positions("halo")).max() < 1e-5


@needs_card
def test_steps_can_be_taken_in_any_portions():
    """Reading the state or stopping changes nothing; odd numbers swap the sorted copies."""
    p, shells = sphere_particles(Plummer(), 3000), SphereGrid(100, 30, 0.1, 2)
    a = Simulation3D({"halo": p}, 0.04, sphere=shells, recentre=0.2, device="gpu")
    b = Simulation3D({"halo": p}, 0.04, sphere=shells, recentre=0.2, device="gpu")
    a.step(9)
    for n in (1, 3, 2, 3):
        b.step(n)
        b.positions("halo"), b.centre
    assert a.time == b.time
    assert gap(a.positions("halo"), b.positions("halo")).max() < 1e-4
    assert np.median(gap(a.positions("halo"), p.pos)) < 0.5  # stars come back in their first order


@needs_card
def test_sums_have_no_ceiling():
    """All stars in one cell: 32-bit fixed-point sums would overflow."""
    n = 300_000
    p = Particles(np.full(n, 0.5), np.full(n, 0.2), np.zeros(n), np.zeros(n), 1.0)
    sim = Simulation(p, PolarGrid(30, 32, 0.1, 0.3, [1]), 1e-9, device="gpu")
    sim.step(1)
    assert sim.surface_mass.sum() == pytest.approx(n, rel=1e-6)
    assert sim.surface_mass.max() > n / 4


@needs_card
def test_modes_on_the_card():
    assert checks.validate_cold(device="gpu")


@needs_card
@pytest.mark.parametrize("n", [100, 1500, 5000])
def test_cluster_pull(n):
    p = sphere_particles(Plummer(), n)
    p.pos[:, 1] = p.pos[:, 0] + 1e-6  # a very close pair
    mass = np.random.default_rng(0).uniform(0.5, 2, n) / n
    c = Cluster(p.pos, p.vel, mass, device="cpu")
    exact, card = np.vstack([c._acc, c._jerk, c.potential]).T, gpu.StarsOnCard(mass, c.softening)
    size = lambda a: np.sqrt((a**2).sum(axis=1))
    for active in (np.arange(n), np.array([0, n - 1, 7])):  # 5000 stars take two rounds
        found = card.pull(active, p.pos, p.vel)
        for part in (slice(0, 3), slice(3, 6), slice(6, 7)):
            error = size((found - exact[active])[:, part]) / size(exact[active][:, part])
            assert np.median(error) < 1e-6 and error.max() < 1e-4


@needs_card
def test_cluster_shares_its_work():
    p = sphere_particles(Plummer(), 1500)
    c = Cluster(p.pos, p.vel, p.mass, device="gpu")
    calls, pull = [], c._card.pull
    c._card.pull = lambda active, *rest: calls.append(len(active)) or pull(active, *rest)
    c.large = 1500 * 50  # large blocks on the card, small ones on the processor
    energy, alone = c.energy(), Cluster(p.pos, p.vel, p.mass, device="cpu").run(1)
    assert c.run(1).energy() == pytest.approx(energy, rel=1e-5)
    assert calls and min(calls) > 50
    assert np.median(gap(c.pos, alone.pos)) < 1e-5 and c.pairs == pytest.approx(alone.pairs, rel=0.02)


def test_choice(monkeypatch):
    monkeypatch.setattr(gpu, "name", lambda: "Card")
    assert gpu.pick("auto", False, 1000, 100) == "gpu"
    assert gpu.pick("auto", False, 10, 100) == "cpu"
    assert gpu.pick("auto", True, 1000, 100) == "cpu"
    monkeypatch.setattr(gpu, "name", lambda: None)
    assert gpu.pick("auto", False, 1000, 100) == "cpu"


@pytest.mark.parametrize("slow", ["cpu", "gpu"])
def test_the_faster_one_is_kept(monkeypatch, slow):
    import time

    class Fake:
        def __init__(self, device):
            self.device = device

        def step(self, n):
            time.sleep(0.02 if self.device == slow else 0)
    monkeypatch.setattr(gpu, "name", lambda: "Card")
    assert gpu.fastest(Fake).device != slow
    monkeypatch.setattr(gpu, "name", lambda: None)
    assert gpu.fastest(Fake).device == "cpu"


def test_without_a_card(monkeypatch):
    monkeypatch.setattr(gpu, "_adapter", lambda: None)
    gpu._device.cache_clear()
    assert gpu.name() is None
    with pytest.raises(ValueError, match="no usable graphics card"):
        gpu.Program()
    gpu._device.cache_clear()


@needs_card
def test_run_on_the_card(tmp_path):
    config, said = tmp_path / "small.toml", []
    config.write_text('type = "galaxy"\n[disc]\nparticles = 3000\n[halo]\nparticles = 3000\n[grid]\nrings = 60\n'
                      'spokes = 32\n[time]\nend = 0.4\n')
    out = runner.run_config(config, tmp_path / "out", movie=False, log=said.append, device="gpu")
    assert (out / "final_disc.npz").exists() and gpu.card() in said[0]
