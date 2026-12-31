"""Files, command line, diagnostics, pictures and movies."""

import tomllib

import numpy as np
import pytest
from PIL import Image

from gx3d import Cluster, Particles, PolarGrid, Simulation, cli, plotting, runner
from gx3d.plotting import Movie, density_map, render, render_edge, render_galaxy, render_stars

SMALL = {
    "disc": '[disc]\nparticles = 20000\n[time]\nend = 2.0\n[halo]\nspeed = 0.5\n',
    "galaxy": '[disc]\nparticles = 5000\n[halo]\nparticles = 5000\n[grid]\nrings = 60\nspokes = 32\n[time]\nend = 0.8\n',
    "cluster": '[cluster]\nstars = 200\n[time]\nend = 1.0\n'}


@pytest.mark.parametrize("kind", SMALL)
def test_run_from_file(tmp_path, kind):
    config = tmp_path / f"{kind}.toml"
    config.write_text(f'type = "{kind}"\n' + SMALL[kind])
    out = runner.run_config(config, tmp_path / kind, movie=False, log=lambda _: None)
    files = {f.name for f in out.iterdir()}
    assert {"image.png", "evolution.png", "diagnostic.png"} <= files and "film.mp4" not in files
    assert {"disc": {"final.npz"}, "galaxy": {"final_disc.npz", "final_halo.npz"}, "cluster": {"final.npz"}}[kind] <= files
    if kind == "disc":
        end = Particles.load(out / "final.npz")
        assert end.time == pytest.approx(2.0) and len(end) == 20000


@pytest.mark.parametrize("text, word", [
    ('[disc]\nparticules = 3\n', "particules"), ('[bulge]\nmass = 3\n', "bulge"), ('type = "gas"\n', "type"),
    ('[disc]\nstart = "warm"\n', "start"), ('type = "cluster"\n[cluster]\nmasses = "heavy"\n', "masses"),
    ('type = "cluster"\n[halo]\nmass = 1.0\n', "halo")])
def test_wrong_files_are_refused(tmp_path, text, word):
    (tmp_path / "wrong.toml").write_text(text)
    with pytest.raises(ValueError, match=word):
        runner.load_config(tmp_path / "wrong.toml")


def test_defaults_and_values(tmp_path):
    (tmp_path / "mine.toml").write_text('type = "galaxy"\n[disc]\nQ = 2.0\n')
    config = runner.load_config(tmp_path / "mine.toml")
    assert (config["name"], config["disc"]["Q"], config["halo"]["mass"]) == ("mine", 2.0, 8.0)
    assert runner.DEFAULTS["galaxy"]["disc"]["Q"] == 1.2  # not changed by the file


def test_every_demo_is_valid():
    assert set(runner.demo_names()) == {"amas", "barre", "barre3d", "spirale"}
    for name in runner.demo_names():
        config = runner.load_config(runner.demo_path(name))
        assert config["name"] == name and config["time"]["end"] > 0


def test_cold_start_takes_no_halo(tmp_path):
    (tmp_path / "a.toml").write_text('[disc]\nstart = "cold"\nparticles = 300\n[halo]\nspeed = 1.0\n')
    with pytest.raises(ValueError, match="halo"):
        runner.build(runner.load_config(tmp_path / "a.toml"))


def test_star_masses_follow_kroupa():
    m = runner.kroupa_masses(400_000, np.random.default_rng(0))
    assert 0.1 <= m.min() and m.max() <= 8
    for low, high, slope in ((0.12, 0.45, -1.3), (0.55, 3.0, -2.3)):
        edges = np.geomspace(low, high, 9)
        density = np.histogram(m, edges)[0] / np.diff(edges)
        assert np.polyfit(np.log(edges[1:] * edges[:-1]) / 2, np.log(density), 1)[0] == pytest.approx(slope, abs=0.06)


def test_cluster_starts_at_rest():
    config = {"type": "cluster", "cluster": dict(runner.DEFAULTS["cluster"]["cluster"], stars=300)}
    c = runner.build(config)
    assert isinstance(c, Cluster) and c.mass.sum() == pytest.approx(1) and c.mass.std() > 0
    assert (c.mass * c.pos).sum(axis=1) == pytest.approx(np.zeros(3), abs=1e-12)
    assert (c.mass * c.vel).sum(axis=1) == pytest.approx(np.zeros(3), abs=1e-12)


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["demo", "barre", "--copy"]) == 0
    assert tomllib.loads((tmp_path / "barre.toml").read_text())["name"] == "barre"
    (tmp_path / "barre.toml").write_text("edited")
    with pytest.raises(SystemExit, match="already here"):
        cli.main(["demo", "barre", "--copy"])
    assert (tmp_path / "barre.toml").read_text() == "edited"
    (tmp_path / "tiny.toml").write_text('type = "cluster"\n' + SMALL["cluster"])
    assert cli.main(["run", "tiny.toml", "--no-movie", "--out", "there", "--device", "cpu", "--threads", "1"]) == 0
    assert (tmp_path / "there" / "image.png").exists() and "1 processor threads" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="gx3d: "):
        cli.main(["run", "missing.toml"])
    with pytest.raises(SystemExit):
        cli.main(["demo", "unknown"])


def test_validate_and_bench_commands(monkeypatch, capsys):
    from gx3d import checks, gpu
    monkeypatch.setattr(gpu, "name", lambda: None)
    monkeypatch.setattr(checks, "validate_cold", lambda device: True)
    monkeypatch.setattr(checks, "validate_warm", lambda device: device == "cpu")
    assert cli.main(["validate"]) == 0
    monkeypatch.setattr(checks, "validate_warm", lambda device: False)
    assert cli.main(["validate"]) == 1
    assert cli.main(["bench", "--particles", "3e3"]) == 0
    assert capsys.readouterr().out.count("ns per particle and step") >= 4


# ---- diagnostics ----

def test_amplitude_of_a_known_wave():
    grid = PolarGrid(40, 64, 0.1, 0.3, range(4))
    phi = 2 * np.pi * (np.arange(6400) + 0.5) / 6400
    phi = phi - 0.2 / 2 * np.sin(2 * phi)  # density 1 + 0.2 cos 2 phi
    p = Particles(np.cos(phi), np.sin(phi), 0 * phi, 0 * phi, 1 / 6400)
    d = runner.Diagnostics()
    sim = Simulation(p, grid, 0.01)
    d(sim), d(sim)
    assert d.amplitudes[0] == pytest.approx([1, 0, 0.1, 0], abs=5e-3)
    assert len(d.integrals) == 1 and d.integrals[0]["energy"] < 0  # integrals once in ten calls


def test_cluster_diagnostics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 100))
    x[:, 90:] *= 0.1  # the ten heaviest are at the centre
    c = Cluster(x, 0 * x, np.append(np.ones(90), 5 * np.ones(10)) / 140, softening=0.1)
    d = runner.ClusterDiagnostics()
    d(c)
    heavy, light = d.segregation[0]
    assert heavy < 0.4 < light and list(d.radii[0]) == sorted(d.radii[0]) and d.energy[0] == c.energy()


# ---- pictures ----

def test_density_map_places_particles():
    p = Particles(np.array([1.5, 1.5, -9.0]), np.array([1.0, 1.0, 0.0]), np.zeros(3), np.zeros(3), 0.5)
    image = density_map(p, half_width=2.0, size=40, smooth=0)
    assert np.argwhere(image > 0).tolist() == [[10, 35]]  # y up, x to the right
    assert image[10, 35] == pytest.approx(2 * 0.5 / 0.1**2)
    assert density_map(p, 2.0, 40).sum() * 0.1**2 == pytest.approx(1, rel=1e-3)


def test_pictures():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(3, 20000)) * np.array([[1], [1], [0.1]])
    p = Particles(pos[0], pos[1], pos[0], pos[1], 1.0)
    above = render(p, 4.0, 200)
    assert above.shape == (200, 200, 3) and above.dtype == np.uint8
    assert above[90:110, 90:110].mean() > 5 * above[:20, :20].mean()
    side, peak = render_edge(pos, 1.0, 4.0, 200)
    assert side.shape == (50, 200, 3) and peak > 0
    assert side[25, 100].mean() > 3 * side[2, 100].mean()
    assert render_galaxy(pos, 1.0, 4.0, 200).shape == (250, 200, 3)
    stars = render_stars(np.array([[1.0], [0.0], [-1.0]]), np.ones(1), 2.0, 100)
    assert np.unravel_index(stars.sum(axis=2).argmax(), (100, 100)) == (75, 75)
    turned = render_stars(np.array([[1.0], [0.0], [-1.0]]), np.ones(1), 2.0, 100, turn=np.pi)
    assert np.unravel_index(turned.sum(axis=2).argmax(), (100, 100))[1] in (24, 25)


@pytest.mark.parametrize("kind", ["mp4", "gif"])
def test_movies(tmp_path, monkeypatch, kind):
    if kind == "gif":
        monkeypatch.setattr(plotting, "_find_ffmpeg", lambda: None)
    elif not plotting._find_ffmpeg():
        pytest.skip("no ffmpeg")
    p = Particles(*np.random.default_rng(0).normal(size=(4, 2000)) / 3, mass=1 / 2000)
    film = Movie(tmp_path / "film.mp4", size=96)
    Simulation(p, PolarGrid(40, 32, 0.1, 0.3, range(3)), 0.05).run(0.4, 0.1, film)
    path = film.close()
    assert path.suffix == f".{kind}" and path.stat().st_size > 500
    if kind == "gif":
        assert Image.open(path).n_frames == 5

