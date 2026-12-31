"""Run a simulation described by a TOML file and write its movie and figures."""

import time
import tomllib
from importlib import resources
from pathlib import Path

import numpy as np
from PIL import Image

from . import gpu
from .cluster import Cluster
from .cylinder import CylinderGrid
from .equilibrium import ExponentialDisc, Hernquist, King, disc_particles, sphere_particles
from .figures import plot_cluster, plot_diagnostics
from .grid import PolarGrid
from .models import KuzminToomre, Logarithmic
from .particles import cold_disc, cool_disc
from .plotting import Movie, density_map, render, render_edge, render_galaxy, render_stars
from .simulation import Simulation
from .simulation3d import Simulation3D
from .sphere import SphereGrid

# default values for each type of simulation; the keys are those of the .toml files
DEFAULTS = {
    "disc": {
        "disc": dict(particles=1_000_000, start="cool", Q=1.2, mass=1.0, scale=1.0, radius=5.0, seed=1),
        "grid": dict(rings=150, spokes=192, unit=0.05, softening=0.1, harmonics=8),
        "time": dict(step=0.04, end=100.0, frame=0.4),
        "picture": dict(half_width=4.0, size=720),
    },
    "galaxy": {
        "disc": dict(particles=500_000, mass=1.0, scale=1.0, height=0.1, radius=5.0, Q=1.2, seed=1),
        "halo": dict(particles=1_000_000, mass=8.0, scale=6.0, radius=30.0),
        "grid": dict(rings=84, spokes=128, planes=45, unit=0.1, dz=0.05, softening=0.06, harmonics=8,
                     shells=300, degree=4),
        "time": dict(step=0.04, end=100.0, frame=0.4),
        "picture": dict(half_width=4.0, size=720),
    },
    "cluster": {
        "cluster": dict(stars=2000, depth=6.0, core=0.3, masses="kroupa", softening=1e-3, seed=1),
        "time": dict(end=100.0, frame=0.25),
        "picture": dict(half_width=2.5, size=720),
    },
}


def demo_path(name):
    """Path of a demonstration file shipped with the package."""
    return resources.files("gx3d") / "demos" / f"{name}.toml"


def demo_names():
    return sorted(p.name[:-5] for p in (resources.files("gx3d") / "demos").iterdir()
                  if p.name.endswith(".toml"))


def load_config(path):
    """Read a TOML file and fill in the defaults. Unknown keys are errors."""
    with open(path, "rb") as f:
        given = tomllib.load(f)
    config = {"name": given.pop("name", Path(path).stem), "type": given.pop("type", "disc")}
    if config["type"] not in DEFAULTS:
        raise ValueError(f"type must be one of {', '.join(DEFAULTS)}")
    if config["type"] == "disc":
        config["halo"] = given.pop("halo", None)
    for section, defaults in DEFAULTS[config["type"]].items():
        values = given.pop(section, {})
        unknown = set(values) - set(defaults)
        if unknown:
            raise ValueError(f"[{section}]: unknown key(s) {', '.join(sorted(unknown))}")
        config[section] = defaults | values
    if given:
        raise ValueError(f"unknown section(s) {', '.join(sorted(given))}")
    if config["type"] == "disc" and config["disc"]["start"] not in ("cool", "cold"):
        raise ValueError('[disc]: start must be "cool" or "cold"')
    if config["type"] == "cluster" and config["cluster"]["masses"] not in ("kroupa", "equal"):
        raise ValueError('[cluster]: masses must be "kroupa" or "equal"')
    return config


def build(config, threads=None, device="auto"):
    """Make the simulation that a configuration describes, on the fastest device by default."""
    maker = {"disc": _build_disc, "galaxy": _build_galaxy, "cluster": _build_cluster}[config["type"]]
    make = maker(config, threads)
    # a cluster shares its work between the processor and the card by itself
    return gpu.fastest(make) if device == "auto" and config["type"] != "cluster" else make(device)


def _harmonics(value):
    return range(value + 1) if isinstance(value, int) else value


def _build_galaxy(config, threads):
    """A thick disc in a live halo."""
    d, h, g = config["disc"], config["halo"], config["grid"]
    disc = ExponentialDisc(d["mass"], d["scale"], d["height"], d["radius"])
    halo = Hernquist(h["mass"], h["scale"], h["radius"])
    grid = CylinderGrid(g["rings"], g["spokes"], g["planes"], g["unit"], g["dz"], g["softening"],
                        _harmonics(g["harmonics"]))
    shells = SphereGrid(g["shells"], 2 * h["radius"], g["unit"], g["degree"])
    components = {"disc": disc_particles(disc, d["particles"], grid, [halo], d["Q"], d["seed"]),
                  "halo": sphere_particles(halo, h["particles"], [disc], d["seed"] + 1)}
    return lambda device: Simulation3D(components, config["time"]["step"], grid, shells, threads=threads,
                                       recentre=5 * config["time"]["step"], device=device)


def kroupa_masses(n, rng, low=0.1, high=8.0):
    """Star masses drawn from Kroupa's (2001) law: slope -1.3, then -2.3 above 0.5."""
    table = np.geomspace(low, high, 4000)
    law = np.where(table < 0.5, (table / 0.5) ** -1.3, (table / 0.5) ** -2.3)
    held = np.append(0, np.cumsum((law[1:] + law[:-1]) / 2 * np.diff(table)))
    return np.interp(rng.uniform(size=n), held / held[-1], table)


def _build_cluster(config, threads):
    """A King cluster; the masses do not depend on the position at the start."""
    c = config["cluster"]
    stars = sphere_particles(King(c["depth"], 1.0, c["core"]), c["stars"], seed=c["seed"])
    mass = np.ones(c["stars"])
    if c["masses"] == "kroupa":
        mass = kroupa_masses(c["stars"], np.random.default_rng(c["seed"]))
    mass /= mass.sum()
    pos = stars.pos - (stars.pos * mass).sum(axis=1)[:, None]
    vel = stars.vel - (stars.vel * mass).sum(axis=1)[:, None]
    return lambda device: Cluster(pos, vel, mass, c["softening"], threads=threads, device=device)


def _build_disc(config, threads):
    """A flat disc, with a rigid halo or none."""
    d, g = config["disc"], config["grid"]
    grid = PolarGrid(g["rings"], g["spokes"], g["unit"], g["softening"], _harmonics(g["harmonics"]))
    disc = KuzminToomre(d["mass"], d["scale"], g["softening"])
    halo = Logarithmic(**config["halo"]) if config["halo"] else None
    total = disc + halo if halo else disc
    if d["start"] == "cold":
        if halo:
            raise ValueError("a cold start takes no halo")
        particles = cold_disc(disc, d["particles"], r_max=d["radius"], seed=d["seed"])
    else:
        particles = cool_disc(disc, total, d["particles"], d["Q"], d["radius"], d["seed"])
    return lambda device: Simulation(particles, grid, config["time"]["step"], rigid=halo, threads=threads,
                                     device=device)


class Diagnostics:
    """Run callback: relative amplitude of each harmonic, energy, angular momentum."""

    def __init__(self, integrals_every=10):
        self.integrals_every = integrals_every
        self.times, self.amplitudes, self.integrals = [], [], []

    def __call__(self, sim):
        if isinstance(sim, Simulation3D):
            mass, grid = sim.disc_mass.sum(axis=2), sim.cylinder
            coefficients = np.fft.rfft(mass, axis=1)[:, grid.harmonics].T
        else:
            mass, grid = sim.surface_mass, sim.grid
            coefficients = grid.analyse(mass)
        self.amplitudes.append(np.abs(coefficients.sum(axis=1)) / mass.sum())
        if len(self.times) % self.integrals_every == 0:
            now = sim.integrals()
            if np.ndim(now["angular_momentum"]):
                now["angular_momentum"] = now["angular_momentum"][2]
            self.integrals.append(now)
        self.times.append(sim.time)


class ClusterDiagnostics:
    """Run callback: radii that hold given fractions of the mass, and the energy."""

    FRACTIONS = (0.05, 0.2, 0.5, 0.8)

    def __init__(self):
        self.times, self.radii, self.segregation, self.energy = [], [], [], []

    def __call__(self, sim):
        self.times.append(sim.time)
        self.radii.append(sim.lagrangian_radii(self.FRACTIONS))
        order = np.argsort(sim.mass)
        tenth = max(len(order) // 10, 1)
        self.segregation.append([sim.lagrangian_radii([0.5], order[-tenth:])[0],
                                 sim.lagrangian_radii([0.5], order[: 5 * tenth])[0]])
        self.energy.append(sim.energy())


class _Artist:
    """Draws one simulation, always with the same brightness scale."""

    def __init__(self, config):
        self.type, self.half_width = config["type"], config["picture"]["half_width"]
        self.peaks = None

    def __call__(self, sim, size, smooth=1.5):
        if self.type == "cluster":
            pos = sim.pos - sim.centre()[:, None]
            return render_stars(pos, sim.mass, self.half_width, size, turn=0.05 * sim.time)
        if self.type == "disc":
            return render(sim, self.half_width, size, smooth)
        pos, mass = sim.positions("disc"), sim.mass["disc"]
        return render_galaxy(pos, mass, self.half_width, size, smooth, self._levels(pos, mass))

    def _levels(self, pos, mass):
        if self.peaks is None:
            class Stars:
                x, y = pos[0], pos[1]
            Stars.mass = mass
            self.peaks = (np.percentile(density_map(Stars, self.half_width, 720), 99.9),
                          render_edge(pos, mass, self.half_width, 720)[1])
        return self.peaks


def _where(sim):
    return gpu.card() if sim.device == "gpu" else f"{sim.threads} processor threads"


def run_config(path, out=None, threads=None, movie=True, log=print, device="auto"):
    """Run a configuration file. Returns the output directory."""
    config = load_config(path)
    out = Path(out or config["name"])
    out.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    sim = build(config, threads, device)
    timing, end, cluster = config["time"], config["time"]["end"], config["type"] == "cluster"
    log(f"{config['name']}: {len(sim):,} particles, {_where(sim)}, t = 0 .. {end:g}")
    diagnostics, artist = ClusterDiagnostics() if cluster else Diagnostics(), _Artist(config)
    size, half_width = config["picture"]["size"], config["picture"]["half_width"]
    # the 2D movie keeps the brightness of its first image, its stills adapt theirs
    draw = None if config["type"] == "disc" else lambda s: artist(s, size)
    film = Movie(out / "film.mp4", half_width, size, draw=draw) if movie else None
    poses, wanted = [], list(np.linspace(0, end, 6))

    def callback(s):
        diagnostics(s)
        if film:
            film(s)
        while wanted and s.time >= wanted[0] - 0.5 * timing["frame"]:
            poses.append(artist(s, 600))
            log(f"  t = {s.time:6.1f}   {time.perf_counter() - clock:6.1f} s")
            wanted.pop(0)

    sim.run(end, timing["frame"], callback)
    if film:
        log(f"  {film.close()}")
    Image.fromarray(np.vstack([np.hstack(poses[i:i + 3]) for i in (0, 3)])).save(out / "evolution.png")
    Image.fromarray(artist(sim, 1600, smooth=2.5)).save(out / "image.png")
    if cluster:
        plot_cluster(diagnostics, out / "diagnostic.png")
        np.savez(out / "final.npz", pos=sim.pos, vel=sim.vel, mass=sim.mass, time=sim.time)
    else:
        grid = sim.cylinder if config["type"] == "galaxy" else sim.grid
        plot_diagnostics(diagnostics, grid.harmonics, out / "diagnostic.png")
        if config["type"] == "galaxy":
            for name, particles in sim.particles().items():
                particles.save(out / f"final_{name}.npz")
        else:
            sim.particles().save(out / "final.npz")
    log(f"  done in {time.perf_counter() - clock:.1f} s, results in {out}/")
    return out
