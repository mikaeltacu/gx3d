"""Self-contained validation and speed measurement."""

import time

import numba
import numpy as np

from . import gpu
from .analysis import LogSpirals, fit_modes
from .cylinder import CylinderGrid
from .equilibrium import ExponentialDisc, Hernquist, disc_particles, sphere_particles
from .grid import PolarGrid
from .isochrone import LinearModes, warm_disc
from .models import Isochrone, KuzminToomre
from .particles import cold_disc
from .simulation import Simulation
from .simulation3d import Simulation3D
from .sphere import SphereGrid

SOFTENING = 0.367879
PUBLISHED = 0.540 + 0.158j  # linear theory, from GALAXY's p2d example


def cold_disc_run(particles=15000, dt=0.02, until=62.4, **options):
    """Growth of the dominant m = 2 mode of the cold Kuzmin-Toomre disc."""
    disc = KuzminToomre(softening=SOFTENING)
    grid = PolarGrid(93, 128, unit=0.1, softening=SOFTENING, harmonics=[2], symmetry=2)
    sim = Simulation(cold_disc(disc, particles, symmetry=2), grid, dt, rigid=disc, **options)
    spirals = LogSpirals(m=2)
    sim.run(until, 0.8, spirals)
    return sim, spirals


def warm_disc_run(softening, orbits=2**16, seed=1, threads=None, device="auto"):
    """Mode of the warm isochrone disc: (linear theory, GX3D) at this softening."""
    theory = LinearModes(softening)
    expected = theory.solve(0.59 + 0.21j if softening < 0.08 else 0.40 + 0.10j)
    n_phi = 512 if softening < 0.015 else 256
    n_r = int(np.log1p(5.1 / 0.05) * n_phi / (2 * np.pi)) + 2
    grid = PolarGrid(n_r, n_phi, unit=0.05, softening=softening, harmonics=[2], symmetry=2)
    start = theory.excite(warm_disc(2 * orbits, seed=seed), expected)
    sim, spirals = Simulation(start, grid, 0.05, rigid=Isochrone(), threads=threads,
                             device=device), LogSpirals()
    size = lambda: np.abs(spirals.values[-1][20:56]).max()
    sim.run(0.5, 0.5, spirals)
    while size() < 0.02 and sim.time < 70:  # stop before the mode saturates
        sim.run(sim.time + 0.5)
        spirals(sim)
    guesses = [expected, 0.8 * expected.real + 0.7j * expected.imag]
    fit = fit_modes(*spirals.arrays(), guesses, 10, sim.time - 0.5, slice(20, 56))
    return expected, fit.omega[np.argmin(np.abs(fit.omega - expected))]


def validate_cold(tolerance=0.02, device="auto"):
    _, spirals = cold_disc_run(device=device)
    fit = fit_modes(*spirals.arrays(), [0.5 + 0.2j, 0.4 + 0.14j], 10.4, 62.4, slice(20, 56))
    return _report("cold Kuzmin-Toomre disc", PUBLISHED, fit.omega[np.argmax(fit.omega.imag)], tolerance)


def validate_warm(tolerance=0.1, device="auto"):
    return _report("warm isochrone disc, softening 0.05", *warm_disc_run(0.05, device=device),
                   tolerance)


def validate():
    """Compare two measured modes with linear theory, on each device; True if all agree."""
    good = []
    for device in ["cpu"] + ["gpu"] * (gpu.name() is not None):
        print(f"-- on the {'graphics card, ' + gpu.name() if device == 'gpu' else 'processor'}")
        good += [validate_cold(device=device), validate_warm(device=device)]
    return all(good)


def _report(name, theory, omega, tolerance):
    error = (omega.real / theory.real - 1, omega.imag / theory.imag - 1)
    good = max(map(abs, error)) < tolerance
    print(f"{name}\n  linear theory  omega = {theory:.4f}\n  GX3D           omega = {omega:.4f}   "
          f"({100 * error[0]:+.1f} %, {100 * error[1]:+.1f} %)   {'OK' if good else 'FAILED'}")
    return good


def bench(particles):
    """Print the time per particle and per step, on the processor and on the graphics card."""
    disc = KuzminToomre(softening=SOFTENING)
    grid = PolarGrid(93, 128, unit=0.1, softening=SOFTENING, harmonics=[2], symmetry=2)
    start = cold_disc(disc, particles, symmetry=2)
    order = np.random.default_rng(0).permutation(len(start))  # evolved discs are not sorted
    for name in ("x", "y", "vx", "vy"):
        setattr(start, name, getattr(start, name)[order])
    print("flat disc, one harmonic")
    _bench(lambda **options: Simulation(start, grid, 0.02, rigid=disc, **options), particles)

    thick, halo = ExponentialDisc(), Hernquist(8.0, 6.0, 30.0)
    cylinder = CylinderGrid(84, 128, 45, 0.1, 0.05, 0.06)
    parts = {"disc": disc_particles(thick, particles // 3, cylinder, [halo]),
             "halo": sphere_particles(halo, particles - particles // 3, [thick])}
    print("disc in a live halo, 3D")
    _bench(lambda **options: Simulation3D(parts, 0.04, cylinder, SphereGrid(300, 60, 0.1, 4),
                                          recentre=0.2, **options), particles)


def _bench(make, particles):
    most = numba.config.NUMBA_NUM_THREADS
    cases = [(f"{n:3d} threads", dict(device="cpu", threads=n)) for n in sorted({1, 4, most}) if n <= most]
    if gpu.name():
        cases.append((gpu.name(), dict(device="gpu")))
    for label, options in cases:
        sim = make(**options)
        sim.step(3)
        steps = min(200, max(3, int(0.7 / _time(sim, 3))))
        best = min(_time(sim, steps) for _ in range(3))
        print(f"  {label:16s} {1e9 * best / particles:7.2f} ns per particle and step  "
              f"{1e-6 * particles / best:7.0f} M particles/s", flush=True)


def _time(sim, steps):
    clock = time.perf_counter()
    sim.step(steps)
    return (time.perf_counter() - clock) / steps
