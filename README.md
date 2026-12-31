# GX3D

A small, fast N-body code for galaxies (spirals, bars, haloes) and globular clusters, on the
graphics card or on the processor. It uses the grid methods of GALAXY (J. A. Sellwood) and
gives the same results as the original on the same particles. Clusters are computed star by
star.

Rewritten with Claude, based on the methods of the public code GALAXY (J. A. Sellwood) and on
published algorithms, and tested on benchmark cases. See [Origin](#origin) and
[Is it right?](#is-it-right).

![Barred galaxy](docs/barre.png)

A bar in a live halo, face-on and edge-on:

![Bar in 3D](docs/barre3d.png)

A globular cluster, heavy stars in blue:

![Cluster](docs/amas.png)

## Install

macOS (Apple Silicon or Intel) and Linux, Python 3.11 or later. No compiler is needed.

```sh
git clone https://github.com/mikaeltacu/gx3d && cd gx3d
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[movie,test]"
```

**Graphics card.** Nothing to install on a Mac (Metal). Linux needs a Vulkan driver: NVIDIA's
includes it; for AMD and Intel it is the package `mesa-vulkan-drivers`. Without a card, all
the cores of the processor are used.

`movie` adds ffmpeg for .mp4 movies; without it, movies are .gif files.

## Use

The demos have French names: *spirale* (spiral), *barre* (bar), *amas* (cluster).

```sh
gx3d demo spirale        # a spiral galaxy: movie, pictures, diagnostics
gx3d demo barre          # a barred galaxy
gx3d demo barre3d        # a thick disc and a bar in a live halo
gx3d demo amas           # a globular cluster
gx3d demo spirale --copy # copy spirale.toml here to edit it
gx3d run spirale.toml    # run an edited file
gx3d validate            # recover the known modes of a cold and a warm disc (10 s)
gx3d bench               # speed on this machine
```

At the start, GX3D times a few steps on the card and on the processor and keeps the faster.
`--device gpu` or `--device cpu` forces the choice. For a cluster it shares the work: large
groups of stars on the card, small ones on the processor.

Each run writes to its own folder: `film.mp4`, `evolution.png` (six instants), `image.png`
(final state), `diagnostic.png` (growth of the harmonics and conservation) and `final.npz`
(positions and velocities).

In Python:

```python
import gx3d
from gx3d.plotting import Movie

disc = gx3d.KuzminToomre(softening=0.1)
halo = gx3d.Logarithmic(speed=0.55, core=1.0)
stars = gx3d.cool_disc(disc, disc + halo, 1_000_000, Q=1.2)
grid = gx3d.PolarGrid(150, 192, unit=0.05, softening=0.1, harmonics=range(9))

sim = gx3d.Simulation(stars, grid, dt=0.04, rigid=halo)
film = Movie("galaxy.mp4")
sim.run(until=100, every=0.4, callback=film)
film.close()
```

In 3D, with a halo of particles:

```python
disc, halo = gx3d.ExponentialDisc(height=0.1), gx3d.Hernquist(mass=8, scale=6, r_max=30)
cylinder, sphere = gx3d.CylinderGrid(84, 128, 45, softening=0.06), gx3d.SphereGrid(300, edge=60)
sim = gx3d.Simulation3D(
    {"disc": gx3d.disc_particles(disc, 500_000, cylinder, [halo], Q=1.2),
     "halo": gx3d.sphere_particles(halo, 1_000_000, [disc])},
    dt=0.04, cylinder=cylinder, sphere=sphere, recentre=0.2)
sim.run(until=100)
```

And a cluster: `gx3d.Cluster(pos, vel, mass).run(100)`.

Units: G = 1. The mass and the scale length of the disc are 1 by default.

## Is it right?

See [docs/validation.md](docs/validation.md). In short:

| Case | Reference | GALAXY 16.11 | GX3D |
|---|---|---|---|
| Cold Kuzmin-Toomre disc, m = 2 | 0.540 + 0.158i (linear theory) | 0.5387 + 0.1598i | 0.5387 + 0.1598i |
| Warm isochrone disc, softening 0.05 | | 0.4703 + 0.1498i | 0.4703 + 0.1499i |
| … 0.1 | | 0.3558 + 0.0362i | 0.3557 + 0.0360i |
| … 0.2 | | 0.2806 + 0.0944i | 0.2803 + 0.0944i |

For the warm disc these values depend strongly on the random draw of the particles: they show
that the two codes agree, not the true value of ω.

The warm disc is also checked against linear theory, computed by the code itself
(`LinearModes`). The theory recovers the value published without softening (0.59 + 0.21i),
and GX3D follows it to 2.5 % for softenings from 0.02 to 0.1 with a million particles. Below
that it needs more of them: the growth rate is 10 % too high at 0.01.

**In 3D**, over 500 steps with the same particles as GALAXY:

| Case | median distance between the two codes | median displacement |
|---|---|---|
| Sphere of 100,000 particles | 0.0002 | 1.8 |
| Disc (60,000) in a live halo (100,000) | disc 0.0004, halo 0.00006 | 2.3 and 5.1 |

**Clusters:** over 168 clusters of 500 equal stars, the first pair bound by more than 10 kT
appears at t = 145 ± 4 (median); Giersz and Heggie (1994) publish 151, over 56 clusters. Pairs
above 3 kT appear 11 % earlier than published (120 ± 4 against 135), for a reason not yet known.

![Comparison](validation/comparison.png)

## Is it fast?

Cold disc, 1.5 million particles, one harmonic, 2.6 GHz Xeon (4 virtual cores):

| | ns per particle and per step |
|---|---|
| GALAXY 16.11, 1 core, original options | 218 |
| GALAXY 16.11, 1 core, `-O3 -march=native` | 187 |
| GX3D, 1 core | 26 |
| GX3D, 4 cores | 7 |

On a MacBook Pro M5 Pro, 3 million particles (GX3D alone):

| threads | 1 | 2 | 4 | 8 | 15 |
|---|---|---|---|---|---|
| ns per particle and per step | 7.6 | 4.0 | 2.1 | 1.6 | 1.1 |

And on its graphics card (Metal), with GX3D 0.3:

| ns per particle and per step | 1 thread | 15 threads | card |
|---|---|---|---|
| Flat disc, 3 million | 9.8 | 2.0 | 0.54 |
| Flat disc, 30 million | 10.0 | 1.3 | 0.31 |
| 3D disc + halo, 3 million | 158 | 30 | 3.1 |
| 3D disc + halo, 30 million | 153 | 20 | 2.3 |

Other work kept the processor busy during this second series, so its processor times are
pessimistic (compare 2.0 and 1.1 ns for the same case). The card exceeds 3 billion particles
per second in 2D and 400 million in 3D. A cluster of 100,000 stars runs twice as fast with it;
at 2,000 stars GX3D does not use it.

On the processor alone: 900 million particles per second. The demos with 2 million particles
take less than 30 seconds there, movie included.

In 3D, on the same Xeon and a single core (particles of the cases above):

| ns per particle and per step | GALAXY 16.11 | GX3D |
|---|---|---|
| Sphere | 640 | 230 |
| Disc + halo | 1030 | 405 |

GALAXY is compiled there with its original options. A cluster costs about 1 ns per pair of
stars on one core.

GALAXY also has an MPI version, not measured here. `gx3d bench` measures your machine. The
graphics engine has been run on a real card only with Metal; on Linux, only on an emulated
Vulkan card.

## Limits

- No gas and no star formation.
- Galaxies: one time step for all, particles of equal mass within each component. A spherical
  halo followed with few harmonics cannot be very flattened.
- Rigid halo (2D): the m = 1 mode is not reliable.
- Graphics card: one at a time, 32-bit arithmetic.
- Clusters: a few tens of thousands of stars at most. No stellar evolution, no field of the
  host galaxy. Very tight pairs are softened, not treated apart: after core collapse the
  details are no longer reliable.
- `cool_disc` and `disc_particles` start from an approximate equilibrium. To measure a mode,
  start from `cold_disc` or `warm_disc`.

## The code

| File | Role |
|---|---|
| `grid.py` | gravity on the polar grid |
| `kernels.py` | loops over particles, compiled by Numba |
| `gpu.py`, `wgsl/` | the same loops and the gravity on the graphics card (WebGPU: Metal or Vulkan) |
| `simulation.py` | time integration |
| `cylinder.py`, `sphere.py` | 3D gravity: cylindrical grid, spherical harmonics |
| `kernels3d.py`, `simulation3d.py` | loops and integration in 3D |
| `equilibrium.py` | spheres (Plummer, Hernquist, King) and thick discs in equilibrium |
| `cluster.py` | clusters: direct sum, Hermite scheme with individual steps |
| `models.py` | discs and haloes; adding one takes a few lines |
| `isochrone.py` | Kalnajs warm disc: quiet start and exact linear modes |
| `particles.py` | initial conditions, reading of GALAXY `.pcs` files |
| `analysis.py` | measuring and fitting modes |
| `plotting.py`, `figures.py` | pictures, movies, diagnostics |
| `runner.py`, `cli.py`, `checks.py` | .toml files, command line, validation |

The method is described in [docs/method.md](docs/method.md), and in full in the
[manual](https://mikaeltacu.github.io/code/GX3D_manual.pdf) (PDF): equations, numerical methods,
benchmarks, and all that is needed to write the code again.

## Origin

GX3D was rewritten with Claude, Anthropic's AI model, from one public code: GALAXY 16.11 by
J. A. Sellwood. The grid methods and several test cases come from it. The other
parts follow published methods, not other codes: the fourth-order Hermite scheme with individual
steps for clusters, Eddington's formula and the Jeans equations for equilibria, and Kalnajs'
matrix method for linear modes.

## Licence and citation

GPL v3 or later, like GALAXY, which is Copyright (C) 2014-2023 Jerry Sellwood. The
grid method is J. A. Sellwood's: in any publication, cite Sellwood (2014), *GALAXY package for
N-body simulation*, arXiv:1406.6606.
