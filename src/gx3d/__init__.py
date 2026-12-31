"""GX3D: a small, fast N-body code for galaxies and star clusters.

Units: G = 1, and the mass and radial scale of the disc model are 1 unless
you say otherwise.
"""

from .analysis import LogSpirals, ModeFit, fit_modes
from .cluster import Cluster
from .cylinder import CylinderGrid
from .equilibrium import (ExponentialDisc, Hernquist, King, Plummer, disc_particles,
                          distribution_function, sphere_particles)
from .grid import PolarGrid
from .isochrone import LinearModes, warm_disc
from .models import Isochrone, KuzminToomre, Logarithmic
from .particles import Particles, cold_disc, cool_disc
from .simulation import Simulation
from .simulation3d import Particles3D, Simulation3D
from .sphere import SphereGrid

__version__ = "0.3.5"
__all__ = [
    "Cluster", "CylinderGrid", "ExponentialDisc", "Hernquist", "Isochrone", "King", "KuzminToomre",
    "LinearModes", "LogSpirals", "Logarithmic", "ModeFit", "Particles", "Particles3D", "Plummer",
    "PolarGrid", "Simulation", "Simulation3D", "SphereGrid", "cold_disc", "cool_disc",
    "disc_particles", "distribution_function", "fit_modes", "sphere_particles", "warm_disc",
]
