"""Axisymmetric mass models.

Each model gives the radial acceleration and the potential in the plane as a
function of radius. Discs also give their surface density and enclosed mass.
To add a model, write a class with the same methods.
"""

from dataclasses import dataclass

import numpy as np


class Model:
    """Shared behaviour: models add up, and give circular-orbit frequencies."""

    def __add__(self, other):
        return Sum((self, other))

    def circular_speed(self, r):
        r = np.asarray(r, float)
        return np.sqrt(-r * self.radial_force(r))

    def frequencies(self, r):
        """Angular frequency Omega and epicyclic frequency kappa."""
        r = np.maximum(np.asarray(r, float), 1e-6)
        step = 1e-4 * r
        omega2 = lambda s: -self.radial_force(s) / s
        slope = (omega2(r + step) - omega2(r - step)) / (2 * step)
        kappa2 = 4 * omega2(r) + r * slope
        return np.sqrt(omega2(r)), np.sqrt(np.maximum(kappa2, 0))


@dataclass(frozen=True)
class Sum(Model):
    parts: tuple

    def radial_force(self, r):
        return sum(p.radial_force(r) for p in self.parts)

    def potential(self, r):
        return sum(p.potential(r) for p in self.parts)


@dataclass(frozen=True)
class KuzminToomre(Model):
    """Kuzmin-Toomre disc.

    With `softening` > 0, the force and potential are those felt by particles
    whose mutual gravity has that Plummer softening length.
    """

    mass: float = 1.0
    scale: float = 1.0
    softening: float = 0.0

    def surface_density(self, r):
        a = self.scale
        return self.mass * a / (2 * np.pi * (np.asarray(r) ** 2 + a * a) ** 1.5)

    def enclosed_mass(self, r):
        a = self.scale
        return self.mass * (1 - a / np.sqrt(np.asarray(r) ** 2 + a * a))

    def radial_force(self, r):
        b = self.scale + self.softening
        return -self.mass * r / (np.asarray(r) ** 2 + b * b) ** 1.5

    def potential(self, r):
        b = self.scale + self.softening
        return -self.mass / np.sqrt(np.asarray(r) ** 2 + b * b)


@dataclass(frozen=True)
class Isochrone(Model):
    """Razor-thin isochrone disc (Kalnajs 1976), unsoftened."""

    mass: float = 1.0
    scale: float = 1.0

    def surface_density(self, r):
        x = np.maximum(np.asarray(r, float) / self.scale, 1e-4)
        s = np.sqrt(1 + x * x)
        return self.mass / (2 * np.pi * self.scale**2) * (np.log(x + s) - x / s) / x**3

    def radial_force(self, r):
        x = np.asarray(r) / self.scale
        s = np.sqrt(1 + x * x)
        return -self.mass / self.scale**2 * x / (s * (1 + s) ** 2)

    def potential(self, r):
        s = np.sqrt(1 + (np.asarray(r) / self.scale) ** 2)
        return -self.mass / self.scale / (1 + s)


@dataclass(frozen=True)
class Logarithmic(Model):
    """Rigid halo with a flat rotation curve of speed `speed` outside `core`."""

    speed: float = 1.0
    core: float = 1.0

    def radial_force(self, r):
        return -self.speed**2 * r / (np.asarray(r) ** 2 + self.core**2)

    def potential(self, r):
        return 0.5 * self.speed**2 * np.log(np.asarray(r) ** 2 + self.core**2)
