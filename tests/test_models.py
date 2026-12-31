"""Mass models against calculus and textbook limits."""

import numpy as np
import pytest
from scipy.integrate import quad

from gx3d import ExponentialDisc, Hernquist, Isochrone, King, KuzminToomre, Logarithmic, Plummer

DISCS = [KuzminToomre(2.0, 1.5), KuzminToomre(2.0, 1.5, 0.3), Isochrone(2.0, 1.5)]
SPHERES = [Plummer(2.0, 1.5, 20.0), Hernquist(2.0, 1.5, 20.0), King(6.0, 2.0, 0.5)]
OTHERS = [Logarithmic(0.7, 0.4), KuzminToomre() + Logarithmic(0.7, 0.4)]
R = np.array([0.05, 0.3, 1.0, 2.5, 6.0])


@pytest.mark.parametrize("model", DISCS + SPHERES + OTHERS, ids=lambda m: type(m).__name__)
def test_force_is_the_slope_of_the_potential(model):
    h = 1e-3 * R
    slope = (model.potential(R + h) - model.potential(R - h)) / (2 * h)
    assert model.radial_force(R) == pytest.approx(-slope, rel=2e-3)


def test_potential_of_known_models():
    assert KuzminToomre(2.0, 1.5).potential(2.0) == pytest.approx(-2 / 2.5)
    assert KuzminToomre(2.0, 1.0, 0.5).potential(2.0) == pytest.approx(-2 / 2.5)  # softening adds to the scale
    assert Isochrone().potential(0.0) == pytest.approx(-0.5)
    assert Logarithmic(2.0, 1.0).potential(0.0) == pytest.approx(0)
    assert Plummer(1.0, 1.0, 1000.0).potential(np.array([0.0, 2.0])) == pytest.approx([-1, -(5**-0.5)], rel=2e-3)
    assert Hernquist(1.0, 1.0, 1e4).potential(1.0) == pytest.approx(-0.5, rel=2e-3)


@pytest.mark.parametrize("disc", [KuzminToomre(2.0, 1.5), Isochrone(2.0, 1.5)], ids=["Kuzmin", "isochrone"])
def test_thin_disc_makes_its_own_potential(disc):
    """At the centre of a thin disc, Phi = -2 pi int Sigma dR."""
    total = quad(disc.surface_density, 0, 1, limit=200)[0] + quad(disc.surface_density, 1, np.inf, limit=200)[0]
    assert -2 * np.pi * total == pytest.approx(disc.potential(0.0), rel=1e-4)


@pytest.mark.parametrize("disc", [KuzminToomre(2.0, 1.5), ExponentialDisc(2.0, 1.5, 0.1, 6.0)],
                         ids=["Kuzmin", "exponential"])
def test_enclosed_mass_is_the_integral_of_the_surface_density(disc):
    for r in (0.5, 2.0, 5.0):
        held = quad(lambda s: 2 * np.pi * s * disc.surface_density(s), 0, r)[0]
        assert disc.enclosed_mass(r) == pytest.approx(held, rel=1e-6)


def test_exponential_disc_ends_at_its_edge():
    disc = ExponentialDisc(2.0, 1.5, 0.1, 6.0)
    assert disc.enclosed_mass(6.0) == pytest.approx(2.0)
    assert disc.enclosed_mass(60.0) == pytest.approx(2.0)
    assert disc.surface_density(6.1) == 0


@pytest.mark.parametrize("sphere", SPHERES, ids=lambda m: type(m).__name__)
def test_sphere_mass_is_the_integral_of_its_density(sphere):
    for r in (0.5, 2.0, 8.0):
        held = quad(lambda s: 4 * np.pi * s * s * float(sphere.density(s)), 0, r, limit=300, epsrel=1e-5)[0]
        assert sphere.enclosed_mass(r) == pytest.approx(held, rel=1e-3)
    assert float(sphere.density(1.001 * sphere.r_max)) == 0
    assert sphere.potential(2 * sphere.r_max) == pytest.approx(-sphere.total_mass / (2 * sphere.r_max), rel=1e-6)


def test_frequencies_in_known_limits():
    omega, kappa = KuzminToomre().frequencies(1e-3)
    assert (omega, kappa) == pytest.approx((1, 2), rel=1e-4)               # harmonic core
    omega, kappa = KuzminToomre().frequencies(300.0)
    assert (omega, kappa / omega) == pytest.approx((300**-1.5, 1), rel=1e-3)  # Kepler
    omega, kappa = Logarithmic(0.7, 0.1).frequencies(50.0)
    assert (omega, kappa / omega) == pytest.approx((0.7 / 50, np.sqrt(2)), rel=1e-4)  # flat curve
    assert Logarithmic(0.7, 0.1).circular_speed(50.0) == pytest.approx(0.7, rel=1e-4)


def test_sum_adds_forces_and_potentials():
    a, b = KuzminToomre(), Logarithmic(0.7, 0.4)
    assert (a + b).radial_force(R) == pytest.approx(a.radial_force(R) + b.radial_force(R))
    assert (a + b).potential(R) == pytest.approx(a.potential(R) + b.potential(R))


@pytest.mark.parametrize("depth, concentration", [(3, 0.672), (6, 1.255), (9, 2.120)])
def test_king_models_have_the_published_concentration(depth, concentration):
    """log10(tidal radius / King radius): King (1966); Binney & Tremaine, figure 4.9."""
    king = King(depth, 1.0, 0.5)
    assert np.log10(king.r_max / 0.5) == pytest.approx(concentration, abs=0.003)
    assert king.total_mass == pytest.approx(1)
