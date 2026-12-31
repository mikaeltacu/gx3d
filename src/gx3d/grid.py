"""Gravity on a 2D polar grid.

The method is the one of GALAXY (Sellwood 2014, manual section 8.4):

* rings at R_u = h (exp(alpha u) - 1), with alpha = 2 pi / n_phi, so that cells
  keep a nearly constant shape and there is no central hole;
* Plummer softening;
* a Fourier transform in azimuth, then for each sectoral harmonic m a matrix
  product over the rings with the transformed Green function.

Accelerations are computed directly, never by differencing the potential.
"""

import numpy as np


class PolarGrid:
    """A polar grid and its field solver.

    Parameters
    ----------
    n_r, n_phi : number of rings, number of spokes over the full circle.
    unit : grid unit h, the spacing scale of the inner rings (length units).
    softening : Plummer softening length.
    harmonics : sectoral harmonics m that take part in the self-gravity.
    symmetry : impose this rotational symmetry. All harmonics must then be
        multiples of it, and particles stand for `symmetry` mirror images.
    """

    def __init__(self, n_r=128, n_phi=128, unit=0.05, softening=0.1,
                 harmonics=range(9), symmetry=1):
        self.n_r, self.n_phi, self.symmetry = n_r, n_phi, symmetry
        self.unit, self.softening = float(unit), float(softening)
        self.harmonics = np.array(sorted(set(harmonics)), dtype=int)
        if n_phi % (2 * symmetry):
            raise ValueError("n_phi must be a multiple of 2 * symmetry")
        if np.any(self.harmonics % symmetry):
            raise ValueError("harmonics must be multiples of the symmetry")
        if len(self.harmonics) == 0 or self.harmonics[0] < 0 or self.harmonics[-1] >= n_phi // 2:
            raise ValueError("harmonics must lie in 0 <= m < n_phi / 2")
        self.alpha = 2 * np.pi / n_phi
        self.radii = self.unit * np.expm1(self.alpha * np.arange(n_r))
        self.angles = self.alpha * np.arange(n_phi)
        self._green = self._transformed_green_functions()

    @property
    def edge(self):
        return self.radii[-1]

    @property
    def n_sector(self):
        """Number of spokes in one symmetric sector."""
        return self.n_phi // self.symmetry

    def _transformed_green_functions(self):
        """Azimuthal transforms of the kernels, each of shape (m, field, source).

        The azimuthal kernel is odd in angle, so its transform is imaginary; the
        imaginary part is stored.
        """
        shape = (len(self.harmonics), self.n_r, self.n_r)
        radial, azimuthal, potential = np.empty(shape), np.empty(shape), np.empty(shape)
        cos, sin = np.cos(self.angles), np.sin(self.angles)
        source = self.radii[:, None]
        for i, field in enumerate(self.radii):
            d2 = source**2 + field**2 - 2 * source * field * cos + self.softening**2
            d3 = d2**-1.5
            pick = lambda kernel: np.fft.rfft(kernel, axis=1)[:, self.harmonics].T
            radial[:, i] = pick((source * cos - field) * d3).real
            azimuthal[:, i] = pick(-source * sin * d3).imag
            potential[:, i] = pick(-(d2**-0.5)).real
        return radial, azimuthal, potential

    def analyse(self, mass):
        """Fourier coefficients (m, ring) of a mass array (ring, sector spoke)."""
        return np.fft.rfft(mass, axis=1)[:, self.harmonics // self.symmetry].T

    def _convolve(self, green, coefficients):
        columns = np.stack([coefficients.real, coefficients.imag], axis=-1)
        out = green @ columns
        return out[..., 0] + 1j * out[..., 1]

    def _synthesise(self, coefficients):
        spectrum = np.zeros((self.n_r, self.n_phi // 2 + 1), complex)
        spectrum[:, self.harmonics] = coefficients.T
        return np.fft.irfft(spectrum, self.n_phi, axis=1)

    def acceleration(self, mass):
        """Cartesian acceleration at every grid point, shape (ring, spoke + 1, 2).

        The last spoke repeats the first, so that interpolation never wraps.
        """
        coefficients = self.analyse(mass)
        radial, azimuthal, _ = self._green
        a_r = self._synthesise(self._convolve(radial, coefficients))
        a_t = self._synthesise(1j * self._convolve(azimuthal, coefficients))
        cos, sin = np.cos(self.angles), np.sin(self.angles)
        field = np.stack([a_r * cos - a_t * sin, a_r * sin + a_t * cos], axis=-1)
        return np.concatenate([field, field[:, :1]], axis=1)

    def potential(self, mass):
        """Potential at every grid point, shape (ring, spoke + 1)."""
        phi = self._synthesise(self._convolve(self._green[2], self.analyse(mass)))
        return np.concatenate([phi, phi[:, :1]], axis=1)
