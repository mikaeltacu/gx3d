"""Gravity on a 3D cylindrical polar grid, for discs.

The method is GALAXY's (manual, section 8.5): the rings and spokes of the 2D
grid, repeated on equally spaced planes. The field is a product over the rings
for each azimuthal harmonic m and each vertical wavenumber. The number of planes
is doubled in the transform, so that there are no periodic images.
"""

import numpy as np
from scipy import fft


class CylinderGrid:
    """A cylindrical grid and its field solver.

    Parameters
    ----------
    n_r, n_phi, n_z : number of rings, spokes and planes.
    unit : spacing scale of the inner rings (length units).
    dz : distance between planes.
    softening : softening length.
    harmonics : azimuthal harmonics m of the self-gravity.
    kernel : "spline" (Newtonian beyond two softening lengths) or "plummer".
    """

    def __init__(self, n_r=90, n_phi=128, n_z=45, unit=0.1, dz=0.05, softening=0.05,
                 harmonics=range(9), kernel="spline"):
        if n_phi % 2 or n_z < 3:
            raise ValueError("n_phi must be even and n_z at least 3")
        if kernel not in ("spline", "plummer"):
            raise ValueError('kernel must be "spline" or "plummer"')
        self.n_r, self.n_phi, self.n_z = n_r, n_phi, n_z
        self.unit, self.dz, self.softening, self.kernel = float(unit), float(dz), float(softening), kernel
        self.harmonics = np.array(sorted(set(harmonics)), dtype=int)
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
    def half_height(self):
        return self.dz * (self.n_z - 1) / 2

    @property
    def planes(self):
        return self.dz * (np.arange(self.n_z) - (self.n_z - 1) / 2)

    def _pull(self, d2):
        """Attraction divided by distance, and potential, of a unit mass."""
        if self.kernel == "plummer":
            inverse = (d2 + self.softening**2) ** -0.5
            return inverse**3, -inverse
        d = np.sqrt(d2)
        u = d / self.softening
        near = 4 * (1 / 3 - 0.3 * u**2 + 0.125 * u**3)
        with np.errstate(divide="ignore", invalid="ignore"):
            middle = (-1 / 15 + u**3 * (8 / 3 - 3 * u + 1.2 * u**2 - u**3 / 6)) / u**3
            pull = np.where(u < 1, near, np.where(u < 2, middle, u**-3.0)) / self.softening**3
            outer = 8 / 5 - 1 / (15 * u) - u**2 * (4 / 3 - u + 0.3 * u**2 - u**3 / 30)
            phi = np.where(u < 1, 7 / 5 - u**2 * (2 / 3 - 0.3 * u**2 + 0.1 * u**3),
                           np.where(u < 2, outer, 1 / u)) / -self.softening
        return pull, phi

    def _transformed_green_functions(self):
        """Four kernels, each of shape (m, |vertical wavenumber|, field ring, source ring).

        The azimuthal kernel is odd in angle and the vertical one odd in z: their
        transforms are imaginary, and the imaginary part is stored.
        """
        n_z, n_k = self.n_z, self.n_z + 1
        shape = (4, len(self.harmonics), n_k, self.n_r, self.n_r)
        green = np.empty(shape, np.float32)
        # height of the field above the source, in the order of the transform
        z = self.dz * np.fft.fftfreq(2 * n_z, 1 / (2 * n_z))
        odd = np.where(np.arange(2 * n_z) == n_z, 0, z)[None, :, None]
        cos, sin = np.cos(self.angles), np.sin(self.angles)
        source = self.radii[:, None, None]
        for i, field in enumerate(self.radii):
            pull, phi = self._pull(source**2 + field**2 - 2 * source * field * cos + z[:, None] ** 2)
            kernels = (((source * cos - field) * pull, "real", "real"),
                       (-source * sin * pull, "imag", "real"),
                       (-odd * pull, "real", "imag"), (phi, "real", "real"))
            for c, (kernel, in_angle, in_height) in enumerate(kernels):
                part = getattr(fft.rfft(kernel, axis=2)[:, :, self.harmonics], in_angle)
                part = getattr(fft.fft(part, axis=1), in_height)[:, :n_k]
                green[c, :, :, i] = part.transpose(2, 1, 0)
        return green

    def analyse(self, mass):
        """Azimuthal coefficients (m, ring, plane) of a mass array (ring, spoke, plane)."""
        return np.fft.rfft(mass, axis=1)[:, self.harmonics].transpose(1, 0, 2)

    def _spectrum(self, mass):
        """Transform of the mass: (m, wavenumber, ring, 4), re and im at +k and -k."""
        waves = fft.fft(self.analyse(mass), 2 * self.n_z, axis=2).transpose(0, 2, 1)
        up = waves[:, : self.n_z + 1]
        down = waves[:, -np.arange(self.n_z + 1) % (2 * self.n_z)]
        return np.stack([up.real, up.imag, down.real, down.imag], axis=-1).astype(np.float32)

    def _solve(self, kernel, spectrum):
        """Convolve with one kernel and return to real space: (ring, spoke, plane)."""
        n_z = self.n_z
        product = self._green[kernel] @ spectrum
        up, down = product[..., 0] + 1j * product[..., 1], product[..., 2] + 1j * product[..., 3]
        if kernel == 1:
            up, down = 1j * up, 1j * down
        elif kernel == 2:
            up, down = 1j * up, -1j * down  # odd in the wavenumber too
        waves = np.empty((len(self.harmonics), 2 * n_z, self.n_r), np.complex64)
        waves[:, : n_z + 1] = up
        waves[:, n_z + 1:] = down[:, n_z - 1:0:-1]
        planes = fft.ifft(waves, axis=1)[:, :n_z]
        rings = np.zeros((self.n_r, self.n_phi // 2 + 1, n_z), np.complex64)
        rings[:, self.harmonics] = planes.transpose(2, 0, 1)
        return fft.irfft(rings, self.n_phi, axis=1, workers=-1)

    def acceleration(self, mass):
        """Cartesian acceleration at every grid point, (ring, spoke + 1, plane, 3), float32."""
        spectrum = self._spectrum(mass)
        a_r, a_t, a_z = (self._solve(c, spectrum) for c in range(3))
        cos = np.cos(self.angles).astype(np.float32)[:, None]
        sin = np.sin(self.angles).astype(np.float32)[:, None]
        field = np.empty((self.n_r, self.n_phi + 1, self.n_z, 3), np.float32)
        field[:, :-1, :, 0] = a_r * cos - a_t * sin
        field[:, :-1, :, 1] = a_r * sin + a_t * cos
        field[:, :-1, :, 2] = a_z
        field[:, -1] = field[:, 0]
        return field

    def potential(self, mass):
        """Potential at every grid point, shape (ring, spoke + 1, plane)."""
        phi = self._solve(3, self._spectrum(mass))
        return np.concatenate([phi, phi[:, :1]], axis=1)
