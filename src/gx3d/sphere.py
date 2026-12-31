"""Gravity by spherical harmonics on radial shells, for halos and clusters.

The method is GALAXY's (manual, section 8.10): the masses inside and outside each
shell are expanded in surface harmonics, the angular dependence is exact and
only the radius is gridded. No softening is needed.
"""

import numpy as np


class SphereGrid:
    """Shells at r_k = unit (exp(beta k) - 1), the last one at `edge`.

    Suited to systems that are not very flat: a disc needs a CylinderGrid.
    """

    def __init__(self, n_shells=300, edge=50.0, unit=0.1, l_max=4):
        self.n_shells, self.edge, self.unit, self.l_max = n_shells, float(edge), float(unit), l_max
        self.beta = np.log1p(edge / unit) / (n_shells - 1)
        self.radii = self.unit * np.expm1(self.beta * np.arange(n_shells))
        # terms are ordered by m, then l; the sine terms with m = 0 stay empty
        self.terms = [(l, m) for m in range(l_max + 1) for l in range(m, l_max + 1)]
        self._weights = np.array([_weight(l, m) for l, m in self.terms])

    def empty(self):
        """Array that receives the particles: (inside or outside, cos or sin, term, shell)."""
        return np.zeros((2, 2, len(self.terms), self.n_shells))

    def sweep(self, partial):
        """Add up the mass inside and outside every shell; float32 for the particle loops."""
        inside, outside = partial * self._weights[:, None]
        degree = np.array([l for l, _ in self.terms])
        ratio = self.radii[:-1] / self.radii[1:]
        inside, outside = inside.copy(), outside.copy()
        for k in range(1, self.n_shells):
            inside[:, :, k] += inside[:, :, k - 1] * ratio[k - 1] ** (degree + 1)
        for k in range(self.n_shells - 2, -1, -1):
            outside[:, :, k] += outside[:, :, k + 1] * ratio[k] ** degree
        return np.stack([inside, outside])

    def rigid(self, model):
        """Coefficients of a fixed spherical model, to add to those of the particles."""
        out = self.empty()
        r = np.maximum(self.radii, 1e-6 * self.unit)
        out[0, 0, 0] = -model.radial_force(r) * r  # M(r) / r
        out[1, 0, 0] = -model.potential(r) - out[0, 0, 0]
        out[0, 0, 0, 0] = 0
        return out


def _weight(l, m):
    """(2 - delta_m0) (l - m)! / (l + m)!"""
    out = 1.0 if m == 0 else 2.0
    for k in range(l - m + 1, l + m + 1):
        out /= k
    return out
