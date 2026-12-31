"""Measure and fit growing modes, as GALAXY's `lgsp` analysis and `modefit` do."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import kernels


@dataclass
class LogSpirals:
    """Recorder for the logarithmic-spiral transform. Use it as a run callback.

    A(tan g, t) = (1 / N) sum_k exp[i m (phi_k + tan g ln R_k)]
    """

    m: int = 2
    n_side: int = 30
    step: float = 0.25
    times: list = field(default_factory=list)
    values: list = field(default_factory=list)

    def __call__(self, sim):
        x, y = sim.positions()
        self.times.append(sim.time)
        self.values.append(kernels.log_spirals(x, y, self.m, self.n_side, self.step, sim.threads))

    @property
    def tan_pitch(self):
        return self.step * np.arange(-self.n_side, self.n_side + 1)

    def arrays(self):
        return np.array(self.times), np.array(self.values)


@dataclass
class ModeFit:
    """omega = m Omega_p + i gamma for each mode, with shapes and residual."""

    omega: np.ndarray
    shapes: np.ndarray
    residual: float

    def __str__(self):
        text = ", ".join(f"{w.real:.4f}{w.imag:+.4f}i" for w in self.omega)
        return f"omega = {text} (residual {self.residual:.2e})"


def fit_modes(times, values, guesses, start, stop, columns=slice(None), damping=0.1):
    """Fit growing waves sum_j B_j(p) exp(-i omega_j t)-type modes to a transform.

    Data between `start` and `stop` are multiplied by exp(-damping t) so that
    early, small amplitudes count too. The shapes B are solved linearly for each
    trial frequency, only the frequencies are searched.

    With the sign convention of `LogSpirals`, a pattern that turns with the disc
    has phase exp(+i m Omega_p t); the frequency returned is m Omega_p + i gamma.
    """
    keep = (times >= start - 1e-6) & (times <= stop + 1e-6)
    t = times[keep] - times[keep][0]
    data = values[keep][:, columns] * np.exp(-damping * t)[:, None]
    norm = np.sum(np.abs(data) ** 2)

    def solve(p):
        w = p[0::2] + 1j * p[1::2]
        basis = np.exp(1j * np.outer(t, w.real) + np.outer(t, w.imag - damping))
        shapes, *_ = np.linalg.lstsq(basis, data, rcond=None)
        return w, shapes, basis @ shapes - data

    def residuals(p):
        r = solve(p)[2] / np.sqrt(norm)
        return np.concatenate([r.real.ravel(), r.imag.ravel()])

    guess = np.array([[complex(g).real, complex(g).imag] for g in np.atleast_1d(guesses)]).ravel()
    best = least_squares(residuals, guess, x_scale=0.1, xtol=1e-12, ftol=1e-12)
    omega, shapes, r = solve(best.x)
    return ModeFit(omega, shapes, float(np.sum(np.abs(r) ** 2) / norm))
