"""Diagnostic figure of a run."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200,
}
# colour and dash pattern of m = 1, 2, 3, ...
SERIES = [("#0072B2", "-"), ("#D55E00", "-"), ("#009E73", "--"),
          ("#CC79A7", "-."), ("#6B6B6B", ":"), ("#56B4E9", "--")]


def plot_diagnostics(diagnostics, harmonics, path, shown=4):
    """Amplitude of the first harmonics, and drift of the conserved quantities."""
    times, amplitude = np.array(diagnostics.times), np.array(diagnostics.amplitudes)
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.0), layout="constrained")
        waves = [k for k, m in enumerate(harmonics) if m > 0][:shown]
        for k, (colour, dash) in zip(waves, SERIES):
            left.semilogy(times[1:], np.maximum(amplitude[1:, k], 1e-9), dash, color=colour,
                          lw=1.8, label=f"m = {harmonics[k]}")
        left.set(xlabel="Time", ylabel="Amplitude relative to the mean",
                 title="Growth of the sectoral harmonics")
        left.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.2)
        rows = diagnostics.integrals
        t = [r["time"] for r in rows]
        for key, label, (colour, dash) in (("energy", "energy", SERIES[0]),
                                           ("angular_momentum", "angular momentum", SERIES[1])):
            values = np.array([r[key] for r in rows])
            right.plot(t, 1e6 * (values / values[0] - 1), dash, color=colour, marker="o",
                       ms=3, lw=1.5, label=label)
        right.set(xlabel="Time", ylabel="Relative change (parts per million)",
                  title="Conservation")
        right.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        fig.savefig(path)
        plt.close(fig)


def plot_cluster(diagnostics, path):
    """Radii that hold fixed fractions of the mass; half-mass radii of heavy and light stars."""
    times, radii = np.array(diagnostics.times), np.array(diagnostics.radii)
    heavy, light = np.array(diagnostics.segregation).T
    drift = np.abs(np.array(diagnostics.energy) / diagnostics.energy[0] - 1).max()
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.0), layout="constrained")
        for k, (colour, dash) in zip(range(radii.shape[1]), SERIES):
            left.semilogy(times, radii[:, k], dash, color=colour, lw=1.5,
                          label=f"{100 * diagnostics.FRACTIONS[k]:.0f} %")
        left.set(xlabel="Time", ylabel="Radius", title="Radius that holds this share of the mass")
        right.plot(times, heavy, "-", color=SERIES[0][0], lw=1.5, label="heaviest 10 %")
        right.plot(times, light, "--", color=SERIES[1][0], lw=1.5, label="lightest 50 %")
        right.set(xlabel="Time", ylabel="Half-mass radius", ylim=(0, None),
                  title=f"Mass segregation (energy drift {drift:.0e})")
        for ax in (left, right):
            ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.2)
        fig.savefig(path)
        plt.close(fig)
