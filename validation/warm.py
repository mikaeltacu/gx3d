"""Mode of the warm isochrone disc against linear theory, for several softenings.

    python warm.py     (about 5 minutes on 4 cores) writes warm.json and warm.png
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gx3d import LinearModes  # noqa: E402
from gx3d.checks import warm_disc_run  # noqa: E402

HERE = Path(__file__).resolve().parent
PUBLISHED = 0.59 + 0.21j  # Kalnajs (1978)
pair = lambda w: [round(float(w.real), 4), round(float(w.imag), 4)]


def series(softening, orbits, seeds):
    runs = [warm_disc_run(softening, orbits, seed) for seed in seeds]
    row = dict(softening=softening, orbits=orbits, theory=pair(runs[0][0]), GX3D=[pair(w) for _, w in runs])
    print(row, flush=True)
    return row


def draw(data, path):
    softenings = np.array([0, 0.005, 0.01, 0.02, 0.035, 0.05, 0.06, 0.075, 0.09, 0.1])
    theory = [PUBLISHED]
    for e in softenings:  # start each search from the last mode found, to stay on the same one
        theory.append(LinearModes(e).solve(theory[-1]))
    theory = np.array(theory[1:])
    print("theory:", np.round(theory, 4))
    style = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
        parts = ((axes[0], "real", 0, "Frequency (m × pattern speed)"),
                 (axes[1], "imag", 1, "Growth rate"))
        for ax, part, column, label in parts:
            ax.plot(softenings, getattr(theory, part), color="black", lw=1.2, label="linear theory")
            ax.plot(0, getattr(PUBLISHED, part), "s", ms=8, mfc="none", color="black", clip_on=False,
                    label="published value (Kalnajs)")
            few = next(r for r in data["fewer_orbits"] if r["orbits"] == 2**15)
            ax.plot([few["softening"]] * 3, np.array(few["GX3D"])[:, column], "^", ms=5,
                    mfc="none", color="#D55E00", label="GX3D, 65,000 particles")
            for i, row in enumerate(data["softenings"]):
                ax.plot([row["softening"]] * 3, np.array(row["GX3D"])[:, column], "o", ms=4,
                        color="#0072B2", label="GX3D, 1 million particles" if i == 0 else None)
            ax.set(xlabel="Softening ε", ylabel=label, xlim=(-0.004, 0.105))
        axes[0].set_ylim(0.35, 0.65)
        axes[1].set_ylim(0.08, 0.25)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        fig.savefig(path, dpi=200)


if __name__ == "__main__":
    stored = HERE / "warm.json"
    if not stored.exists():  # delete it to run everything again
        out = dict(unsoftened=pair(LinearModes(0).solve()),
                   softenings=[series(s, 2**19, (1, 2, 3)) for s in (0.1, 0.05, 0.02, 0.01)],
                   fewer_orbits=[series(0.02, n, (1, 2, 3)) for n in (2**15, 2**17)])
        stored.write_text(json.dumps(out, indent=1))
    draw(json.loads(stored.read_text()), HERE / "warm.png")
