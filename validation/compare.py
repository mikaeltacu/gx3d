"""Compare GX3D with GALAXY on identical particles, and draw the figure.

First run run_galaxy.sh. Then: python compare.py [work directory]
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

import gx3d
from gx3d.checks import PUBLISHED, SOFTENING

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
COLUMNS = slice(20, 56)  # pitch angles used by GALAXY's own modefit scripts
ISOCHRONE = 0.59 + 0.21j  # Kalnajs, for forces without softening
BLUE, ORANGE = "#0072B2", "#D55E00"


DEVICE = "gpu" if "gpu" in sys.argv[1:] else "cpu"


def read_log_spirals(path, dt):
    """The log-spiral transform that GALAXY saves in its .res file."""
    raw, at, times, values, step = np.fromfile(path, np.uint8), 0, [], [], None
    while at + 4 <= len(raw):
        size = int(raw[at:at + 4].view("<i4")[0])
        record = raw[at + 4:at + 4 + size]
        at += size + 8
        if size == 20 and record[4:8].tobytes() == b"LGSP":
            step = int(record.view("<i4")[2])
        elif step is not None:
            data = record.view("<f4").astype(float)
            values.append(data[: len(data) // 2] + 1j * data[len(data) // 2:])
            times.append(step * dt)
            step = None
    return np.array(times), np.array(values)


def cold(work):
    start = gx3d.Particles.read_pcs(work / "cold/run100.pcs0")
    disc = gx3d.KuzminToomre(softening=SOFTENING)
    grid = gx3d.PolarGrid(93, 128, 0.1, SOFTENING, harmonics=[2], symmetry=2)
    sim, spirals = gx3d.Simulation(start, grid, 0.02, rigid=disc, device=DEVICE), gx3d.LogSpirals()
    offsets = {}
    for t in (40, 60):
        copy = gx3d.Simulation(start, grid, 0.02, rigid=disc, device=DEVICE).run(t).particles()
        other = gx3d.Particles.read_pcs(work / f"cold/run100.pcs{t}")
        offsets[t] = dict(
            difference=float(np.median(np.hypot(copy.x - other.x, copy.y - other.y))),
            radial_displacement=float(np.median(np.abs(copy.radius - start.radius))))
    sim.run(120, 0.8, spirals)
    series = {"GX3D": spirals.arrays(),
              "GALAXY": read_log_spirals(work / "cold/run100.res", 0.02)}
    fits = {name: gx3d.fit_modes(*s, [0.54 + 0.16j, 0.4 + 0.14j], 10.4, 62.4, COLUMNS).omega[0]
            for name, s in series.items()}
    return series, fits, offsets


def isochrone(work):
    start = gx3d.Particles.read_pcs(work / "isochrone_start/run100.pcs0")
    results = {}
    for softening in (0.05, 0.1, 0.2):
        grid = gx3d.PolarGrid(190, 256, 0.05, softening, harmonics=[2], symmetry=2)
        spirals = gx3d.LogSpirals()
        gx3d.Simulation(start, grid, 0.05, rigid=gx3d.Isochrone(), device=DEVICE).run(60, 1.0, spirals)
        series = {"GX3D": spirals.arrays(),
                  "GALAXY": read_log_spirals(work / f"isochrone_{softening}/run100.res", 0.05)}
        results[softening] = {name: gx3d.fit_modes(*s, [0.45 + 0.15j], 15, 45, COLUMNS).omega[0]
                              for name, s in series.items()}
    return results


def draw(series, fits, warm, path):
    style = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
             "axes.titlelocation": "left", "axes.titlesize": 9, "legend.frameon": False}
    with plt.rc_context(style):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
        for name, colour, width, dash in (("GALAXY", ORANGE, 4, "-"), ("GX3D", BLUE, 1.5, "--")):
            t, values = series[name]
            size = np.abs(values[:, COLUMNS]).max(axis=1)
            a.semilogy(t, size, dash, color=colour, lw=width, label=name,
                       alpha=0.6 if name == "GALAXY" else 1)
        t = np.array([22, 58.0])
        a.semilogy(t, 3e-4 * np.exp(PUBLISHED.imag * (t - 22)), "k:", lw=1.5, label="linear theory (slope)")
        a.set(xlabel="Time", ylabel="Amplitude of the m = 2 spiral",
              title="Cold disc: growth of the unstable mode")
        a.legend(loc="lower right")
        x = np.array(sorted(warm))
        for part, marker, label in ((np.real, "o", "frequency"), (np.imag, "s", "growth rate")):
            for name, colour, size in (("GALAXY", ORANGE, 11), ("GX3D", BLUE, 5)):
                y = [part(warm[s][name]) for s in x]
                b.plot(x, y, marker, color=colour, ms=size, alpha=0.6 if size > 9 else 1,
                       label=f"{name}, {label}")
        b.set(xlabel="Softening length", ylabel="Mode frequency (m = 2)",
              title="Warm isochrone disc", xlim=(0, 0.25), ylim=(0, 0.56))
        b.legend(loc="upper right", fontsize=8)
        fig.savefig(path, dpi=200)


def main():
    words = [w for w in sys.argv[1:] if w != "gpu"]
    work = Path(words[0]) if words else HERE / "work"
    series, fits, offsets = cold(work)
    warm = isochrone(work)
    text = lambda w: f"{w.real:.4f}{w.imag:+.4f}i"
    print(f"cold disc    theory {PUBLISHED:.3f}   GALAXY {text(fits['GALAXY'])}   GX3D {text(fits['GX3D'])}")
    for t, o in offsets.items():
        print(f"  t = {t}: median distance between the two codes {o['difference']:.1e}, "
              f"median radial displacement {o['radial_displacement']:.1e}")
    for s, w in warm.items():
        print(f"isochrone    softening {s:<4}    GALAXY {text(w['GALAXY'])}   GX3D {text(w['GX3D'])}")
    if DEVICE == "cpu":
        draw(series, fits, warm, HERE / "comparison.png")
    table = dict(cold={k: text(v) for k, v in fits.items()}, offsets=offsets,
                 isochrone={s: {k: text(v) for k, v in w.items()} for s, w in warm.items()})
    (HERE / f"comparison{'_gpu' * (DEVICE == 'gpu')}.json").write_text(json.dumps(table, indent=1))
    close = [abs(w["GALAXY"] - w["GX3D"]) < 2e-3 for w in [fits, *warm.values()]]
    sys.exit(0 if all(close) else "the two codes differ")


if __name__ == "__main__":
    main()
