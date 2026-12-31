"""Do the tests notice errors? Each line below puts one error in a copy of the code; the
tests named must then fail. Run it by hand after a change of the kernels or of the tests:

    python tests/mutants.py [word]      only the errors whose file or text contains the word
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
ERRORS = [  # file, right, wrong, tests
    ("kernels.py", "np.float32(0.4) + z", "np.float32(0.41) + z", "particles flat"),
    ("kernels.py", "0.3333314528", "0.3333414528", "particles flat"),
    ("kernels.py", "grid[i, j + 1] += (1 - du) * dt", "grid[i, j + 1] += du * dt", "flat"),
    ("kernels.py", "total[i, 0] += partial[t, i, width - 1]", "total[i, 1] += partial[t, i, width - 1]", "flat"),
    ("kernels.py", "pull -= far_mass", "pull += far_mass", "flat"),
    ("kernels.py", "y[p] += dt * vy[p]", "y[p] += dt * (vy[p] - dt * ay)", "flat"),
    ("kernels.py", "w10 * field[i + 1, j, 1]", "w10 * field[i, j, 1]", "flat"),
    ("kernels.py", "- n_side * turn", "- (n_side - 1) * turn", "flat"),
    ("grid.py", "a_r * cos - a_t * sin", "a_r * cos + a_t * sin", "flat"),
    ("grid.py", "self.softening**2", "self.softening", "flat"),
    ("simulation.py", "self._kick(-0.5 * self.dt)", "self._kick(0.0)", "flat"),
    ("simulation.py", "potential += self.mass * np.sum(self.rigid", "potential += 0.5 * self.mass * np.sum(self.rigid", "flat"),
    ("simulation.py", "1.5\n        a[out]", "1.4\n        a[out]", "flat"),
    ("analysis.py", "np.exp(1j * np.outer(t, w.real)", "np.exp(-1j * np.outer(t, w.real)", "flat"),
    ("isochrone.py", "area * (l * f_J + m * sign * f_L)", "area * (l * f_J - m * sign * f_L)", "flat"),
    ("models.py", "4 * omega2(r) + r * slope", "4 * omega2(r) + slope", "models"),
    ("models.py", "b = self.scale + self.softening\n        return -self.mass * r", "b = self.scale\n        return -self.mass * r", "models"),
    ("particles.py", "3.36 * density / kappa", "3.63 * density / kappa", "particles reference"),
    ("particles.py", "1 - ratio2 + gradient", "1 + ratio2 + gradient", "particles reference"),
    ("particles.py", "head_f[6]", "head_f[5]", "particles"),
    ("cylinder.py", "-odd * pull", "odd * pull", "grids3d"),
    ("cylinder.py", "1.2 * u**2 - u**3 / 6", "1.2 * u**2 - u**3 / 5", "grids3d"),
    ("cylinder.py", "7 / 5 - u**2", "8 / 5 - u**2", "grids3d"),
    ("cylinder.py", "up, down = 1j * up, -1j * down", "up, down = 1j * up, 1j * down", "grids3d"),
    ("sphere.py", "** (degree + 1)", "** degree", "grids3d"),
    ("sphere.py", "1.0 if m == 0 else 2.0", "1.0", "grids3d"),
    ("sphere.py", "-model.potential(r) - out[0, 0, 0]", "-model.potential(r)", "grids3d"),
    ("kernels3d.py", "f2 * d0[p]", "f2 * a1[p]", "grids3d"),
    ("kernels3d.py", "first *= 2 * m + 1\n    for p in range(n):\n        along", "first *= 2 * m + 2\n    for p in range(n):\n        along", "grids3d"),
    ("kernels3d.py", "sl[p] * sums[3, p])", "sl[p] * sums[4, p])", "grids3d"),
    ("kernels3d.py", "half - 2 * f, half + 2 * f", "half - f, half + f", "grids3d"),
    ("kernels3d.py", "grid[a, b, k + 1] += wt * dw", "grid[a, b, k + 1] += wt * (1 - dw)", "grids3d"),
    ("kernels3d.py", "spill)\n                            _find_shell", "own)\n                            _find_shell", "galaxy3d"),
    ("kernels3d.py", "n, far, radii, l_max, work, outside,\n                                         ax, ay, az, potential)\n                else", "n, near, radii, l_max, work, outside,\n                                         ax, ay, az, potential)\n                else", "galaxy3d"),
    ("kernels3d.py", "r[p] > radii[last]", "r[p] > 2 * radii[last]", "grids3d"),
    ("kernels3d.py", "b5[p] = min(b3[p] * b3[p], one)", "b5[p] = one", "grids3d"),
    ("kernels3d.py", "if shell[p] == 0:", "if shell[p] < 0:", "grids3d"),
    ("wgsl/galaxy.wgsl", "ratio.y = ratio.w;", "", "gpu"),
    ("equilibrium.py", "2 * own.radii[-1] - middle[-1]", "2 * own.radii[-1]", "galaxy3d"),
    ("equilibrium.py", "disc.surface_density(np.minimum(R, grid.edge))", "disc.surface_density(R)", "galaxy3d"),
    ("equilibrium.py", "np.abs(height) - z[middle]", "np.abs(height)", "galaxy3d"),
    ("simulation3d.py", "near = self.sphere.sweep(spill) + self._rigid", "near = self.sphere.sweep(spill + own) + self._rigid", "galaxy3d"),
    ("simulation3d.py", "potential += 0.5 * self.mass[k] * np.sum(self.rigid", "potential += 0 * self.mass[k] * np.sum(self.rigid", "galaxy3d"),
    ("simulation3d.py", "centre = centre + total[1:] / total[0]", "centre = centre - total[1:] / total[0]", "galaxy3d"),
    ("simulation3d.py", "self._vel[k] -= (0.5", "self._vel[k] -= (0.4", "galaxy3d"),
    ("equilibrium.py", "np.sqrt(8) * np.pi**2", "4 * np.pi**2", "galaxy3d reference"),
    ("equilibrium.py", "column / density[middle:]", "column", "galaxy3d reference"),
    ("equilibrium.py", "* 32 / grid.n_phi", "", "galaxy3d"),
    ("cluster.py", "s = 3 *", "s = 2 *", "cluster"),
    ("cluster.py", "(j0 - j1) / 12", "(j0 + j1) / 12", "cluster"),
    ("cluster.py", "(a0 - a1) / 12\n", "(a0 - a1) / 6\n", "cluster"),
    ("cluster.py", "h * jerk[c, i] / 6", "h * jerk[c, i] / 2", "cluster"),
    ("cluster.py", " and now % (2 * h) == 0", "", "cluster"),
    ("cluster.py", "-6 * (a0 - a1)", "6 * (a0 - a1)", "cluster reference"),
    ("cluster.py", "np.sqrt(-self.potential) / pull", "np.inf", "cluster"),
    ("cluster.py", "self.potential**2 / self.mass.sum())", "0)", "cluster"),
    ("wgsl/tally.wgsl", "select(0u, 1u, before + low < before)", "0u", "gpu"),
    ("wgsl/tally.wgsl", "low = ~low + 1u;\n    high = ~high + select(0u, 1u, low == 0u);\n  }\n  add_words", "low = ~low;\n    high = ~high + 1u;\n  }\n  add_words", "gpu"),
    ("wgsl/solver.wgsl", "if (c == 2u && below) { sum = -sum; }", "", "gpu"),
    ("wgsl/shells.wgsl", "var shrink = ratio;", "var shrink = 1.0;", "gpu"),
    ("wgsl/galaxy.wgsl", "if (k < LAST) { add(slot + 2u * TERMS, s.y); }", "add(slot, s.y);", "gpu"),
    ("wgsl/galaxy.wgsl", "k != shell || other != kind", "k != shell", "gpu"),
    ("wgsl/galaxy.wgsl", "sorted_speeds[to] = speeds[n];", "sorted_speeds[to] = speeds[to];", "gpu"),
    ("wgsl/galaxy.wgsl", "- previous.y * c.x", "+ previous.y * c.x", "gpu"),
    ("wgsl/disc.wgsl", "pull -= far[0]", "pull += far[0]", "gpu"),
    ("wgsl/stars.wgsl", "+ (rests[k].xyz - rest)", "", "gpu"),
    ("wgsl/stars.wgsl", "j += q * (v - 3.0", "j += q * (v - 2.0", "gpu"),
]


def noticed(error):
    file, right, wrong, tests = error
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "gx3d"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", ".pytest_cache", "validation"))
        shutil.copytree(ROOT / "validation", copy / "validation", ignore=shutil.ignore_patterns("*.tar", "cases"))
        source = copy / "src/gx3d" / file
        text = source.read_text()
        if text.count(right) < 1:
            return error, "TEXT NOT FOUND"
        source.write_text(text.replace(right, wrong, 1))
        if file == "kernels.py":  # compiled into the 3D loops too
            for old in (copy / "src/gx3d/__pycache__").glob("kernels3d*.nb*"):
                old.unlink()
        try:
            run = subprocess.run(
                [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
                 *(f"tests/test_{t}.py" for t in tests.split())], cwd=copy, capture_output=True, text=True, timeout=400,
                env=os.environ | {"PYTHONPATH": str(copy / "src"), "OMP_WAIT_POLICY": "passive",
                                  "NUMBA_NUM_THREADS": "2"})
        except subprocess.TimeoutExpired:
            return error, "noticed: the tests never end"
    lines = [line for line in run.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    return error, lines[0][:110] if run.returncode == 1 and lines else "NOT NOTICED"


if __name__ == "__main__":
    word = sys.argv[1] if len(sys.argv) > 1 else ""
    chosen = [e for e in ERRORS if word in e[0] + e[1]]
    missed = 0
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for (file, right, *_), result in pool.map(noticed, chosen):
            missed += result.isupper()
            print(f"{file}: {right.splitlines()[0][:60]}\n    {result}", flush=True)
    print(f"{len(chosen) - missed} of {len(chosen)} errors noticed")
    sys.exit(missed > 0)
