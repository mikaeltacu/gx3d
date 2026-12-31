"""Scripts of the folder validation/: exchange of files with GALAXY."""

import sys
from pathlib import Path

import numpy as np
import pytest

from gx3d import Particles3D

sys.path.insert(0, str(Path(__file__).parent.parent / "validation"))
from galaxy_files import read_pcs, write_pcs  # noqa: E402


@pytest.mark.parametrize("masses", [(0.5,), (0.5, 0.5), (0.5, 0.125, 2.0)])
def test_files_come_back(tmp_path, masses):
    rng = np.random.default_rng(0)
    parts = [Particles3D(*rng.normal(size=(2, 3, n)), m) for n, m in zip((7000, 10, 4000), masses)]
    write_pcs(tmp_path / "a.pcs", parts, time=3.0)
    back = read_pcs(tmp_path / "a.pcs")
    assert [(len(p), p.mass, p.time) for p in back] == [(len(p), p.mass, 3.0) for p in parts]
    for p, q in zip(parts, back):
        assert q.pos == pytest.approx(p.pos, abs=1e-6) and q.vel == pytest.approx(p.vel, abs=1e-6)


def test_layout_of_the_header(tmp_path):
    """Words that GALAXY 16.11 reads: three numbers of particles, width, block, time, mass."""
    p = Particles3D(*np.zeros((2, 3, 4)), 0.25)
    write_pcs(tmp_path / "a.pcs", [p, Particles3D(p.pos, p.vel, 0.5)], time=1.5)
    raw = (tmp_path / "a.pcs").read_bytes()
    assert np.frombuffer(raw[:4], "<i4")[0] == 80 and np.frombuffer(raw[84:88], "<i4")[0] == 80
    assert np.frombuffer(raw[4:24], "<i4").tolist() == [4, 4, 0, 7, 8]
    assert np.frombuffer(raw[24:32], "<f4").tolist() == [1.5, 0.25]
