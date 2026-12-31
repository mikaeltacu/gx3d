"""Exchange 3D particles with GALAXY: its .pcs files, one record header and blocks."""

import numpy as np

from gx3d.simulation3d import Particles3D

BLOCK = 5000


def _record(data):
    size = np.array([len(data)], "<i4").tobytes()
    return size + data + size


def write_pcs(path, components, time=0.0):
    """Write a list of Particles3D; masses may differ from one component to the next."""
    sizes = [len(p) for p in components] + [0] * (3 - len(components))
    unequal = len({p.mass for p in components}) > 1
    first, total = components[0].mass, sum(sizes)
    head = np.zeros(20, "<f4")
    integers = head.view("<i4")
    integers[:5] = [*sizes, 7 if unequal else 6, min(BLOCK, total)]
    head[5:7] = time, first
    head[9] = 16.11
    rows = np.concatenate([
        np.column_stack([p.pos.T, p.vel.T] + ([np.full(len(p), p.mass / first)] if unequal else []))
        for p in components]).astype("<f4")
    with open(path, "wb") as f:
        f.write(_record(head.tobytes()))
        for start in range(0, total, BLOCK):
            f.write(_record(rows[start:start + BLOCK].tobytes()))


def read_pcs(path):
    """Read a 3D .pcs file back as a list of Particles3D."""
    raw, at, records = np.fromfile(path, np.uint8), 0, []
    while at < len(raw):
        size = int(raw[at:at + 4].view("<i4")[0])
        records.append(raw[at + 4:at + 4 + size])
        at += size + 8
    sizes, width = records[0].view("<i4")[:3], int(records[0].view("<i4")[3])
    time, mass = map(float, records[0].view("<f4")[5:7])
    rows = np.concatenate([r.view("<f4") for r in records[1:]])[: sizes.sum() * width].reshape(-1, width)
    out = []
    for block in np.split(rows.astype(float), np.cumsum(sizes)[:-1]):
        if len(block):
            weight = block[0, 6] if width == 7 else 1.0
            out.append(Particles3D(block[:, :3].T, block[:, 3:6].T, mass * weight, time))
    return out
