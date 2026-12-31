"""Time spent in each pass of the graphics card, for a disc of 0.5 M stars in a halo of 1 M.

    python profile_card.py [disc particles] [halo particles]
"""

import functools
import sys

import numpy as np

from gx3d import CylinderGrid, ExponentialDisc, Hernquist, Simulation3D, SphereGrid, disc_particles, gpu, sphere_particles


@functools.cache
def device():
    adapter = gpu._adapter()
    wanted = ("max-buffer-size", "max-storage-buffer-binding-size", "max-storage-buffers-per-shader-stage")
    return adapter.request_device_sync(required_limits={k: adapter.limits[k] for k in wanted},
                                       required_features=["timestamp-query"])


gpu._device = device
entries = {}
create = type(device()).create_compute_pipeline


def remember(self, **options):
    pipeline = create(self, **options)
    entries[id(pipeline)] = pipeline, options["compute"]["entry_point"]
    return pipeline


type(device()).create_compute_pipeline = remember

if __name__ == "__main__":
    import wgpu
    n_disc, n_halo = (int(float(a)) for a in (sys.argv[1:] + ["5e5", "1e6"][len(sys.argv) - 1:]))
    disc, halo = ExponentialDisc(), Hernquist(8.0, 6.0, 30.0)
    cylinder = CylinderGrid(76, 128, 45, 0.1, 0.05, 0.06)
    parts = {"disc": disc_particles(disc, n_disc, cylinder, [halo]), "halo": sphere_particles(halo, n_halo, [disc])}
    sim = Simulation3D(parts, 0.04, cylinder, SphereGrid(300, 60, 0.1, 4), recentre=0.2, device="gpu")
    sim.step(20)
    card, dev, total, rounds = sim._card, device(), {}, 10
    for _ in range(rounds):
        passes = card.moves[card.turn]
        stamps = dev.create_query_set(type="timestamp", count=2 * len(passes))
        out = dev.create_buffer(size=16 * len(passes), usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)
        encoder = dev.create_command_encoder()
        for name in ("mass", "partial", "disc.bins", "halo.bins"):
            encoder.clear_buffer(card.program.buffers[name])
        for i, (pipeline, binding, size) in enumerate(passes):
            work = encoder.begin_compute_pass(timestamp_writes=dict(
                query_set=stamps, beginning_of_pass_write_index=2 * i, end_of_pass_write_index=2 * i + 1))
            work.set_pipeline(pipeline)
            work.set_bind_group(0, binding)
            work.dispatch_workgroups(*size)
            work.end()
        encoder.resolve_query_set(stamps, 0, 2 * len(passes), out, 0)
        dev.queue.submit([encoder.finish()])
        times = np.frombuffer(dev.queue.read_buffer(out), np.uint64).reshape(-1, 2).astype(float)
        card.turn ^= 1
        for i, (pipeline, _, _) in enumerate(passes):
            name = f"{i:2d} {entries[id(pipeline)][1]}"
            total[name] = total.get(name, 0) + (times[i, 1] - times[i, 0]) / rounds * 1e-6
    for name, spent in total.items():
        print(f"{name:20s} {spent:8.3f} ms")
    print(f"{'total':20s} {sum(total.values()):8.3f} ms per step, {len(sim):,} particles")
