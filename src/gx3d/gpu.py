"""The same particle loops on a graphics card.

The programs (folder wgsl/) are written once, in WebGPU's language, which runs on Metal
on a Mac and on Vulkan with NVIDIA, AMD and Intel cards on Linux. Particles, grids and
field solver all stay on the card: the processor only sends the order to take steps, and
reads the state back when it is needed. Numbers there have 32 bits, like those of the
processor version; sums over particles use 64-bit integers.
"""

import functools
import os
import re
import time
from importlib import resources

import numpy as np

ROW = 2**21        # threads per row of a large dispatch, as in common.wgsl
GROUP = 64         # threads per group
SECTORS = 64
AHEAD = 4          # batches of steps sent before waiting for the first
_TYPES = {"f": "f32", "u": "u32", "2f": "vec2f", "4f": "vec4f"}


@functools.cache
def _adapter():
    """The best graphics card, or None. GX3D_GPU=software accepts an emulated one, for tests."""
    try:
        import wgpu
        found = [a for a in wgpu.gpu.enumerate_adapters_sync()
                 if a.info["backend_type"] in ("Metal", "Vulkan")]
    except Exception:  # no library, no driver: the processor does the work
        return None
    order = {"DiscreteGPU": 0, "IntegratedGPU": 1, "VirtualGPU": 2}
    if os.environ.get("GX3D_GPU") == "software":
        order["CPU"] = 3
    found = [a for a in found if a.info["adapter_type"] in order]
    return min(found, key=lambda a: order[a.info["adapter_type"]], default=None)


def name():
    """Name of the graphics card, or None. An emulated one does not count."""
    adapter = _adapter()
    return adapter.info["device"] if adapter and adapter.info["adapter_type"] != "CPU" else None


def card():
    """Name of the card in use, emulated or not."""
    return _adapter().info["device"]


def pick(device, double, size, enough):
    """Turn "auto" into "gpu" or "cpu": the card needs `enough` particles to be worth it."""
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError('device must be "auto", "cpu" or "gpu"')
    if device == "gpu" and double:
        raise ValueError("graphics cards compute in 32 bits: double needs the processor")
    if device == "auto":
        device = "gpu" if size >= enough and not double and name() else "cpu"
    return device


def fastest(make):
    """make("gpu") or make("cpu"), whichever steps faster on this machine.

    `make` must give a new simulation each time.
    """
    if name() is None:
        return make("cpu")
    times = {}
    for device in ("gpu", "cpu"):
        sim = make(device)
        sim.step(3)  # the first steps compile
        clock = time.perf_counter()
        sim.step(5)
        times[device] = time.perf_counter() - clock
    return make(min(times, key=times.get))


@functools.cache
def _device():
    adapter = _adapter()
    if adapter is None:
        raise ValueError("no usable graphics card: use device=\"cpu\"")
    wanted = ("max-buffer-size", "max-storage-buffer-binding-size", "max-storage-buffers-per-shader-stage")
    return adapter.request_device_sync(required_limits={k: adapter.limits[k] for k in wanted})


class Program:
    """Buffers shared by several shaders, and the passes that use them."""

    def __init__(self):
        self.device, self.buffers, self.kinds = _device(), {}, {}

    def buffer(self, name, kind, data):
        """Create a buffer from an array, or an empty one from a number of elements."""
        import wgpu
        width = int(kind[0]) if kind[0].isdigit() else {"star": 4, "atomic": 1}.get(kind, 1)
        usage = wgpu.BufferUsage
        usage = usage.STORAGE | usage.COPY_SRC | usage.COPY_DST
        if np.ndim(data) == 0:
            made = self.device.create_buffer(size=4 * width * int(data), usage=usage)
        else:
            data = np.ascontiguousarray(data)
            if data.dtype.itemsize != 4:
                raise TypeError(f"{name}: 32-bit data only")
            made = self.device.create_buffer(size=data.nbytes, usage=usage)
            self.device.queue.write_buffer(made, 0, data)
        limit = self.device.limits["max-storage-buffer-binding-size"]
        if made.size > limit:
            raise ValueError(f"{made.size / 1e6:.0f} MB in one array: this card takes {limit / 1e6:.0f} MB")
        self.buffers[name], self.kinds[name] = made, kind
        return made

    def shader(self, files, constants, rename=()):
        """Compile files; returns make(entry, threads, group) -> a pass.

        `rename` maps the names of the shader to those of the buffers when they differ.
        """
        rename = dict(rename)
        body = "\n".join((resources.files("gx3d") / "wgsl" / f"{f}.wgsl").read_text() for f in files)
        head = [f"const {k} = {_literal(v)};" for k, v in constants.items()]
        names = [k for k in dict.fromkeys([*self.buffers, *rename]) if re.search(rf"\b{k}\b", body)]
        for i, k in enumerate(names):
            kind = self.kinds[rename.get(k, k)]
            kind = {"star": "Star", "atomic": "atomic<u32>"}.get(kind) or _TYPES[kind]
            head.append(f"@group(0) @binding({i}) var<storage, read_write> {k}: array<{kind}>;")
        module = self.device.create_shader_module(code="\n".join(head) + "\n" + body)
        functions = _functions(body)

        def make(entry, threads, group=GROUP, swap=()):
            pipeline = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": entry})
            used = _reach(entry, functions)
            names_now = {**rename, **dict(swap)}
            entries = [{"binding": i, "resource": {"buffer": self.buffers[names_now.get(k, k)]}}
                       for i, k in enumerate(names) if re.search(rf"\b{k}\b", used)]
            binding = self.device.create_bind_group(layout=pipeline.get_bind_group_layout(0),
                                                    entries=entries)
            return pipeline, binding, _dispatch(threads, group)
        return make

    def encode(self, encoder, passes):
        work = encoder.begin_compute_pass()
        for pipeline, binding, size in passes:
            work.set_pipeline(pipeline)
            work.set_bind_group(0, binding)
            work.dispatch_workgroups(*size)
        work.end()

    def read(self, name, dtype=np.float32):
        return np.frombuffer(self.device.queue.read_buffer(self.buffers[name]), dtype).copy()

    def submit(self, encoders):
        """Send work, one submission at a time, never far ahead of the card."""
        waiting = []
        for encoder in encoders:
            self.device.queue.submit([encoder.finish()])
            waiting.append(self.device.queue.on_submitted_work_done_async())
            if len(waiting) > AHEAD:
                waiting.pop(0).sync_wait()
        for promise in waiting:
            promise.sync_wait()


def _dispatch(threads, group=GROUP):
    """Number of groups, on several rows if there are many."""
    groups, row = -(-threads // group), ROW // GROUP
    return (groups, 1) if groups <= row else (row, -(-groups // row))


def _literal(value):
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    if isinstance(value, (int, np.integer)):
        return f"{value}u"
    return f"{np.float32(value):.9e}f"


def _functions(source):
    """Text of each function of a shader."""
    source = re.sub(r"//.*", "", source)
    parts = re.split(r"\bfn\s+(\w+)", source)
    return dict(zip(parts[1::2], parts[2::2]))


def _reach(entry, functions):
    """Text of a function and of all those it calls."""
    seen, todo = [], [entry]
    while todo:
        f = todo.pop()
        if f not in seen:
            seen.append(f)
            todo += [g for g in functions if re.search(rf"\b{g}\s*\(", functions[f])]
    return "\n".join(functions[f] for f in seen)


def _solver(program, grid, green, n_z):
    """Passes that turn the buffer `mass` into the buffer `field`."""
    m = grid.harmonics
    n_k = 1 if n_z == 1 else 2 * n_z
    sizes = dict(NR=grid.n_r, NPHI=grid.n_phi, NS=getattr(grid, "n_sector", grid.n_phi), NZ=n_z, NK=n_k,
                 NG=green.shape[2], NM=len(m), NC=len(green))
    wheel = lambda n: np.stack([f(2 * np.pi * np.arange(n) / n) for f in (np.cos, np.sin)], 1).astype("f4")
    lines = len(m) * grid.n_r
    for name, kind, data in (("harmonics", "u", m.astype("u4")), ("spokes", "2f", wheel(grid.n_phi)),
                             ("planes", "2f", wheel(n_k)), ("green", "f", green.astype("f4")),
                             ("mass", "f", grid.n_r * sizes["NS"] * n_z), ("rings", "2f", lines * n_z),
                             ("waves", "2f", lines * n_k), ("pulls", "2f", len(green) * lines * n_k),
                             ("layers", "2f", len(green) * lines * n_z),
                             ("field", "4f", grid.n_r * grid.n_phi * n_z)):
        program.buffer(name, kind, data)
    make = program.shader(["common", "solver"], sizes)
    steps = (("around", lines * n_z), ("upward", lines * n_k), ("attract", len(green) * lines * n_k),
             ("downward", len(green) * lines * n_z), ("outward", grid.n_r * grid.n_phi * n_z))
    return sizes, [make(*s) for s in steps]


class DiscOnCard:
    """Steps of `Simulation`."""

    def __init__(self, sim):
        self.program = p = Program()
        self.grid, self.n = sim.grid, len(sim)
        g = sim.grid
        green = np.stack(g._green[:2])[:, :, None]
        p.buffer("stars", "4f", np.stack([sim._x, sim._y, sim._vx, sim._vy], axis=1).astype("f4"))
        p.buffer("tally", "atomic", 2 * g.n_r * g.n_sector)
        p.buffer("rigid", "f", sim._rigid_table.astype("f4"))
        p.buffer("far", "f", np.array([sim._far_mass()], "f4"))
        sizes, solve = _solver(p, g, green, 1)
        p.device.queue.write_buffer(p.buffers["field"], 0, _four(sim._field[:, :-1]))
        make = p.shader(["common", "tally", "disc"], sizes | dict(
            N=self.n, DT=sim.dt, MASS=float(sim.mass), SOFT=g.softening, PER_UNIT=1 / g.unit,
            PER_ALPHA=1 / g.alpha, TABLE=float(sim.TABLE), RIGID=len(sim._rigid_table)))
        self.passes = [make("advance", self.n), make("collect", g.n_r * g.n_sector), solve[0],
                       make("weigh", 1, 1), *solve[1:]]

    def step(self, n):
        def encoders():
            for _ in range(n):
                encoder = self.program.device.create_command_encoder()
                self.program.encode(encoder, self.passes)
                yield encoder
        self.program.submit(encoders())

    def fetch(self, sim):
        """Copy the state into the arrays of the simulation."""
        p, g = self.program, self.grid
        sim._x, sim._y, sim._vx, sim._vy = p.read("stars").reshape(-1, 4).T.copy()
        sim._counts = p.read("mass").reshape(g.n_r, g.n_sector).astype(float) / sim.mass
        field = p.read("field").reshape(g.n_r, g.n_phi, 4)[..., :2]
        sim._field = np.concatenate([field, field[:, :1]], axis=1)


def _four(vectors):
    """Pad vectors to four numbers, the layout that all cards share."""
    out = np.zeros((*vectors.shape[:-1], 4), np.float32)
    out[..., : vectors.shape[-1]] = vectors
    return out


class GalaxyOnCard:
    """Steps of `Simulation3D`."""

    def __init__(self, sim):
        self.program = p = Program()
        c, s = sim.cylinder if sim.flat else None, sim.sphere
        self.cylinder, self.sphere, self.names, self.flat = c, s, sim.names, sim.flat
        self.turn, self.every = 0, sim._every
        n_shells, l_max = (s.n_shells, s.l_max) if s else (2, 0)
        self.terms = terms = (l_max + 1) ** 2
        grid_size = c.n_r * c.n_phi * c.n_z if c else 0
        shell_size = 4 * terms * n_shells
        p.buffer("centre", "4f", np.concatenate([_four(np.stack([sim.centre] * 2)), np.zeros((1, 4), "f4")]))
        solve = []
        sizes = dict(NR=0, NPHI=0, NZ=0)
        if c:
            sizes, solve = _solver(p, c, c._green[:3], c.n_z)
            field = _four(sim._field[0][:, :-1])
            p.device.queue.write_buffer(p.buffers["field"], 0, field)
        else:
            p.buffer("mass", "f", 1), p.buffer("field", "4f", 1)
        sizes = {k: sizes[k] for k in ("NR", "NPHI", "NZ")}
        p.buffer("radii", "f", np.asarray(sim._radii, "f4"))
        p.buffer("moments", "f", shell_size)
        p.buffer("coef", "2f", np.concatenate([self._pack(a) for a in sim._field[1:]]))
        shape = dict(NSHELL=n_shells, LMAX=l_max, CENTRE_SCALE=float(sim._scale))
        settle = []
        if s:
            order = self._order()
            p.buffer("weights", "f", np.array([s._weights[t] for _, t in order], "f4"))
            p.buffer("degrees_", "u", np.array([s.terms[t][0] for _, t in order], "u4"))
            rigid = sim._rigid if np.ndim(sim._rigid) else s.empty()
            p.buffer("rigid", "2f", self._pack(rigid))
            make = p.shader(["common", "shells"], shape)
            settle = [make("sweep", terms, 1), make("settle", 1, 1)]
            recentre = make("recentre", 1, 1)
        moves, weigh = [[], []], [[], []]
        for name in sim.names:
            n, flat = sim._pos[name].shape[1], name in sim.flat
            star = np.empty((n, 4), np.float32)
            star[:, :3] = sim._pos[name].T
            star.view(np.uint32)[:, 3] = np.arange(n)
            local = {}
            for which, kind, data in (("stars", "star", star), ("speeds", "4f", _four(sim._vel[name].T)),
                                      ("sorted", "star", n if s else 1), ("sorted_speeds", "4f", n if s else 1),
                                      ("bins", "atomic", n_shells * SECTORS), ("starts", "u", n_shells),
                                      ("tally", "atomic", 2 * (grid_size + shell_size + 4))):
                local[which] = f"{name}.{which}"
                p.buffer(local[which], kind, data)
            unit = dict(PER_UNIT=1 / c.unit, PER_ALPHA=1 / c.alpha, PER_DZ=1 / c.dz) if c else dict(
                PER_UNIT=1.0, PER_ALPHA=1.0, PER_DZ=1.0)
            make = p.shader(["common", "tally", "galaxy"], sizes | shape | unit | dict(
                N=n, DT=sim.dt, MASS=float(sim.mass[name]), FLAT=flat, SHELLS=s is not None, SECTORS=SECTORS,
                PER_SHELL_UNIT=1 / s.unit if s else 1.0, PER_BETA=1 / s.beta if s else 1.0), local)
            other = dict(stars=local["sorted"], speeds=local["sorted_speeds"],
                         sorted=local["stars"], sorted_speeds=local["speeds"])
            for turn, swap in enumerate(({}, other)):
                passes = [make("advance", n, swap=swap)]
                if flat:
                    passes += [make("deposit", n, swap=swap), make("collect", grid_size)]
                if s:
                    passes += [make("count", n_shells), make("stack", 1, 1), make("move_", n, swap=swap),
                               make("deposit_shells", -(-n // 32), swap=swap),
                               make("collect_shells", shell_size)]
                    weigh[turn] += [make("weigh", -(-n // 256), swap=swap), make("collect_centre", 1, 1)]
                moves[turn] += passes
        self.moves = [m + solve + settle for m in moves]
        self.find = [3 * (w + [recentre]) for w in weigh] if s else None

    def _order(self):
        """(cosine or sine, term) of each coefficient, in the order of the shaders."""
        return [(part, t) for t, (l, m) in enumerate(self.sphere.terms) for part in range(1 + (m > 0))]

    def _pack(self, coefficients):
        """(inside or outside, cos or sin, term, shell) -> (shell, coefficient, 2)"""
        if self.sphere is None:
            return np.zeros((2, 1, 2), np.float32)
        return np.stack([coefficients[:, part, t] for part, t in self._order()]).transpose(2, 0, 1).astype("f4")

    def _unpack(self, packed):
        out = self.sphere.empty().astype(np.float32)
        for i, (part, t) in enumerate(self._order()):
            out[:, part, t] = packed[:, i].T
        return out

    def step(self, n, first):
        """Take n steps, the first of which has number `first`."""
        p = self.program

        def encoders():
            for k in range(first, first + n):
                encoder = p.device.create_command_encoder()
                encoder.clear_buffer(p.buffers["mass"])
                encoder.clear_buffer(p.buffers["moments"])
                for name in self.names:
                    encoder.clear_buffer(p.buffers[f"{name}.bins"])
                if self.every and k % self.every == 0:
                    p.encode(encoder, self.find[self.turn])
                p.encode(encoder, self.moves[self.turn])
                self.turn ^= self.sphere is not None
                yield encoder
        p.submit(encoders())

    def fetch(self, sim):
        """Copy the state into the arrays of the simulation, stars in their first order."""
        p, prefix = self.program, ("", "sorted_")
        for name in self.names:
            raw = p.read(f"{name}.{('stars', 'sorted')[self.turn]}").reshape(-1, 4)
            speed = p.read(f"{name}.{prefix[self.turn]}speeds").reshape(-1, 4)
            who = raw.view(np.uint32)[:, 3]
            pos, vel = np.empty((3, len(who)), np.float32), np.empty((3, len(who)), np.float32)
            pos[:, who], vel[:, who] = raw[:, :3].T, speed[:, :3].T
            sim._pos[name], sim._vel[name] = pos, vel
        sim.centre = p.read("centre").reshape(-1, 4)[0, :3].astype(float)
        field, near, far = sim._field
        if self.cylinder:
            c = self.cylinder
            sim._disc_mass = p.read("mass").reshape(c.n_r, c.n_phi, c.n_z).astype(float)
            grid = p.read("field").reshape(c.n_r, c.n_phi, c.n_z, 4)[..., :3]
            field = np.concatenate([grid, grid[:, :1]], axis=1)
        if self.sphere:
            near, far = map(self._unpack, p.read("coef").reshape(2, -1, self.terms, 2))
        sim._field = field, near, far


class StarsOnCard:
    """Direct sums for `Cluster`: the pull of all stars on a block of them."""

    CHUNK, MOST = 512, 4096  # stars per thread, stars pulled at a time

    def __init__(self, mass, softening):
        self.program = p = Program()
        self.n, self.parts = len(mass), -(-len(mass) // self.CHUNK)
        self.mass = mass.astype(np.float32)
        for name, kind, size in (("places", "4f", self.n), ("rests", "4f", self.n), ("speeds", "4f", self.n),
                                 ("job", "u", self.MOST + 1), ("parts", "4f", 2 * self.MOST * self.parts),
                                 ("totals", "4f", 2 * self.MOST)):
            p.buffer(name, kind, size)
        make = p.shader(["common", "stars"], dict(N=self.n, PARTS=self.parts, CHUNK=self.CHUNK,
                                                  SOFT2=float(softening) ** 2))
        self.passes = {entry: make(entry, 1)[:2] for entry in ("pull", "reduce")}

    def pull(self, active, pos, vel):
        """Acceleration, its derivative and the potential of the active stars: (n, 7)."""
        p, queue = self.program, self.program.device.queue
        rows = np.zeros((3, self.n, 4), np.float32)
        rows[0, :, :3] = pos.T
        rows[1, :, :3] = pos.T - rows[0, :, :3].astype(float)
        rows[2, :, :3] = vel.T
        rows[0, :, 3] = self.mass
        for name, row in zip(("places", "rests", "speeds"), rows):
            queue.write_buffer(p.buffers[name], 0, row)
        out = np.empty((len(active), 7))
        for start in range(0, len(active), self.MOST):
            some = active[start:start + self.MOST]
            queue.write_buffer(p.buffers["job"], 0, np.append(len(some), some).astype("u4"))
            encoder = p.device.create_command_encoder()
            p.encode(encoder, [(*self.passes["pull"], _dispatch(len(some) * self.parts)),
                               (*self.passes["reduce"], _dispatch(len(some)))])
            queue.submit([encoder.finish()])
            raw = np.frombuffer(queue.read_buffer(p.buffers["totals"], 0, 32 * len(some)), "f4").reshape(-1, 8)
            out[start:start + self.MOST] = raw[:, [0, 1, 2, 4, 5, 6, 3]]
        return out
