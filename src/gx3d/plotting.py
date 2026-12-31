"""Pictures, movies and diagnostic plots."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image
from scipy.ndimage import gaussian_filter

BACKGROUND = np.array([0.012, 0.014, 0.028])
OLD_STARS = np.array([1.00, 0.80, 0.58])
ARMS = np.array([0.45, 0.68, 1.00])


@njit(cache=True)
def _histogram(x, y, half_width, size):
    image = np.zeros((size, size), np.float32)
    scale = size / (2 * half_width)
    for k in range(len(x)):
        i, j = int(np.floor((half_width - y[k]) * scale)), int(np.floor((x[k] + half_width) * scale))
        if 0 <= i < size and 0 <= j < size:
            image[i, j] += 1
    return image


def density_map(particles, half_width=4.0, size=720, smooth=1.5):
    """Surface density on a square image, smoothed by `smooth` pixels."""
    x, y = particles.positions() if hasattr(particles, "positions") else (particles.x, particles.y)
    counts = _histogram(x, y, half_width, size)
    pixel = 2 * half_width / size
    return gaussian_filter(counts, smooth) * particles.mass / pixel**2


def _azimuthal_mean(image):
    size = len(image)
    axis = np.arange(size) - (size - 1) / 2
    r = np.hypot(axis[:, None], axis)
    ring = r.astype(int)
    profile = np.bincount(ring.ravel(), image.ravel()) / np.maximum(np.bincount(ring.ravel()), 1)
    return np.interp(r, np.arange(len(profile)) + 0.5, gaussian_filter(profile, 2))


def render(particles, half_width=4.0, size=720, smooth=1.5, peak=None):
    """Colour picture of the disc, as a uint8 RGB array.

    Brightness follows the logarithm of the surface density. Regions denser
    than the mean at their radius are tinted blue, except where the disc is
    very bright: the colour shows the arms, it does not stand for stellar ages.
    """
    density = density_map(particles, half_width, size, smooth)
    broad = gaussian_filter(density, size / 200)  # the tint must not follow shot noise
    peak = peak or np.percentile(density, 99.9)
    mean = _azimuthal_mean(broad)
    light = np.clip(1 + np.log10(density / peak + 1e-9) / 3.0, 0, 1) ** 1.7
    contrast = broad / (mean + 1e-4 * peak) - 1
    arm = (np.clip(contrast / 0.8, 0, 1) * np.clip((0.85 - light) / 0.5, 0, 1))[..., None]
    shade = np.clip(1 + 0.55 * contrast, 0.25, 1.6)
    colour = OLD_STARS * (1 - arm) + ARMS * arm
    picture = BACKGROUND + (light * shade)[..., None] * colour
    core = np.clip((light - 0.75) / 0.25, 0, 1)[..., None]
    picture = picture * (1 - 0.6 * core) + 0.6 * core
    return (255 * np.clip(picture, 0, 1)).astype(np.uint8)


def render_edge(pos, mass, half_width=4.0, size=720, height=None, smooth=1.5, peak=None):
    """Colour picture of a thick disc seen from the side: x across, z up. Returns (image, peak)."""
    counts = _histogram(pos[0], pos[2], half_width, size)
    height = height or size // 4
    rows = slice((size - height) // 2, (size - height) // 2 + height)
    density = gaussian_filter(counts, smooth)[rows] * mass
    peak = peak or np.percentile(density, 99.7)
    light = np.clip(1 + np.log10(density / peak + 1e-9) / 3.0, 0, 1)[..., None] ** 1.7
    core = np.clip((light - 0.75) / 0.25, 0, 1)
    picture = (BACKGROUND + light * OLD_STARS) * (1 - 0.6 * core) + 0.6 * core
    return (255 * np.clip(picture, 0, 1)).astype(np.uint8), peak


def render_galaxy(pos, mass, half_width=4.0, size=720, smooth=1.5, peaks=(None, None)):
    """A 3D disc from above, and from the side below that."""
    class Stars:
        x, y = pos[0], pos[1]
    Stars.mass = mass
    side, _ = render_edge(pos, mass, half_width, size, smooth=smooth, peak=peaks[1])
    return np.vstack([render(Stars, half_width, size, smooth, peaks[0]), side])


def render_stars(pos, mass, half_width=4.0, size=720, turn=0.0, glow=1.0):
    """A cluster as single stars, seen from an angle `turn` about its vertical axis.

    Size and colour follow the mass: heavy stars are large and blue, light ones
    small and orange. This shows where the masses go; it is not a photograph.
    """
    c, s = np.cos(turn), np.sin(turn)
    across, up = c * pos[0] + s * pos[1], pos[2]
    rank = np.argsort(np.argsort(mass, kind="stable"), kind="stable") / max(len(mass) - 1, 1)
    if mass.min() == mass.max():
        rank = np.full(len(mass), 0.5)
    scale = size / (2 * half_width)
    image, light = np.zeros((size, size, 3)), np.zeros((size, size, 3))
    ramp = np.array([[1.0, 0.62, 0.35], [1.0, 0.86, 0.66], [0.62, 0.78, 1.0]])
    for low, high, width, power in ((0, 0.6, 0.8, 0.8), (0.6, 0.9, 1.0, 1.5), (0.9, 1.01, 1.6, 6.0)):
        chosen = (rank >= low) & (rank < high)
        i = ((half_width - up[chosen]) * scale).astype(int)
        j = ((across[chosen] + half_width) * scale).astype(int)
        seen = (i >= 0) & (i < size) & (j >= 0) & (j < size) & (np.abs(across[chosen]) < half_width)
        layer = np.zeros((size, size, 3))
        middle = rank[chosen][seen]
        colour = np.stack([np.interp(middle, [0, 0.6, 1], ramp[:, k]) for k in range(3)], axis=1)
        np.add.at(layer, (i[seen], j[seen]), colour)
        sharp = np.stack([gaussian_filter(layer[..., k], width * size / 720) for k in range(3)], axis=-1)
        image += 7 * power * width**2 * sharp
        light += 12 * glow * power * layer
    image += np.stack([gaussian_filter(light[..., k], 9 * size / 720) for k in range(3)], axis=-1)
    image *= (size / 720) ** 2
    return (255 * np.clip(BACKGROUND + 1 - np.exp(-image), 0, 1)).astype(np.uint8)


class Movie:
    """Run callback that films the simulation. Writes .mp4 with ffmpeg, else .gif.

    `draw(sim)` makes each image, a uint8 RGB array; by default the disc from above.
    """

    def __init__(self, path, half_width=4.0, size=720, fps=25, draw=None):
        self.path, self.fps, self.draw = Path(path), fps, draw
        self.options = dict(half_width=half_width, size=size)
        self.peak, self.frames, self._pipe = None, [], None
        self._ffmpeg = _find_ffmpeg()
        if self.path.suffix == ".mp4" and not self._ffmpeg:
            self.path = self.path.with_suffix(".gif")

    def __call__(self, sim):
        if self.draw:
            frame = self.draw(sim)
        else:
            if self.peak is None:
                self.peak = np.percentile(density_map(sim, **self.options), 99.9)
            frame = render(sim, peak=self.peak, **self.options)
        height, width = frame.shape[:2]
        if self.path.suffix == ".gif":
            small = Image.fromarray(frame).resize((480, 480 * height // width), Image.LANCZOS)
            self.frames.append(small.quantize(128))
            return
        if self._pipe is None:
            self._pipe = subprocess.Popen(
                [self._ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                 "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE)
        self._pipe.stdin.write(frame.tobytes())

    def close(self):
        """Finish the file and return its path."""
        if self._pipe:
            self._pipe.stdin.close()
            if self._pipe.wait():
                raise RuntimeError("ffmpeg could not write the movie")
        elif self.frames:
            self.frames[0].save(self.path, save_all=True, append_images=self.frames[1:],
                                duration=1000 // self.fps, loop=0)
        return self.path


def _find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")
