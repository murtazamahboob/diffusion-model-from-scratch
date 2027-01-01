"""Text rendering: ASCII scatter plots and ASCII images.

No binary assets are committed — every picture in this project is
text, so it renders on GitHub and in a terminal identically.
"""

from __future__ import annotations

import numpy as np

_SHADES = " .:-=+*#%@"


def ascii_scatter(points: np.ndarray, width: int = 48, height: int = 20,
                  limits: tuple[float, float] = (-2.0, 2.0)) -> str:
    """Bin 2-D points into a character grid (density -> shade)."""
    lo, hi = limits
    grid = np.zeros((height, width), dtype=int)
    xs = np.clip(((points[:, 0] - lo) / (hi - lo) * width).astype(int), 0, width - 1)
    ys = np.clip(((points[:, 1] - lo) / (hi - lo) * height).astype(int), 0, height - 1)
    for x, y in zip(xs, ys):
        grid[height - 1 - y, x] += 1
    top = max(grid.max(), 1)
    lines = []
    for row in grid:
        lines.append("".join(
            _SHADES[min(int(v / top * (len(_SHADES) - 1) + 0.5), len(_SHADES) - 1)]
            for v in row))
    return "\n".join(lines)


def ascii_image(img: np.ndarray) -> str:
    """Render one 8x8 (or flat-64) grayscale image as ASCII art."""
    a = np.asarray(img, dtype=np.float64).reshape(8, 8)
    a = np.clip(a, 0.0, 1.0)
    lines = []
    for row in a:
        lines.append("".join(
            _SHADES[min(int(v * (len(_SHADES) - 1) + 0.5), len(_SHADES) - 1)]
            for v in row))
    return "\n".join(lines)
