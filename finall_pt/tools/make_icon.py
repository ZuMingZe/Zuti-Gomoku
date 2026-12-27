#!/usr/bin/env python3
"""Generate src/app.ico with only the Python standard library."""

from __future__ import annotations

import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "app.ico"

WOOD = (232, 200, 136)
WOOD_EDGE = (150, 108, 48)
GRID = (82, 57, 28)
BLACK = (27, 27, 30)
BLACK_HIGHLIGHT = (91, 91, 97)
WHITE = (250, 249, 244)
WHITE_EDGE = (150, 140, 124)


def rounded_box_sdf(x: float, y: float, half: float, radius: float) -> float:
    qx = abs(x - 0.5) - half + radius
    qy = abs(y - 0.5) - half + radius
    return min(max(qx, qy), 0.0) + math.hypot(max(qx, 0.0), max(qy, 0.0)) - radius


def circle_sdf(x: float, y: float, cx: float, cy: float, radius: float) -> float:
    return math.hypot(x - cx, y - cy) - radius


def sample_color(x: float, y: float):
    """Return (r, g, b, alpha) for a normalized pixel sample."""
    if rounded_box_sdf(x, y, 0.46, 0.18) > 0.0:
        return None

    # Outer border / anti-aliased edge.
    if rounded_box_sdf(x, y, 0.46, 0.18) > -0.055:
        return (*WOOD_EDGE, 255)

    color = WOOD

    # A small board grid.
    grid_positions = (0.24, 0.37, 0.50, 0.63, 0.76)
    thickness = 0.026
    for pos in grid_positions:
        if abs(x - pos) <= thickness and 0.21 <= y <= 0.79:
            color = GRID
        if abs(y - pos) <= thickness and 0.21 <= x <= 0.79:
            color = GRID

    # Black stone (upper-left) and white stone (lower-right).
    black_center = (0.38, 0.38)
    white_center = (0.64, 0.64)
    if circle_sdf(x, y, *black_center, 0.155) <= 0.0:
        color = BLACK
        if circle_sdf(x, y, black_center[0] - 0.05, black_center[1] - 0.05, 0.035) <= 0.0:
            color = BLACK_HIGHLIGHT
    if circle_sdf(x, y, *white_center, 0.16) <= 0.0:
        color = WHITE
        if circle_sdf(x, y, *white_center, 0.16) > -0.025:
            color = WHITE_EDGE

    return (*color, 255)


def render_icon(size: int, supersample: int = 4) -> bytes:
    """Return BGRA XOR bitmap rows, bottom-up (no AND mask)."""
    pixels = bytearray()
    for y in range(size - 1, -1, -1):
        for x in range(size):
            sum_r = sum_g = sum_b = 0.0
            covered = 0
            for sy in range(supersample):
                for sx in range(supersample):
                    u = (x + (sx + 0.5) / supersample) / size
                    v = (y + (sy + 0.5) / supersample) / size
                    color = sample_color(u, v)
                    if color is not None:
                        sum_r += color[0]
                        sum_g += color[1]
                        sum_b += color[2]
                        covered += 1
            total = supersample * supersample
            if covered == 0:
                pixels.extend((0, 0, 0, 0))
            else:
                pixels.extend((
                    int(round(sum_b / covered)),
                    int(round(sum_g / covered)),
                    int(round(sum_r / covered)),
                    int(round(255 * covered / total)),
                ))
    return bytes(pixels)


def icon_image(size: int) -> bytes:
    xor_bitmap = render_icon(size)
    and_stride = ((size + 31) // 32) * 4
    and_mask = bytes(and_stride * size)
    header = struct.pack(
        "<IiiHHIIiiII",
        40,              # biSize
        size,            # biWidth
        size * 2,        # biHeight (XOR + AND)
        1,               # biPlanes
        32,              # biBitCount
        0,               # biCompression (BI_RGB)
        len(xor_bitmap) + len(and_mask),  # biSizeImage
        0, 0, 0, 0,      # pixels/meter and palette counts
    )
    return header + xor_bitmap + and_mask


def main() -> None:
    sizes = (16, 24, 32, 48, 64)
    images = [icon_image(size) for size in sizes]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = bytearray()
    for size, image in zip(sizes, images):
        entries.extend(struct.pack(
            "<BBBBHHII",
            size if size < 256 else 0,
            size if size < 256 else 0,
            0, 0, 1, 32, len(image), offset,
        ))
        offset += len(image)
    OUT.write_bytes(header + bytes(entries) + b"".join(images))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, sizes {sizes})")


if __name__ == "__main__":
    main()
