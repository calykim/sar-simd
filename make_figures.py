#!/usr/bin/env python3
"""
make_figures.py - single-look vs 4x4 multi-look comparison figure from a .sarf.

usage:
    python make_figures.py input.sarf output.png

Left:  log(sqrt(re^2 + im^2) + 1e-12), 2nd/98th percentile clip -> 0..255
Right: 4x4 multi-look (mean of re^2 + im^2 per block), log-scaled the same way
       (as log amplitude, sqrt of the mean intensity), same clip, then scaled
       back up to the left image's size with nearest-neighbor.
10 px white gap between them.
"""
import struct
import sys

import numpy as np
from PIL import Image

LOOKS = 4
GAP = 10
EPS = 1e-12


def read_sarf(path):
    with open(path, "rb") as f:
        if f.read(4) != b"SARF":
            sys.exit(f"{path}: not a .sarf file")
        w, h = struct.unpack("<II", f.read(8))
        data = np.fromfile(f, dtype="<f4", count=w * h * 2)
    if data.size != w * h * 2:
        sys.exit(f"{path}: truncated (expected {w * h * 2} floats, got {data.size})")
    data = data.reshape(h, w, 2).astype(np.float64)
    return data[..., 0], data[..., 1]


def to_u8(img):
    lo, hi = np.percentile(img, [2, 98])
    if hi <= lo:
        return np.zeros(img.shape, dtype=np.uint8)
    out = (np.clip(img, lo, hi) - lo) / (hi - lo) * 255.0
    return np.round(out).astype(np.uint8)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python make_figures.py input.sarf output.png")
    src, dst = sys.argv[1], sys.argv[2]

    re, im = read_sarf(src)
    h, w = re.shape
    if h % LOOKS or w % LOOKS:
        sys.exit(f"{src}: {w}x{h} is not a multiple of {LOOKS}")

    intensity = re * re + im * im
    left = to_u8(np.log(np.sqrt(intensity) + EPS))

    ml = intensity.reshape(h // LOOKS, LOOKS, w // LOOKS, LOOKS).mean(axis=(1, 3))
    right_small = to_u8(np.log(np.sqrt(ml) + EPS))
    right = np.repeat(np.repeat(right_small, LOOKS, axis=0), LOOKS, axis=1)

    canvas = np.full((h, 2 * w + GAP), 255, dtype=np.uint8)
    canvas[:, :w] = left
    canvas[:, w + GAP:] = right
    Image.fromarray(canvas).save(dst)
    print(f"wrote {dst}: {canvas.shape[1]}x{canvas.shape[0]} from {src} ({w}x{h})")


if __name__ == "__main__":
    main()
