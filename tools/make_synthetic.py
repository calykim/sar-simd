#!/usr/bin/env python3
"""
make_synthetic.py - generate a fake SAR tile for testing without downloading.

Speckle comes from drawing re and im from a Gaussian (so magnitude is Rayleigh
distributed, same as real speckle). A few very bright point targets give it
the large dynamic range real scenes have.

Writes a .sarf file: "SARF", uint32 width, uint32 height, then interleaved
float32 re, im, re, im, ... (little-endian)
"""
import numpy as np
import struct
import sys

W, H = 512, 512          # tile size; small enough to iterate fast
rng = np.random.default_rng(301)   # fixed seed -> reproducible test data

# reflectivity map: low-frequency blobs so there is visible structure
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
reflect = (
    0.15                                             # dim baseline (water)
    + 0.6 * (np.sin(xx / 90.0) ** 2)                 # vertical bands
    * (np.cos(yy / 70.0) ** 2)                       # times horizontal bands
    + 0.3 * ((xx / W) * (yy / H))                    # a corner gradient
)

# speckle: complex Gaussian scaled by sqrt(reflectivity)
sigma = np.sqrt(reflect / 2.0)
re = rng.normal(0.0, sigma).astype(np.float32)
im = rng.normal(0.0, sigma).astype(np.float32)

# bright point targets (ships, corner reflectors)
for _ in range(12):
    py, px = rng.integers(0, H), rng.integers(0, W)
    amp = rng.uniform(20.0, 60.0)      # ~100x brighter than the background
    re[py, px] += amp
    im[py, px] += amp

# interleave and write
interleaved = np.empty((H * W * 2,), dtype=np.float32)
interleaved[0::2] = re.ravel()
interleaved[1::2] = im.ravel()

out = sys.argv[1] if len(sys.argv) > 1 else "synthetic.sarf"
with open(out, "wb") as f:
    f.write(b"SARF")
    f.write(struct.pack("<II", W, H))
    f.write(interleaved.tobytes())

mag = np.sqrt(re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2)
print(f"wrote {out}: {W}x{H} pixels")
print(f"magnitude range: {mag.min():.4g} .. {mag.max():.4g} "
      f"(dynamic range ~{mag.max()/max(mag[mag>0].min(),1e-9):.0f}x)")
