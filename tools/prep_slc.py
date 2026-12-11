#!/usr/bin/env python3
"""
prep_slc.py - crop a tile from a Sentinel-1 SLC GeoTIFF and write a .sarf.

The pixel data is in <scene>.SAFE/measurement/*.tiff, stored as CInt16
(complex 16-bit int). rasterio reads it as a complex array, which gets split
into float32 re and im and interleaved.

usage:
    pip install rasterio
    python3 prep_slc.py <scene>.SAFE/measurement/xxx.tiff tile.sarf \
        --row 4000 --col 8000 --width 512 --height 512

gdalinfo on the tiff shows the type (should be CInt16) and raster size. SLC
scenes are tens of thousands of pixels across with a black border, so the
--row/--col window needs to be inside the image and over land.
"""
import argparse, struct, sys
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tiff", help="path to a Sentinel-1 SLC measurement .tiff")
    ap.add_argument("out",  help="output .sarf path")
    ap.add_argument("--row",    type=int, default=0,   help="top edge of crop")
    ap.add_argument("--col",    type=int, default=0,   help="left edge of crop")
    ap.add_argument("--width",  type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    args = ap.parse_args()

    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        sys.exit("need rasterio:  pip install rasterio")

    with rasterio.open(args.tiff) as ds:
        print(f"scene: {ds.width} x {ds.height}, dtype={ds.dtypes[0]}")
        if args.col + args.width > ds.width or args.row + args.height > ds.height:
            sys.exit("crop window falls outside the scene; adjust --row/--col")

        win = Window(args.col, args.row, args.width, args.height)
        block = ds.read(1, window=win)          # complex array, shape (h, w)

    # complex -> float32 re and im (rasterio gives complex64 for CInt16)
    re = np.real(block).astype(np.float32)
    im = np.imag(block).astype(np.float32)

    h, w = re.shape
    interleaved = np.empty((h * w * 2,), dtype=np.float32)
    interleaved[0::2] = re.ravel()
    interleaved[1::2] = im.ravel()

    with open(args.out, "wb") as f:
        f.write(b"SARF")
        f.write(struct.pack("<II", w, h))
        f.write(interleaved.tobytes())

    mag = np.sqrt(re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2)
    print(f"wrote {args.out}: {w}x{h}")
    print(f"magnitude range: {mag.min():.4g} .. {mag.max():.4g}")

if __name__ == "__main__":
    main()
