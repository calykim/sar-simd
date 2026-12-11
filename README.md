# Making satellite radar viewable, fast

**SIMD and hand written assembly on SAR imagery.** CS 301 semester project. Caleb Kim.

Raw SAR data isn't a picture. Each pixel is a complex number and you've got to do
proper arithmetic on every single one of millions of pixels to actually get a
scene that you can look at. This project takes the standard SAR display code,
implements it in a number of different ways (scalar C, SSE intrinsics and hand
written x86-64 assembly) and then benchmarks them all against each other on
actual Sentinel-1 data to see just how much speed the vector units and a bit of
hand tuning actually deliver.

![Single-look input next to the 4x multi-look output on a real Sentinel-1 scene](real_compare.png)

*Left: a single look SAR tile, very speckled. Right: the same area after 4x
multi-looking. The speckle has been averaged down and the structure is now much
more evident.*

I work at the Alaska Satellite Facility so we're surrounded by SAR data all the
time. SAR is the satellite imaging that works through the clouds and at night
(it's the only type of satellite imaging that can do that) as it generates its
own radar signal rather than relying on reflected sunlight. That's why it's such
an important type of data in a place like Alaska where it's cloudy and dark for
so much of the year. "Just display the data" is a very real performance issue
and a perfectly legitimate reason for using the sorts of things that this course
is all about: SIMD, assembly and benchmarking.

## Background on the data

Each SAR pixel is a complex number `(re, im)` with a real and an imaginary part.
The intensity is

    I = re*re + im*im

Intensity has a massive range (calm water will reflect almost nothing and a metal
roof or a ship can be millions of times brighter). That's why you can't just map
the raw values to screen brightness as you end up with a completely black image
and a few white dots.

To generate the data without having to go and download the multi-gigabyte scenes
I've written a synthetic data generator which essentially just reproduces the two
things that actually matter: the speckle (the speckled texture that comes from the
SAR physics which I get for free by just drawing the re and im from a Gaussian)
and a very large dynamic range with a few very bright point targets. I've also
defined a very compact `.sarf` format (described at the bottom) so the C code
doesn't have to go through the bother of parsing a GeoTIFF at all. There's a
Python step that takes the real Sentinel-1 data and converts it into that format.

## Multi-look downsampling

In SAR terms 'multi-looking' means you're averaging the intensity over a
neighborhood to both downsample the image and reduce the speckle. What I'm doing
is averaging each 4x4 block of input pixels down to a single output pixel:

    out = mean( re*re + im*im  over the 16 samples in the 4x4 block )

One thing to get absolutely right: you average in the intensity (power) domain not
the amplitude domain. Averaging in the amplitude domain is a very common mistake
and gives the wrong physical answer. That whole line of thinking came about as a
result of my instructor's comment. My original idea was simply the per pixel log
amplitude display map and he pointed out that downsampling is not only useful,
it's in fact a lot more interesting to do in order to speed things up. He was
absolutely right.

A per pixel map (e.g. a log-amplitude map) is "embarrassingly parallel" in that
each output pixel is a function of exactly one input pixel so SIMD just streams
through memory. A block average is a reduction though: you've got multiple inputs
being reduced to a single output. With SIMD you're going to have to do the
horizontal (lane to lane) operations to combine the values that are in different
lanes of the vector register and that's the bottleneck of SIMD. The downsample
therefore has something that you can actually tune by hand.

I did the same 4x multi-look four ways:

**Scalar C.** A plain nested loop, one block at a time. That's the baseline and
the correctness reference. All the other versions are compared against it on
every run so a wrong answer is immediately obvious.

**SSE with deinterleaving.** My first SIMD version. The SSE registers hold 4
floats. My data is interleaved `re, im, re, im, ...` so to compute
`re*re + im*im` I used the shuffle instructions to put the reals and the
imaginaries into separate registers, square each and add. That worked and it was
faster than the scalar version, the shuffles just being complete overhead.

**SSE sum-of-squares.** Then I saw something. To get one output pixel I'm summing
`re*re + im*im` over all 16 samples in the block. That's the same as summing the
square of every float in the block as I'm adding them all up in any case. The
pairing of a real with its own imaginary doesn't actually matter in the end as
it's all going into that one big sum. So I just load the interleaved floats,
square them and accumulate. That was by far the biggest single performance gain
in the project and it actually simplified the code rather than made it any more
complex.

**Hand-written assembly.** I wrote the sum of squares kernel in x86-64 assembly
(`src/multilook_asm.s`) so that I have full control over every instruction and
register rather than just using the compiler. My very first assembly version was
in fact slower than the compiler's version of the same algorithm. I'd written a
very literal 4 iteration loop with a single accumulator so every add was dependent
on the previous one (a dependency chain that the CPU couldn't overlap). I fixed it
by unrolling the 4 row loop completely (it's always exactly 4 rows) and using two
separate accumulators so the CPU could work on both addition chains in parallel.
That took the assembly from about 1.5x to about 1.7x, close to the compiler's
version but still a bit behind it. Breaking dependency chains turned out to matter just as much
as the instructions themselves.

## Results

On the real 512x512 Sentinel-1 tile (the actual speedups will vary from machine to
machine; all the SIMD versions are in agreement with the scalar reference to within
about 5e-7):

| kernel      | speedup vs scalar | what it shows |
|-------------|-------------------|---------------|
| scalar      | 1.00x             | reference |
| sse_deint   | ~1.7x             | SSE, with re/im deinterleave shuffles |
| sse_sumsq   | ~2.1x             | SSE, no shuffles (sum-of-squares) |
| asm_sumsq   | ~1.7x             | hand-written assembly, unrolled + 2 accumulators |

And the log-amplitude display kernel:

| kernel        | speedup vs scalar |
|---------------|-------------------|
| scalar        | 1.00x             |
| SSE (4-wide)  | ~3.0x             |
| AVX2 (8-wide) | ~5.1x             |

### AVX2

My instructor suggested I give an 8-wide `__m256` chunk size a go to see if it
would beat the 4-wide SSE. I ran it on both kernels and it produced by far the
most interesting result of the whole project. On the downsample the AVX2 made
absolutely no difference. That kernel is memory bound in the sense that it reads
every input pixel exactly once and does very little computation per pixel, so the
bottleneck is how quickly memory can feed the CPU rather than how wide the vectors
are. The log-amplitude kernel on the other hand got around 70% faster than SSE.
That kernel is compute bound (a sqrt and a multi-term log polynomial per pixel)
so doing 8 pixels per instruction rather than 4 is a very real gain.

So the lesson isn't "AVX2 is faster" or "AVX2 is pointless", it's that vector
width only helps when you're compute bound. (The port of the log to 8-wide
`log256_ps` did require a lane crossing permute to deinterleave the re/im, as a
shuffle only rearranges within each of the 128-bit halves of a 256-bit register.
There's no such restriction in the 128-bit SSE version.)

### Dr. Lawlor's floats class

After seeing the proof of concept my instructor (Dr. Orion Lawlor) pointed me at
the SIMD `log()` in his `osl/floats.h`. So I wired that into the log-amplitude
kernel (`src/bench_osl.cpp`). His class is an operator overloading wrapper where a
`floats` holds 4 values (SSE) or 8 values (AVX). You write your normal looking
math (`sqrt(r*r + m*m)`) and the same source compiles to either width just by
changing the `-m` compiler flag. It confirmed my own log (his `log()` and my hand
rolled `log_ps`/`log256_ps` both match the scalar `logf` to about 5e-7, which
makes sense as we're both using the same sse_mathfun/Cephes method), and it
turned the "try a wider chunk size" experiment into a one flag recompile instead
of a second hand written kernel.

## Next

Honestly the biggest thing I took away is that the best optimization in the
project (getting rid of the deinterleave) came from understanding the math, not
from a clever instruction. If I kept going I'd tile the downsample for cache,
since it's memory bound and that's probably a bigger win than any vector trick,
especially chained straight into the log. It would also be easy to multi-thread
because the image breaks into independent regions. And I've got the Sentinel-1 to
`.sarf` prep sorted, so the next step is pulling a bigger Alaska scene with my
Earthdata login and making a real speckle reduced product.

## Building

Needs `gcc` and `python3` (with numpy).

    make                  # build everything
    make multilook-run    # scalar vs SSE vs assembly, writes ds_out.pgm
    make test             # scalar log-amplitude -> out_log.pgm
    make race             # log-amplitude: scalar vs SSE
    make clean

`make multilook-run` generates the synthetic `synthetic.sarf` tile first so it
works with no download. If your CPU has AVX2
(`grep -o avx2 /proc/cpuinfo | head -1`):

    make multilook-avx2-run    # downsample, 8-wide
    make race-avx2             # log-amplitude: scalar vs AVX2
    make race-osl              # log via Dr. Lawlor's floats.h, SSE then AVX

A `.pgm` opens in most image viewers, or convert it:

    python3 -c "from PIL import Image; Image.open('ds_out.pgm').save('ds_out.png')"

To run on real Sentinel-1 data, download an SLC scene from ASF
(search.asf.alaska.edu or `asf_search`, needs an Earthdata Login), check the
measurement GeoTIFF with `gdalinfo <scene>.SAFE/measurement/*.tiff | head`
(should be `Type=CInt16`), then crop a tile and run it:

    pip install rasterio
    python3 tools/prep_slc.py <...>.tiff tile.sarf --row 4000 --col 8000 --width 512 --height 512
    ./multilook tile.sarf tile_ds.pgm

Files:

    src/scalar.c          scalar log-amplitude baseline + PGM output
    src/bench.c           log-amplitude: scalar vs SSE vs AVX2 (vectorized log)
    src/downsample.c      multi-look: early scalar-vs-SSE version (proof of concept)
    src/multilook.c       multi-look: final benchmark
    src/multilook_asm.s   multi-look: hand-written x86-64 assembly kernel
    src/bench_osl.cpp     log-amplitude using Dr. Lawlor's osl/floats.h
    src/osl/floats.h      Dr. Lawlor's SIMD class, included unmodified
    tools/make_synthetic.py   generate a synthetic SAR tile (no download)
    tools/prep_slc.py         crop a real Sentinel-1 SLC into a .sarf
    make_figures.py           single-look vs multi-look comparison figure
    slides/               the final presentation
    real_compare.png, ds_compare.png   the comparison figures

The `.sarf` file is little-endian: `"SARF"` (4 bytes), then uint32 width, uint32
height, then width*height*2 float32s of interleaved re, im. Width and height need
to be multiples of 4 (the downsample factor), so crop to a multiple of 4.

## Citations

* Multi-looking and SAR intensity follow standard SAR processing (e.g. ESA
  Sentinel-1 documentation and ASF's own pipelines).
* The vectorized `log()` in `src/bench.c` (`log_ps` / `log256_ps`) uses the
  IEEE-754 exponent/mantissa decomposition from the Cephes / sse_mathfun approach.
* `src/osl/floats.h` is by Dr. Orion Lawlor (public domain), included unmodified and
  used in `src/bench_osl.cpp`.
* Everything else (the `.sarf` format, both of the SIMD downsample kernels, the
  hand-written assembly, the AVX2 log port, the benchmark harness and the data
  tooling) is my own work.
