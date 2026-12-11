# SIMD SAR image processing - CS 301 final
CC      = gcc
CXX     = g++
CFLAGS  = -O2 -Wall -Wextra
SSE     = -msse4.1
AVX2    = -mavx2 -mfma
LDLIBS  = -lm

all: scalar bench downsample multilook

# per-pixel log-amplitude kernel (first direction)
scalar: src/scalar.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

bench: src/bench.c
	$(CC) $(CFLAGS) $(SSE) -o $@ $< $(LDLIBS)

# same log-amplitude benchmark, built with AVX2 so the 8-wide kernel runs
bench_avx2: src/bench.c
	$(CC) $(CFLAGS) $(AVX2) -o $@ $< $(LDLIBS)

# log-amplitude using the instructor's osl/floats.h SIMD class (C++).
# The same source compiles 4-wide (SSE) or 8-wide (AVX) by the -m flag.
# -include smmintrin.h because floats.h uses an SSE4.1 intrinsic but only
# includes the SSE2 header
bench_osl: src/bench_osl.cpp src/osl/floats.h
	$(CXX) $(CFLAGS) $(SSE) -include smmintrin.h -o $@ src/bench_osl.cpp
bench_osl_avx: src/bench_osl.cpp src/osl/floats.h
	$(CXX) $(CFLAGS) $(AVX2) -o $@ src/bench_osl.cpp

# multi-look downsample: early two-way version (kept for reference)
downsample: src/downsample.c
	$(CC) $(CFLAGS) $(SSE) -o $@ $< $(LDLIBS)

# multi-look downsample: final version (scalar / SSE x2 / asm)
multilook: src/multilook.c src/multilook_asm.s
	$(CC) $(CFLAGS) $(SSE) -o $@ src/multilook.c src/multilook_asm.s $(LDLIBS)

# same program, built with AVX2 so the 8-wide kernel is included
multilook_avx2: src/multilook.c src/multilook_asm.s
	$(CC) $(CFLAGS) $(AVX2) -o $@ src/multilook.c src/multilook_asm.s $(LDLIBS)

# runs on synthetic data (no download needed)
test: scalar
	python3 tools/make_synthetic.py synthetic.sarf
	./scalar synthetic.sarf out_log.pgm

race: bench
	python3 tools/make_synthetic.py synthetic.sarf
	./bench synthetic.sarf

# log-amplitude: scalar vs SSE vs AVX2 (8-wide). Needs a CPU with AVX2.
race-avx2: bench_avx2
	python3 tools/make_synthetic.py synthetic.sarf
	./bench_avx2 synthetic.sarf

# log-amplitude via the instructor's floats class: 4-wide then 8-wide
race-osl: bench_osl bench_osl_avx
	python3 tools/make_synthetic.py synthetic.sarf
	./bench_osl synthetic.sarf
	./bench_osl_avx synthetic.sarf

# scalar vs SSE vs assembly, writes an image
multilook-run: multilook
	python3 tools/make_synthetic.py synthetic.sarf
	./multilook synthetic.sarf ds_out.pgm

# same, with AVX2 built in (needs a CPU with AVX2: grep avx2 /proc/cpuinfo)
multilook-avx2-run: multilook_avx2
	python3 tools/make_synthetic.py synthetic.sarf
	./multilook_avx2 synthetic.sarf ds_out.pgm

clean:
	rm -f scalar bench bench_avx2 bench_osl bench_osl_avx downsample multilook multilook_avx2 *.sarf *.pgm

.PHONY: all test race race-avx2 race-osl multilook-run multilook-avx2-run clean
