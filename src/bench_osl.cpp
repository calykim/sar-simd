/* bench_osl.cpp
 * Log-amplitude using the SIMD log() from Dr. Lawlor's osl/floats.h instead of
 * my log_ps / log256_ps. floats::n is 4 with SSE flags and 8 with AVX flags,
 * so the same code builds at either width.
 *
 * The class works on planar data (separate re[] and im[]), so the interleaved
 * input is split once before timing.
 *
 * build: g++ -O2 -msse4.1 -o bench_osl     src/bench_osl.cpp
 *        g++ -O2 -mavx2   -o bench_osl_avx src/bench_osl.cpp
 * run:   ./bench_osl input.sarf
 *
 * osl/floats.h is by Dr. Orion Lawlor (public domain). Its log() uses the same
 * sse_mathfun / Cephes method as log_ps in bench.c.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <ctime>
#include "osl/floats.h"

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* scalar reference on planar data (libm) */
static void planar_scalar(const float *re, const float *im, float *out, size_t n) {
    for (size_t i = 0; i < n; i++)
        out[i] = logf(sqrtf(re[i] * re[i] + im[i] * im[i]) + 1e-12f);
}

/* osl version: n lanes at a time, n = 4 (SSE) or 8 (AVX) */
static void planar_osl(const float *re, const float *im, float *out, size_t n) {
    size_t i = 0;
    for (; i + floats::n <= n; i += floats::n) {
        floats r(&re[i]);
        floats m(&im[i]);
        floats mag = sqrt(r * r + m * m);          /* osl's sqrt() */
        floats lg  = log(mag + floats(1e-12f));    /* osl's log()  */
        lg.store(&out[i]);
    }
    for (; i < n; i++)                             /* scalar tail */
        out[i] = logf(sqrtf(re[i] * re[i] + im[i] * im[i]) + 1e-12f);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s input.sarf\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    char magic[4]; uint32_t w, h;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "SARF", 4) != 0 ||
        fread(&w, 4, 1, f) != 1 || fread(&h, 4, 1, f) != 1) {
        fprintf(stderr, "bad .sarf header\n"); return 1;
    }
    size_t n = (size_t)w * h;
    float *data = (float *)malloc(n * 2 * sizeof(float));
    if (fread(data, sizeof(float), n * 2, f) != n * 2) {
        fprintf(stderr, "truncated .sarf data\n"); return 1;
    }
    fclose(f);

    /* deinterleave interleaved re,im -> planar re[], im[] (prep, not timed) */
    float *re = (float *)malloc(n * sizeof(float));
    float *im = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) { re[i] = data[2 * i]; im[i] = data[2 * i + 1]; }

    float *a = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));

    planar_scalar(re, im, a, n);
    planar_osl(re, im, b, n);

    float maxerr = 0.0f;
    for (size_t i = 0; i < n; i++) { float d = fabsf(a[i] - b[i]); if (d > maxerr) maxerr = d; }

    const int REPS = 200;
    double t0 = now();
    for (int r = 0; r < REPS; r++) planar_scalar(re, im, a, n);
    double ts = (now() - t0) / REPS;
    t0 = now();
    for (int r = 0; r < REPS; r++) planar_osl(re, im, b, n);
    double to = (now() - t0) / REPS;

    printf("pixels          : %zu (%ux%u)\n", n, w, h);
    printf("osl floats width: %d (%s)\n", (int)floats::n,
           floats::n == 8 ? "AVX, 8-wide" : "SSE, 4-wide");
    printf("max |diff|      : %.3e   %s\n", maxerr,
           maxerr < 1e-3 ? "OK (matches scalar)" : "FAIL");
    printf("scalar (planar) : %.3f ms  (%.1f Mpix/s)   1.00x\n", ts * 1e3, n / ts / 1e6);
    printf("osl::log        : %.3f ms  (%.1f Mpix/s)   %.2fx\n", to * 1e3, n / to / 1e6, ts / to);

    free(data); free(re); free(im); free(a); free(b);
    return 0;
}
