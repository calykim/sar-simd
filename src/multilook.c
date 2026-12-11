/* multilook.c
 * 4x4 multi-look (average intensity re^2+im^2 over each block), done several
 * ways: scalar, SSE with shuffles, SSE sum of squares, the assembly version in
 * multilook_asm.s, and AVX2 if built with -mavx2. Each one is checked against
 * the scalar result every run.
 *
 * build: gcc -O2 -msse4.1 -o multilook src/multilook.c src/multilook_asm.s -lm
 * run:   ./multilook input.sarf [out.pgm]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <pmmintrin.h>   /* SSE3: _mm_hadd_ps */
#ifdef __AVX2__
#include <immintrin.h>
#endif

#define DS 4             /* downsample / multi-look factor, each direction */

/* The hand-written assembly kernel (src/multilook_asm.s). */
extern void multilook_asm(const float *in, float *out, unsigned W, unsigned H);

/* scalar reference: average intensity over each DSxDS block */
static void multilook_scalar(const float *restrict in, float *restrict out,
                             uint32_t W, uint32_t H)
{
    uint32_t OW = W / DS, OH = H / DS;
    const float inv = 1.0f / (float)(DS * DS);
    for (uint32_t oy = 0; oy < OH; oy++) {
        for (uint32_t ox = 0; ox < OW; ox++) {
            float s = 0.0f;
            for (int dy = 0; dy < DS; dy++) {
                const float *row = &in[2 * (((size_t)oy * DS + dy) * W + (size_t)ox * DS)];
                for (int dx = 0; dx < DS; dx++) {
                    float re = row[2 * dx + 0];
                    float im = row[2 * dx + 1];
                    s += re * re + im * im;
                }
            }
            out[(size_t)oy * OW + ox] = s * inv;
        }
    }
}

/* SSE, deinterleaving re/im with shuffles (the original approach). */
static void multilook_sse_deint(const float *restrict in, float *restrict out,
                                uint32_t W, uint32_t H)
{
    uint32_t OW = W / DS, OH = H / DS;
    const float inv = 1.0f / (float)(DS * DS);
    for (uint32_t oy = 0; oy < OH; oy++) {
        for (uint32_t ox = 0; ox < OW; ox++) {
            __m128 acc = _mm_setzero_ps();
            for (int dy = 0; dy < DS; dy++) {
                const float *row = &in[2 * (((size_t)oy * DS + dy) * W + (size_t)ox * DS)];
                __m128 a  = _mm_loadu_ps(row);        /* re0 im0 re1 im1 */
                __m128 b  = _mm_loadu_ps(row + 4);    /* re2 im2 re3 im3 */
                __m128 re = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
                __m128 im = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
                __m128 I  = _mm_add_ps(_mm_mul_ps(re, re), _mm_mul_ps(im, im));
                acc = _mm_add_ps(acc, I);
            }
            __m128 h = _mm_hadd_ps(acc, acc);
            h = _mm_hadd_ps(h, h);
            out[(size_t)oy * OW + ox] = _mm_cvtss_f32(h) * inv;
        }
    }
}

/* SSE, sum-of-squares: no deinterleave. Every float in the block gets
 * summed, so squaring the interleaved data and adding it gives the same
 * re^2+im^2 total with no shuffles.
 */
static void multilook_sse_sumsq(const float *restrict in, float *restrict out,
                                uint32_t W, uint32_t H)
{
    uint32_t OW = W / DS, OH = H / DS;
    const float inv = 1.0f / (float)(DS * DS);
    for (uint32_t oy = 0; oy < OH; oy++) {
        for (uint32_t ox = 0; ox < OW; ox++) {
            __m128 acc = _mm_setzero_ps();
            for (int dy = 0; dy < DS; dy++) {
                const float *row = &in[2 * (((size_t)oy * DS + dy) * W + (size_t)ox * DS)];
                __m128 a = _mm_loadu_ps(row);         /* re0 im0 re1 im1 */
                __m128 b = _mm_loadu_ps(row + 4);     /* re2 im2 re3 im3 */
                acc = _mm_add_ps(acc, _mm_mul_ps(a, a));
                acc = _mm_add_ps(acc, _mm_mul_ps(b, b));
            }
            __m128 h = _mm_hadd_ps(acc, acc);
            h = _mm_hadd_ps(h, h);
            out[(size_t)oy * OW + ox] = _mm_cvtss_f32(h) * inv;
        }
    }
}

#ifdef __AVX2__
/* AVX2, sum-of-squares, 8 floats (one full input row) per load. */
static void multilook_avx2_sumsq(const float *restrict in, float *restrict out,
                                 uint32_t W, uint32_t H)
{
    uint32_t OW = W / DS, OH = H / DS;
    const float inv = 1.0f / (float)(DS * DS);
    for (uint32_t oy = 0; oy < OH; oy++) {
        for (uint32_t ox = 0; ox < OW; ox++) {
            __m256 acc = _mm256_setzero_ps();
            for (int dy = 0; dy < DS; dy++) {
                const float *row = &in[2 * (((size_t)oy * DS + dy) * W + (size_t)ox * DS)];
                __m256 v = _mm256_loadu_ps(row);      /* all 8 floats of the row */
                acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
            }
            /* horizontal sum of 8 lanes */
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s  = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            out[(size_t)oy * OW + ox] = _mm_cvtss_f32(s) * inv;
        }
    }
}
#endif

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static float max_rel_err(const float *ref, const float *x, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(ref[i] - x[i]) / (fabsf(ref[i]) + 1e-12f);
        if (d > m) m = d;
    }
    return m;
}

/* time a kernel over REPS runs, return ms/run */
#define REPS 400
static double time_kernel(void (*fn)(const float*, float*, uint32_t, uint32_t),
                          const float *in, float *out, uint32_t W, uint32_t H) {
    double t0 = now();
    for (int r = 0; r < REPS; r++) fn(in, out, W, H);
    return (now() - t0) / REPS;
}

/* PGM writer for the optional visual check (log-scaled). */
static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}
static void write_log_pgm(const char *path, const float *img, uint32_t w, uint32_t h) {
    size_t n = (size_t)w * h;
    float *lg = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) lg[i] = logf(img[i] + 1e-12f);
    float *sorted = malloc(n * sizeof(float));
    memcpy(sorted, lg, n * sizeof(float));
    qsort(sorted, n, sizeof(float), cmp_float);
    float lo = sorted[(size_t)(0.02 * n)], hi = sorted[(size_t)(0.98 * n)];
    float span = (hi > lo) ? hi - lo : 1.0f;
    free(sorted);
    uint8_t *u8 = malloc(n);
    for (size_t i = 0; i < n; i++) {
        float t = (lg[i] - lo) / span;
        if (t < 0) t = 0;
        if (t > 1) t = 1;
        u8[i] = (uint8_t)(t * 255.0f + 0.5f);
    }
    FILE *f = fopen(path, "wb");
    if (f) { fprintf(f, "P5\n%u %u\n255\n", w, h); fwrite(u8, 1, n, f); fclose(f); }
    free(lg); free(u8);
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s input.sarf [out.pgm]\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    char magic[4]; uint32_t W, H;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "SARF", 4) != 0 ||
        fread(&W, 4, 1, f) != 1 || fread(&H, 4, 1, f) != 1) {
        fprintf(stderr, "bad .sarf header\n"); return 1;
    }
    size_t n = (size_t)W * H;
    float *data = malloc(n * 2 * sizeof(float));
    if (fread(data, sizeof(float), n * 2, f) != n * 2) {
        fprintf(stderr, "truncated .sarf data\n"); return 1;
    }
    fclose(f);

    uint32_t OW = W / DS, OH = H / DS;
    size_t on = (size_t)OW * OH;
    float *ref  = malloc(on * sizeof(float));
    float *out  = malloc(on * sizeof(float));

    /* scalar reference first */
    multilook_scalar(data, ref, W, H);
    double t_scalar = time_kernel(multilook_scalar, data, ref, W, H);

    printf("input   : %ux%u  ->  output %ux%u   (%dx multi-look, %d reps)\n",
           W, H, OW, OH, DS, REPS);
    printf("%-14s %10s %12s %8s   %s\n", "kernel", "ms/run", "Mpix/s in", "speedup", "vs scalar");
    printf("%-14s %10.4f %12.1f %8s   %s\n", "scalar", t_scalar * 1e3,
           n / t_scalar / 1e6, "1.00x", "(reference)");

    struct { const char *name; void (*fn)(const float*, float*, uint32_t, uint32_t); } kernels[] = {
        { "sse_deint",  multilook_sse_deint  },
        { "sse_sumsq",  multilook_sse_sumsq  },
#ifdef __AVX2__
        { "avx2_sumsq", multilook_avx2_sumsq },
#endif
    };
    for (size_t k = 0; k < sizeof(kernels)/sizeof(kernels[0]); k++) {
        kernels[k].fn(data, out, W, H);
        float e = max_rel_err(ref, out, on);
        double t = time_kernel(kernels[k].fn, data, out, W, H);
        printf("%-14s %10.4f %12.1f %7.2fx   max rel %.2e %s\n",
               kernels[k].name, t * 1e3, n / t / 1e6, t_scalar / t, e,
               e < 1e-4 ? "OK" : "FAIL");
    }

    /* the hand-written assembly kernel (same signature, timed the same way) */
    multilook_asm(data, out, W, H);
    {
        float e = max_rel_err(ref, out, on);
        double t0 = now();
        for (int r = 0; r < REPS; r++) multilook_asm(data, out, W, H);
        double t = (now() - t0) / REPS;
        printf("%-14s %10.4f %12.1f %7.2fx   max rel %.2e %s\n",
               "asm_sumsq", t * 1e3, n / t / 1e6, t_scalar / t, e,
               e < 1e-4 ? "OK" : "FAIL");
    }

    if (argc >= 3) { write_log_pgm(argv[2], ref, OW, OH); printf("wrote %s (%ux%u)\n", argv[2], OW, OH); }

    free(data); free(ref); free(out);
    return 0;
}
