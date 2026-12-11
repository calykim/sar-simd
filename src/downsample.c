/* downsample.c
 * First version of the multi-look downsample, scalar vs SSE only.
 * Averages intensity (re^2+im^2) over each 4x4 block, so a 512x512 tile
 * becomes 128x128 with less speckle. Averaging intensity, not amplitude, is
 * the physically correct way to multi-look.
 *
 * Unlike a per-pixel map this is a reduction (16 inputs -> 1 output), so the
 * SIMD version has to add across lanes with hadd.
 * The final version with more kernels and the assembly is multilook.c.
 *
 * build: gcc -O2 -msse4.1 -o downsample src/downsample.c -lm
 * run:   ./downsample input.sarf [out.pgm]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <pmmintrin.h>   /* SSE3: _mm_hadd_ps */

#define DS 4             /* downsample / multi-look factor, each direction */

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

/* SSE version (specialized to DS==4). For each output pixel we load 4
 * complex input pixels per row as two 128-bit vectors, deinterleave into
 * re[4]/im[4], square-and-add to get an intensity vector [I0 I1 I2 I3],
 * and accumulate over 4 rows. Two _mm_hadd_ps then fold the 4 lanes into
 * one number (the horizontal reduction).
 */
static void multilook_sse(const float *restrict in, float *restrict out,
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
                acc = _mm_add_ps(acc, I);             /* lane-wise over rows */
            }
            __m128 h = _mm_hadd_ps(acc, acc);          /* [a+b, c+d, a+b, c+d] */
            h = _mm_hadd_ps(h, h);                      /* sum of all 4 lanes  */
            out[(size_t)oy * OW + ox] = _mm_cvtss_f32(h) * inv;
        }
    }
}

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* log-scale a float image to 0..255 with a 2nd/98th percentile clip,
 * then write a binary PGM. Only used for the optional visual check.   */
static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}
static void write_log_pgm(const char *path, const float *img,
                          uint32_t w, uint32_t h)
{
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
    float *a = malloc(on * sizeof(float));
    float *b = malloc(on * sizeof(float));

    multilook_scalar(data, a, W, H);
    multilook_sse(data, b, W, H);

    /* self-check: largest disagreement between the two implementations */
    float maxerr = 0.0f, maxrel = 0.0f;
    for (size_t i = 0; i < on; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > maxerr) maxerr = d;
        float r = d / (fabsf(a[i]) + 1e-12f);
        if (r > maxrel) maxrel = r;
    }

    const int REPS = 300;
    double t0 = now();
    for (int r = 0; r < REPS; r++) multilook_scalar(data, a, W, H);
    double ts = (now() - t0) / REPS;
    t0 = now();
    for (int r = 0; r < REPS; r++) multilook_sse(data, b, W, H);
    double tv = (now() - t0) / REPS;

    printf("input         : %ux%u  ->  output %ux%u  (%dx multi-look)\n",
           W, H, OW, OH, DS);
    printf("max |diff|    : %.3e   (max rel %.3e)   %s\n", maxerr, maxrel,
           maxrel < 1e-4 ? "OK (matches scalar)" : "CHECK");
    printf("scalar        : %.3f ms  (%.1f Mpix/s in)\n", ts * 1e3, n / ts / 1e6);
    printf("SSE           : %.3f ms  (%.1f Mpix/s in)\n", tv * 1e3, n / tv / 1e6);
    printf("speedup       : %.2fx\n", ts / tv);

    if (argc >= 3) { write_log_pgm(argv[2], a, OW, OH); printf("wrote %s (%ux%u)\n", argv[2], OW, OH); }

    free(data); free(a); free(b);
    return 0;
}
