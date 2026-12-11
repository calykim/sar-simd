/* scalar.c
 * Scalar log-amplitude, one pixel at a time. This is the reference the SIMD
 * versions are checked and timed against.
 *
 * per pixel: log(sqrt(re*re + im*im) + eps), then mapped to 0..255 with a
 * 2nd/98th percentile clip and written as a PGM.
 *
 * build: gcc -O2 -o scalar src/scalar.c -lm
 * run:   ./scalar input.sarf output.pgm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

/* Read the .sarf header + interleaved float32 (re,im) payload.
 * Returns the pixel count via *n_pixels and dimensions via *w,*h.
 * The returned buffer holds 2*n_pixels floats: re0,im0,re1,im1,...    */
static float *read_sarf(const char *path, uint32_t *w, uint32_t *h,
                        size_t *n_pixels)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); exit(1); }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "SARF", 4) != 0) {
        fprintf(stderr, "not a .sarf file (bad magic)\n"); exit(1);
    }
    if (fread(w, 4, 1, f) != 1 || fread(h, 4, 1, f) != 1) {
        fprintf(stderr, "truncated header\n"); exit(1);
    }

    *n_pixels = (size_t)(*w) * (size_t)(*h);
    float *data = malloc(*n_pixels * 2 * sizeof(float));
    if (!data) { fprintf(stderr, "out of memory\n"); exit(1); }

    if (fread(data, sizeof(float), *n_pixels * 2, f) != *n_pixels * 2) {
        fprintf(stderr, "truncated pixel data\n"); exit(1);
    }
    fclose(f);
    return data;
}

/* main loop, the part the SIMD versions replace. no branches so the
 * comparison is fair. */
static void magnitude_log(const float *restrict in, float *restrict out,
                          size_t n_pixels)
{
    const float eps = 1e-12f;   /* keep log() away from zero */
    for (size_t i = 0; i < n_pixels; i++) {
        float re = in[2 * i + 0];
        float im = in[2 * i + 1];
        out[i] = logf(sqrtf(re * re + im * im) + eps);
    }
}

/* Compare function for qsort, used to find display percentiles. */
static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

/* Map log-magnitudes to 0..255. We clip at the 2nd and 98th percentiles
 * so a few extreme pixels don't wash out the rest. */
static void normalize_to_u8(const float *logmag, uint8_t *img, size_t n)
{
    float *sorted = malloc(n * sizeof(float));
    memcpy(sorted, logmag, n * sizeof(float));
    qsort(sorted, n, sizeof(float), cmp_float);

    float lo = sorted[(size_t)(0.02 * n)];
    float hi = sorted[(size_t)(0.98 * n)];
    float span = (hi > lo) ? (hi - lo) : 1.0f;
    free(sorted);

    for (size_t i = 0; i < n; i++) {
        float t = (logmag[i] - lo) / span;      /* 0..1 in the clip window */
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        img[i] = (uint8_t)(t * 255.0f + 0.5f);
    }
}

static void write_pgm(const char *path, const uint8_t *img,
                      uint32_t w, uint32_t h)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror("fopen"); exit(1); }
    fprintf(f, "P5\n%u %u\n255\n", w, h);       /* PGM binary header */
    fwrite(img, 1, (size_t)w * h, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s input.sarf output.pgm\n", argv[0]);
        return 1;
    }

    uint32_t w, h;
    size_t n;
    float *data = read_sarf(argv[1], &w, &h, &n);
    float *logmag = malloc(n * sizeof(float));
    uint8_t *img  = malloc(n);

    /* time only the core loop, averaged over a few runs */
    const int REPS = 20;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < REPS; r++)
        magnitude_log(data, logmag, n);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double per_run = secs / REPS;
    printf("scalar magnitude_log: %.3f ms/run  (%.1f Mpix/s)\n",
           per_run * 1e3, n / per_run / 1e6);

    normalize_to_u8(logmag, img, n);
    write_pgm(argv[2], img, w, h);
    printf("wrote %s (%ux%u)\n", argv[2], w, h);

    free(data); free(logmag); free(img);
    return 0;
}
