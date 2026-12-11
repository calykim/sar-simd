/* bench.c
 * Log-amplitude kernel, scalar vs SSE (and AVX2 with -mavx2). Checks the SIMD
 * output against scalar, prints the max error, and times both.
 *
 * sqrt has a SIMD instruction (sqrtps) but log doesn't, so log_ps() splits each
 * float into exponent and mantissa:
 *     x = 2^e * m,  m in [1,2)
 *     log(x) = e*log(2) + log(m)
 * e comes from the exponent bits and log(m) is a polynomial. This is the
 * Cephes / sse_mathfun method. The result is close to logf but not bit-exact.
 *
 * build: gcc -O2 -msse4.1 -o bench src/bench.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <smmintrin.h>   /* SSE4.1 */
#ifdef __AVX2__
#include <immintrin.h>   /* AVX2: __m256, 8-wide */
#endif

/* scalar reference: identical math to scalar.c */
static void magnitude_log_scalar(const float *restrict in,
                                 float *restrict out, size_t n)
{
    const float eps = 1e-12f;
    for (size_t i = 0; i < n; i++) {
        float re = in[2*i+0], im = in[2*i+1];
        out[i] = logf(sqrtf(re*re + im*im) + eps);
    }
}

/* log_ps: natural log of 4 packed floats, via IEEE-754 decomposition */
static inline __m128 log_ps(__m128 x)
{
    const __m128  one   = _mm_set1_ps(1.0f);
    const __m128i mant  = _mm_set1_epi32(~0x7f800000); /* mantissa bits mask */
    const __m128  half  = _mm_set1_ps(0.5f);
    const __m128  SQRTHF = _mm_set1_ps(0.707106781186547524f);

    /* e = exponent field - 127  (the power-of-two part) */
    __m128i bits = _mm_castps_si128(x);
    __m128  e = _mm_cvtepi32_ps(
                    _mm_sub_epi32(_mm_srli_epi32(bits, 23),
                                  _mm_set1_epi32(0x7f)));
    e = _mm_add_ps(e, one);

    /* m = mantissa forced into [0.5,1) by zeroing exponent, setting it to 0.5 */
    x = _mm_or_ps(_mm_and_ps(x, _mm_castsi128_ps(mant)), half);

    /* center the polynomial: if m < sqrt(0.5), stretch toward 1 */
    __m128 lt = _mm_cmplt_ps(x, SQRTHF);
    e = _mm_sub_ps(e, _mm_and_ps(one, lt));
    x = _mm_add_ps(x, _mm_and_ps(x, lt));
    x = _mm_sub_ps(x, one);

    __m128 z = _mm_mul_ps(x, x);

    /* 8th-degree polynomial for log(1+x), Horner form */
    __m128 y = _mm_set1_ps( 7.0376836292E-2f);
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps(-1.1514610310E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps( 1.1676998740E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps(-1.2420140846E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps( 1.4249322787E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps(-1.6668057665E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps( 2.0000714765E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps(-2.4999993993E-1f));
    y = _mm_add_ps(_mm_mul_ps(y, x), _mm_set1_ps( 3.3333331174E-1f));
    y = _mm_mul_ps(y, x);
    y = _mm_mul_ps(y, z);

    /* reassemble: log(x) = e*log2 + poly - 0.5*z + x */
    y = _mm_add_ps(y, _mm_mul_ps(e, _mm_set1_ps(-2.12194440e-4f)));
    y = _mm_sub_ps(y, _mm_mul_ps(half, z));
    x = _mm_add_ps(x, y);
    x = _mm_add_ps(x, _mm_mul_ps(e, _mm_set1_ps(0.693359375f)));
    return x;
}

/* SSE kernel: 4 pixels per iteration */
static void magnitude_log_sse(const float *restrict in,
                              float *restrict out, size_t n)
{
    const __m128 eps = _mm_set1_ps(1e-12f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        /* data is interleaved re,im,re,im -> deinterleave into re[4],im[4] */
        __m128 a = _mm_loadu_ps(&in[2*i    ]);  /* re0 im0 re1 im1 */
        __m128 b = _mm_loadu_ps(&in[2*i + 4]);  /* re2 im2 re3 im3 */
        __m128 re = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2,0,2,0));
        __m128 im = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3,1,3,1));

        __m128 mag2 = _mm_add_ps(_mm_mul_ps(re,re), _mm_mul_ps(im,im));
        __m128 mag  = _mm_sqrt_ps(mag2);            /* sqrtps: one instruction */
        __m128 r    = log_ps(_mm_add_ps(mag, eps));
        _mm_storeu_ps(&out[i], r);
    }
    /* tail: leftover pixels done scalar */
    const float e = 1e-12f;
    for (; i < n; i++) {
        float rr = in[2*i], ii = in[2*i+1];
        out[i] = logf(sqrtf(rr*rr + ii*ii) + e);
    }
}

#ifdef __AVX2__
/* log256_ps: the same IEEE-754 log, 8 lanes at a time (AVX2). Direct port
 * of log_ps from __m128 to __m256, to try the wider chunk size.
 */
static inline __m256 log256_ps(__m256 x)
{
    const __m256  one    = _mm256_set1_ps(1.0f);
    const __m256i mant   = _mm256_set1_epi32(~0x7f800000);
    const __m256  half   = _mm256_set1_ps(0.5f);
    const __m256  SQRTHF = _mm256_set1_ps(0.707106781186547524f);

    __m256i bits = _mm256_castps_si256(x);
    __m256  e = _mm256_cvtepi32_ps(
                    _mm256_sub_epi32(_mm256_srli_epi32(bits, 23),
                                     _mm256_set1_epi32(0x7f)));
    e = _mm256_add_ps(e, one);

    x = _mm256_or_ps(_mm256_and_ps(x, _mm256_castsi256_ps(mant)), half);

    __m256 lt = _mm256_cmp_ps(x, SQRTHF, _CMP_LT_OS);
    e = _mm256_sub_ps(e, _mm256_and_ps(one, lt));
    x = _mm256_add_ps(x, _mm256_and_ps(x, lt));
    x = _mm256_sub_ps(x, one);

    __m256 z = _mm256_mul_ps(x, x);

    __m256 y = _mm256_set1_ps( 7.0376836292E-2f);
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(-1.1514610310E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps( 1.1676998740E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(-1.2420140846E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps( 1.4249322787E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(-1.6668057665E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps( 2.0000714765E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(-2.4999993993E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps( 3.3333331174E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_mul_ps(y, z);

    y = _mm256_add_ps(y, _mm256_mul_ps(e, _mm256_set1_ps(-2.12194440e-4f)));
    y = _mm256_sub_ps(y, _mm256_mul_ps(half, z));
    x = _mm256_add_ps(x, y);
    x = _mm256_add_ps(x, _mm256_mul_ps(e, _mm256_set1_ps(0.693359375f)));
    return x;
}

/* AVX2 kernel: 8 pixels per iteration. Deinterleaving re/im across a
 * 256-bit register needs a lane-crossing permute (shuffle only works
 * within each 128-bit half).
 */
static void magnitude_log_avx2(const float *restrict in,
                               float *restrict out, size_t n)
{
    const __m256 eps = _mm256_set1_ps(1e-12f);
    /* permute pattern that fixes the lane order after the shuffles */
    const __m256i order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(&in[2*i    ]);  /* r0 i0 r1 i1 r2 i2 r3 i3 */
        __m256 b = _mm256_loadu_ps(&in[2*i + 8]);  /* r4 i4 r5 i5 r6 i6 r7 i7 */
        __m256 re = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(2,0,2,0));
        __m256 im = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3,1,3,1));
        re = _mm256_permutevar8x32_ps(re, order);  /* -> r0..r7 in order */
        im = _mm256_permutevar8x32_ps(im, order);  /* -> i0..i7 in order */

        __m256 mag2 = _mm256_add_ps(_mm256_mul_ps(re,re), _mm256_mul_ps(im,im));
        __m256 mag  = _mm256_sqrt_ps(mag2);
        __m256 r    = log256_ps(_mm256_add_ps(mag, eps));
        _mm256_storeu_ps(&out[i], r);
    }
    const float e = 1e-12f;
    for (; i < n; i++) {
        float rr = in[2*i], ii = in[2*i+1];
        out[i] = logf(sqrtf(rr*rr + ii*ii) + e);
    }
}
#endif /* __AVX2__ */

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec/1e9;
}

int main(int argc, char **argv)
{
    if (argc != 2) { fprintf(stderr, "usage: %s input.sarf\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    char magic[4]; uint32_t w, h;
    if (fread(magic,1,4,f)!=4 || memcmp(magic,"SARF",4)!=0 ||
        fread(&w,4,1,f)!=1 || fread(&h,4,1,f)!=1) {
        fprintf(stderr, "bad .sarf header\n"); return 1;
    }
    size_t n = (size_t)w*h;
    float *data = malloc(n*2*sizeof(float));
    if (fread(data, sizeof(float), n*2, f) != n*2) {
        fprintf(stderr, "truncated .sarf data\n"); return 1;
    }
    fclose(f);

    float *a = malloc(n*sizeof(float));
    float *b = malloc(n*sizeof(float));

    magnitude_log_scalar(data, a, n);
    magnitude_log_sse(data, b, n);

    /* self-check: largest disagreement between the two */
    float maxerr = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i]-b[i]);
        if (d > maxerr) maxerr = d;
    }

    const int REPS = 200;
    double t0 = now();
    for (int r=0;r<REPS;r++) magnitude_log_scalar(data, a, n);
    double ts = (now()-t0)/REPS;

    t0 = now();
    for (int r=0;r<REPS;r++) magnitude_log_sse(data, b, n);
    double tv = (now()-t0)/REPS;

    printf("pixels        : %zu (%ux%u)\n", n, w, h);
    printf("max |diff|    : %.3e   %s\n", maxerr,
           maxerr < 1e-3 ? "OK (matches scalar)" : "TOO LARGE - bug!");
    printf("scalar        : %.3f ms  (%.1f Mpix/s)   1.00x\n", ts*1e3, n/ts/1e6);
    printf("SSE  (4-wide) : %.3f ms  (%.1f Mpix/s)   %.2fx\n", tv*1e3, n/tv/1e6, ts/tv);

#ifdef __AVX2__
    float *c = malloc(n*sizeof(float));
    magnitude_log_avx2(data, c, n);
    float maxerr2 = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i]-c[i]);
        if (d > maxerr2) maxerr2 = d;
    }
    t0 = now();
    for (int r=0;r<REPS;r++) magnitude_log_avx2(data, c, n);
    double tw = (now()-t0)/REPS;
    printf("AVX2 (8-wide) : %.3f ms  (%.1f Mpix/s)   %.2fx   max |diff| %.2e %s\n",
           tw*1e3, n/tw/1e6, ts/tw, maxerr2,
           maxerr2 < 1e-3 ? "OK" : "FAIL");
    free(c);
#else
    printf("AVX2 (8-wide) : not built (compile with -mavx2 to include it)\n");
#endif

    free(data); free(a); free(b);
    return 0;
}
