/* q4k.c: see q4k.h */
#define _GNU_SOURCE
#include "q4k.h"
#include <arm_neon.h>
#include <malloc.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
/* ---- threads: they sleep between jobs, after a job each one looks for the next for about 50 us */
static int NT = 4; static pthread_t th[8]; static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER; static atomic_uint gen; static atomic_int next_, left; static void (*jf)(void *, int); static void * ja; static int jcnt, started;
static void work(void) { for (;;) { const int i = atomic_fetch_add(&next_, 1); if (i >= jcnt) break; jf(ja, i); atomic_fetch_sub(&left, 1); } }
static atomic_int busy;
static void * loop(void * x) { unsigned seen = 0; (void) x; for (;;) { for (int k = 0; k < 4000 && atomic_load(&gen) == seen; ++k) __asm__ volatile("isb"); if (atomic_load(&gen) == seen) { pthread_mutex_lock(&mx); while (atomic_load(&gen) == seen) pthread_cond_wait(&cv, &mx); pthread_mutex_unlock(&mx); } seen = atomic_load(&gen); work(); atomic_fetch_sub(&busy, 1); } return NULL; }
void q4k_threads(int n) { NT = n < 1 ? 1 : n > 8 ? 8 : n; }
void q4k_par(void (*fn)(void *, int), void * a, int n) { if (!started) { started = 1; for (int i = 1; i < NT; ++i) pthread_create(&th[i], NULL, loop, NULL); } if (NT == 1 || n == 1) { for (int i = 0; i < n; ++i) fn(a, i); return; }
    jf = fn; ja = a; jcnt = n; atomic_store(&left, n); atomic_store(&busy, NT - 1); atomic_store(&next_, 0); pthread_mutex_lock(&mx); atomic_fetch_add(&gen, 1); pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mx); work(); while (atomic_load(&left) > 0 || atomic_load(&busy) > 0) __asm__ volatile("isb"); }
/* ---- input as three digits, sorted so that one byte of codes meets its inputs: g groups per block of 16 g inputs */
typedef struct { const uint8_t * q; const uint16_t * s; const void * w; const float * x; float * y; int rows, cols, step; int8_t * d[3]; double u, sum; } job;
static void digits(job * j, int g) { const int n = j->cols; float m = 0; for (int i = 0; i < n; ++i) { const float a = fabsf(j->x[i]); if (a > m) m = a; } const float k = m > 0 ? 2050000.0f / m : 0; j->u = m > 0 ? (double) m / 2050000.0 : 0; int64_t t = 0; for (int i = 0; i < 3; ++i) j->d[i] = memalign(64, (size_t) (n + 63) & ~(size_t) 63);
    for (int i = 0; i < n; ++i) { int32_t v = (int32_t) lrintf(j->x[i] * k); t += v; const int at = i / (16 * g) * 16 * g + i % g * 16 + i % (16 * g) / g; const int32_t a = ((v + 64) & 127) - 64; v = (v - a) >> 7; const int32_t b = ((v + 64) & 127) - 64; v = (v - b) >> 7; j->d[0][at] = (int8_t) a; j->d[1][at] = (int8_t) b; j->d[2][at] = (int8_t) v; } j->sum = (double) t; }
static void freed(job * j) { for (int i = 0; i < 3; ++i) free(j->d[i]); }
static inline float half(uint16_t h) { return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0); }
static void part4(void * a, int p) { const job * j = a; const int e = (p + 1) * j->step < j->rows ? (p + 1) * j->step : j->rows, n = j->cols / 32; const uint8x16_t m = vdupq_n_u8(15);
    for (int r = p * j->step; r < e; ++r) { const uint8_t * q = j->q + (size_t) r * (size_t) (j->cols / 2); int32x4_t A = vdupq_n_s32(0), B = A, C = A; const int8_t * a0 = j->d[0], * b0 = j->d[1], * c0 = j->d[2];
        for (int i = 0; i < n; ++i, q += 16, a0 += 32, b0 += 32, c0 += 32) { const uint8x16_t v = vld1q_u8(q), l = vandq_u8(v, m), h = vshrq_n_u8(v, 4); A = vusdotq_s32(vusdotq_s32(A, l, vld1q_s8(a0)), h, vld1q_s8(a0 + 16)); B = vusdotq_s32(vusdotq_s32(B, l, vld1q_s8(b0)), h, vld1q_s8(b0 + 16)); C = vusdotq_s32(vusdotq_s32(C, l, vld1q_s8(c0)), h, vld1q_s8(c0 + 16)); }
        j->y[r] = (float) (((double) vaddvq_s32(A) + 128.0 * vaddvq_s32(B) + 16384.0 * vaddvq_s32(C) - 8.0 * j->sum) * j->u * half(j->s[r])); } }
static void part2(void * a, int p) { const job * j = a; const int e = (p + 1) * j->step < j->rows ? (p + 1) * j->step : j->rows, n = j->cols / 64; const uint8x16_t m = vdupq_n_u8(3);
    for (int r = p * j->step; r < e; ++r) { const uint8_t * q = j->q + (size_t) r * (size_t) (j->cols / 4); int32x4_t S[3] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int i = 0; i < n; ++i, q += 16) { const uint8x16_t v = vld1q_u8(q), c0 = vandq_u8(v, m), c1 = vandq_u8(vshrq_n_u8(v, 2), m), c2 = vandq_u8(vshrq_n_u8(v, 4), m), c3 = vshrq_n_u8(v, 6); for (int k = 0; k < 3; ++k) { const int8_t * d = j->d[k] + 64 * i; S[k] = vusdotq_s32(vusdotq_s32(vusdotq_s32(vusdotq_s32(S[k], c0, vld1q_s8(d)), c1, vld1q_s8(d + 16)), c2, vld1q_s8(d + 32)), c3, vld1q_s8(d + 48)); } }
        j->y[r] = (float) (((double) vaddvq_s32(S[0]) + 128.0 * vaddvq_s32(S[1]) + 16384.0 * vaddvq_s32(S[2]) - 2.0 * j->sum) * j->u * half(j->s[r])); } }
static void partb(void * a, int p) { const job * j = a; const int e = (p + 1) * j->step < j->rows ? (p + 1) * j->step : j->rows, n = j->cols;
    for (int r = p * j->step; r < e; ++r) { const uint16_t * w = (const uint16_t *) j->w + (size_t) r * (size_t) n; float32x4_t s[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) }; for (int i = 0; i < n; i += 16) { const uint16x8_t u = vld1q_u16(w + i), v = vld1q_u16(w + i + 8);
            s[0] = vfmaq_f32(s[0], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vld1q_f32(j->x + i)); s[1] = vfmaq_f32(s[1], vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)), vld1q_f32(j->x + i + 4)); s[2] = vfmaq_f32(s[2], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), vld1q_f32(j->x + i + 8)); s[3] = vfmaq_f32(s[3], vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)), vld1q_f32(j->x + i + 12)); }
        j->y[r] = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))); } }
static void partf(void * a, int p) { const job * j = a; const int e = (p + 1) * j->step < j->rows ? (p + 1) * j->step : j->rows; for (int r = p * j->step; r < e; ++r) j->y[r] = q4k_dot((const float *) j->w + (size_t) r * (size_t) j->cols, j->x, j->cols); }
static void run(void (*f)(void *, int), job * j, double cost) { /* pieces of about 200,000 weights */ int st = (int) (200000.0 * cost / j->cols) + 1; if (st > j->rows) st = j->rows; j->step = st; q4k_par(f, j, (j->rows + st - 1) / st); }
void q4k_u4(const void * q, const uint16_t * s, const float * x, float * y, int rows, int cols) { job j = { .q = q, .s = s, .x = x, .y = y, .rows = rows, .cols = cols }; digits(&j, 2); run(part4, &j, 1); freed(&j); }
void q4k_u2(const void * q, const uint16_t * s, const float * x, float * y, int rows, int cols) { job j = { .q = q, .s = s, .x = x, .y = y, .rows = rows, .cols = cols }; digits(&j, 4); run(part2, &j, 1); freed(&j); }
void q4k_bf(const void * w, const float * x, float * y, int rows, int cols) { job j = { .w = w, .x = x, .y = y, .rows = rows, .cols = cols }; run(partb, &j, .5); }
void q4k_f32(const void * w, const float * x, float * y, int rows, int cols) { job j = { .w = w, .x = x, .y = y, .rows = rows, .cols = cols }; run(partf, &j, .5); }
void q4k_had(float * x, int n, int b) { const float k = 1.0f / sqrtf((float) b); for (int o = 0; o < n; o += b) { float * a = x + o; for (int h = 1; h < b; h *= 2) for (int i = 0; i < b; i += 2 * h) for (int t = i; t < i + h; ++t) { const float u = a[t], v = a[t + h]; a[t] = u + v; a[t + h] = u - v; } for (int i = 0; i < b; ++i) a[i] *= k; } }
void q4k_silu(float * x, int n) { for (int i = 0; i < n; ++i) x[i] = x[i] / (1.0f + expf(-x[i])); }
void q4k_sig(float * x, int n) { for (int i = 0; i < n; ++i) x[i] = 1.0f / (1.0f + expf(-x[i])); }
float q4k_dot(const float * a, const float * b, int n) { float32x4_t s[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) }; int i = 0; for (; i + 16 <= n; i += 16) for (int k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(a + i + 4 * k), vld1q_f32(b + i + 4 * k)); float r = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))); for (; i < n; ++i) r += a[i] * b[i]; return r; }
double q4k_sum2(const float * a, int n) { double s = 0; for (int i = 0; i < n; ++i) s += (double) a[i] * a[i]; return s; }
