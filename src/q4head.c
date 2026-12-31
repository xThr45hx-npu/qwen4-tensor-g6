/* q4head.c: see q4head.h */
#include "q4head.h"
#include "q4be.h"
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
void q4h_open(q4head * h, const q4wf * f) { h->q = q4w_need(f, "output.q", "u4", (int64_t) VOC * D); h->s = q4w_need(f, "output.s", "f16", VOC); }
static int by_l(const void * a, const void * b) { const q4cand * x = a, * y = b; return x->l < y->l ? 1 : x->l > y->l ? -1 : x->id - y->id; }
void q4h_best(const q4head * h, const float * x, const uint16_t * y, q4cand c[Q4_CAND]) { int16_t v[Q4_CAND]; int n = 0, lo = 0; int16_t lim = INT16_MIN;
    for (int i = 0; i < VOC; i += 8) { const int16x8_t a = vreinterpretq_s16_u16(vld1q_u16(y + i)), k = veorq_s16(a, vreinterpretq_s16_u16(vshrq_n_u16(vreinterpretq_u16_s16(vshrq_n_s16(a, 15)), 1))); /* order of these numbers = order of the bf16 values */ if (n == Q4_CAND && vmaxvq_s16(k) <= lim) continue; int16_t t[8]; vst1q_s16(t, k);
        for (int j = 0; j < 8; ++j) { if (n < Q4_CAND) { v[n] = t[j]; c[n++].id = i + j; if (n < Q4_CAND) continue; } else if (t[j] > lim) { v[lo] = t[j]; c[lo].id = i + j; } else continue; lo = 0; for (int q = 1; q < Q4_CAND; ++q) if (v[q] < v[lo] || (v[q] == v[lo] && c[q].id > c[lo].id)) lo = q; lim = v[lo]; } }
    for (int k = 0; k < Q4_CAND; ++k) __builtin_prefetch(h->q + (size_t) c[k].id * 1024);
    for (int k = 0; k < Q4_CAND; ++k) { const uint8_t * q = h->q + (size_t) c[k].id * 1024; float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0; const uint8x16_t m = vdupq_n_u8(15); const int8x16_t e = vdupq_n_s8(8); for (int i = 0; i < 1024; i += 8) { const uint8x8_t b = vld1_u8(q + i); const uint8x8x2_t z = vzip_u8(vand_u8(b, vget_low_u8(m)), vshr_n_u8(b, 4)); const int8x16_t w = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(z.val[0], z.val[1])), e); const int16x8_t l = vmovl_s8(vget_low_s8(w)), g = vmovl_high_s8(w); const float * p = x + 2 * i;
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), vld1q_f32(p)); s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(l)), vld1q_f32(p + 4)); s2 = vfmaq_f32(s2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(g))), vld1q_f32(p + 8)); s3 = vfmaq_f32(s3, vcvtq_f32_s32(vmovl_high_s16(g)), vld1q_f32(p + 12)); }
        float16_t f; memcpy(&f, h->s + c[k].id, 2); c[k].l = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * (float) f; } qsort(c, Q4_CAND, sizeof *c, by_l); }
static uint64_t next(uint64_t * s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
void q4h_dist(const q4cand c[Q4_CAND], const q4samp * p, const int32_t * rec, int nr, const int32_t * ban, int nban, q4dist * d) { q4cand t[Q4_CAND]; int n = 0; for (int i = 0; i < Q4_CAND; ++i) { int no = 0; for (int k = 0; k < nban; ++k) no |= ban[k] == c[i].id; if (no) continue; t[n] = c[i]; if (p->rep != 1.0f && p->rep > 0) { const int a = nr > p->rep_n ? nr - p->rep_n : 0; for (int k = a; k < nr; ++k) if (rec[k] == t[n].id) { t[n].l = t[n].l > 0 ? t[n].l / p->rep : t[n].l * p->rep; break; } } ++n; }
    if (p->rep != 1.0f) qsort(t, (size_t) n, sizeof *t, by_l); d->roll = p->temp > 0 && n > 1; if (!d->roll) n = 1; if (p->top_k > 0 && n > p->top_k) n = p->top_k; double q[Q4_CAND], s = 0; for (int i = 0; i < n; ++i) s += q[i] = exp((double) t[i].l - t[0].l); if (p->top_p < 1.0f) { double a = 0; for (int i = 0; i < n; ++i) { a += q[i] / s; if (a >= p->top_p) { n = i + 1; break; } } } if (p->min_p > 0) { int k = 1; while (k < n && q[k] >= p->min_p) ++k; n = k; }
    s = 0; for (int i = 0; i < n; ++i) s += q[i] = d->roll ? exp(((double) t[i].l - t[0].l) / p->temp) : 1; d->n = n; for (int i = 0; i < n; ++i) { d->id[i] = t[i].id; d->l[i] = t[i].l; d->p[i] = q[i] / s; } }
void q4h_only(q4dist * d, int32_t id) { d->n = 1; d->roll = 0; d->id[0] = id; d->l[0] = 0; d->p[0] = 1; }
static double unit(q4samp * p) { return (double) (next(&p->seed) >> 11) * 0x1p-53; }
double q4h_unit(q4samp * p) { return unit(p); }
int32_t q4h_draw(const q4dist * d, q4samp * p) { if (!d->roll) return d->id[0]; double r = unit(p); for (int i = 0; i < d->n; ++i) if ((r -= d->p[i]) < 0) return d->id[i]; return d->id[d->n - 1]; }
static double chance(const q4dist * d, int32_t id) { for (int i = 0; i < d->n; ++i) if (d->id[i] == id) return d->p[i]; return 0; }
int32_t q4h_verify(const q4dist * m, const q4dist * g, int32_t guess, q4samp * p) { const double a = chance(m, guess), b = chance(g, guess); if (a >= b) return guess; if (a > 0 && unit(p) * b < a) return guess;
    double r[Q4_CAND], s = 0; for (int i = 0; i < m->n; ++i) { const double k = m->p[i] - chance(g, m->id[i]); s += r[i] = k > 0 ? k : 0; } if (s <= 0) return m->id[0]; double u = m->n > 1 ? unit(p) * s : 0; int l = 0; for (int i = 0; i < m->n; ++i) { if (r[i] <= 0) continue; l = i; if ((u -= r[i]) < 0) break; } return m->id[l]; }
int32_t q4h_pick(const q4cand c[Q4_CAND], q4samp * p, const int32_t * rec, int nr, const int32_t * ban, int nban) { q4dist d; q4h_dist(c, p, rec, nr, ban, nban, &d); return q4h_draw(&d, p); }
