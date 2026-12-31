/* q4ctx.c: see q4ctx.h. The rule: ../qwen4_ref/ref/q4ref.h at_step (checked against llama.cpp there) */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "q4ctx.h"
#include "group.h"
#include "at_chain_abi.h"
#include "q4npu_ops.h"
#ifdef Q4_HAS_NPOOL
#include "q4npool.h"
#endif
#include <arm_neon.h>
#include <malloc.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { ID = 128, IH = 4, SEGW = 1024, SEGP = SEGW / Q4C_POOL, NSEG = Q4C_MAX / SEGW, NP = Q4C_MAX / Q4C_POOL, MAXL = 12, MOST = 1024 /* words per choice */, HN = 1024 };
/* one piece of the store, every layer behind the other: codes [256][2048], scales [1024 words][k0 v0 k1 v1], index keys [128 pairs of pools][16][8 of the first | 8 of the second] + their scales, holes */
enum { L_CO = SEGP * Q4C_PB, L_SC = SEGW * 16, BIGL = L_CO + L_SC /* codes + scales of a layer */, O_KEY = 0, O_KS = O_KEY + SEGP * ID, O_HOLE = O_KS + SEGP * 4, SEGL = (BIGL + O_HOLE + SEGW + 4095) / 4096 * 4096 /* a layer of a piece in a file */, SMAL = SEGL - BIGL /* the small part: from the index keys on */ };
enum { MOSTB = Q4C_BEST }; int q4c_nbest = Q4C_BEST, q4c_old = 4 * Q4C_BEST + 3, q4c_small = 4 * Q4C_LIVE; static int LIM[2] = { Q4C_LIVE, Q4C_BIG };      /* places in use: all, except in tests */ void q4c_test(int best, int small, int places, int big) { q4c_nbest = best; q4c_old = 4 * best + 3; q4c_small = small; LIM[0] = places; LIM[1] = big; }      /* see q4ctx.h */
enum { NW64 = (NP + 63) / 64 + 1 }; /* Codes and scales exist ONCE. A piece lies either at home = in the copy of the cache that the NPU reads and writes (ac_kv, place i of every layer; at = whose), or in memory of its own. The pieces of the live text are always at home. A piece that only snapshots hold stays there until another text needs the place, and moves out only then. The small part (keys, holes) is ordinary memory */
typedef struct { int ref, i, layers; uint8_t * m, * own, * co[MAXL], * sc[MAXL]; struct q4ctx * at; } seg;
typedef struct { int pool, fill; /* what lies in the memory of the NPU */ int own; uint32_t age; /* plan: whose place it is, last used */ } place;
typedef struct { int32_t b[2][16][4]; float s[IH]; } query;             /* 2 pairs of heads, 16 steps of 8 values, two heads next to each other; scales */
typedef struct { float key[ID]; int8_t q[ID]; float s; } tkey;
struct q4ctx { q4c_opts o; float gk[MAXL][ID], gq[MAXL][ID], * ks[2][MAXL], * vs[2][MAXL]; int ln[2], rs /* live block that blocks of words are read with */; seg * s[NSEG], * hs[NSEG] /* the piece that is at home at place i (no reference of its own) */; int words[MAXL], holes[MAXL]; float (*raw)[4][ID]; int16_t (*of[2])[NP]; place * pl[2][MAXL]; uint32_t stamp; double inv[32];
    int cl, cf, cn; int temp; tkey tk; query * qy; uint16_t (*ids)[MOSTB]; int * nid; uint16_t (*prev)[MOSTB]; int * nprev; uint32_t * need; uint32_t nstamp; int * todo; q4c_stat st[MAXL];
    /* workers */ int nt, stop, next, busy, jobs, step; void (*fn)(q4ctx *, int, void *); void * arg; long gen; pthread_t th[8]; pthread_mutex_t m; pthread_cond_t go, end;
    /* groups */ uint64_t (*bits)[NW64]; int * left; int nleft;
    /* optional NPU pool selector */ void * npool; int npool_mode; int np_valid[MAXL];
    /* optional single-submit K_ATCHAIN state */
    int ac_on, ac_maxp;
    void (*ac_fresh)(void * be, const void * p, size_t n);
    uint8_t * ac_wk[MAXL];
    at_chain_ctrl * ac_ctrl[MAXL];
    uint8_t * ac_kv[MAXL];
    int ac_valid[MAXL], ac_dirty[MAXL], ac_ran[MAXL]; int bare, ep[MAXL]; uint16_t * em; int emn; };
struct q4csnap { int layers, ns; int words[MAXL], holes[MAXL]; seg * s[NSEG]; float raw[MAXL][4][ID]; struct plan { uint32_t stamp, age[MAXL][Q4C_LIVE + Q4C_BIG]; int16_t own[MAXL][Q4C_LIVE + Q4C_BIG]; } p; };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static uint8_t * small(const seg * s, int l) { return s->m + (size_t) l * SMAL; }
static void * mem(size_t n) { void * p = memalign(4096, n); if (!p) { fprintf(stderr, "q4ctx: no memory\n"); abort(); } return p; }
static int homes(const q4ctx * c, int i) { return c->ac_on && (i + 1) * SEGP <= c->ac_maxp; }
static void outside(seg * s) { for (int l = 0; l < s->layers; ++l) { s->co[l] = s->own + (size_t) l * BIGL; s->sc[l] = s->co[l] + L_CO; } s->at = NULL; }
static void inside(q4ctx * c, seg * s, int i) { for (int l = 0; l < s->layers; ++l) { s->co[l] = c->ac_kv[l] + atc_kv_codes_off(c->ac_maxp) + (size_t) i * L_CO; s->sc[l] = c->ac_kv[l] + atc_kv_scales_off(c->ac_maxp) + (size_t) i * L_SC; } s->at = c; s->i = i; c->hs[i] = s; }
static void unref(seg * s) { if (s && !--s->ref) { if (s->at) s->at->hs[s->i] = NULL; free(s->own); free(s->m); free(s); } }
/* the piece at home at place i moves into memory of its own; the place keeps the bytes */
static void leave(q4ctx * c, int i) { seg * s = c->hs[i]; if (!s) return; uint8_t * o = mem((size_t) s->layers * BIGL); for (int l = 0; l < s->layers; ++l) { if (c->ac_fresh) { c->ac_fresh(c->o.be, s->co[l], L_CO); c->ac_fresh(c->o.be, s->sc[l], L_SC); } memcpy(o + (size_t) l * BIGL, s->co[l], L_CO); memcpy(o + (size_t) l * BIGL + L_CO, s->sc[l], L_SC); } s->own = o; outside(s); c->hs[i] = NULL; }
/* and the other way round: whoever is there moves out first. No call of the NPU may be running */
static void enter(q4ctx * c, int i, seg * s) { if (s->at || !homes(c, i)) return; leave(c, i); uint8_t * o = s->own; s->own = NULL; inside(c, s, i); for (int l = 0; l < s->layers; ++l) { memcpy(s->co[l], o + (size_t) l * BIGL, L_CO); memcpy(s->sc[l], o + (size_t) l * BIGL + L_CO, L_SC); c->o.clean(c->o.be, s->co[l], L_CO); c->o.clean(c->o.be, s->sc[l], L_SC); } free(o); }
static seg * blank(int layers) { seg * s = calloc(1, sizeof *s); if (!s) return NULL; s->ref = 1; s->layers = layers; s->m = mem((size_t) layers * SMAL); return s; }
static size_t segbytes(const seg * s) { return (size_t) s->layers * (SMAL + (s->own ? BIGL : 0)); }
/* a piece of the live text that will be written: made if it is not there; if a snapshot holds it too, that one moves out and the live text gets a new piece with the same bytes */
static seg * mine(q4ctx * c, int i) { seg * s = c->s[i]; if (s && s->ref == 1) return s; seg * n = blank(c->o.layers); if (!n) { fprintf(stderr, "q4ctx: no memory\n"); abort(); } if (s) memcpy(n->m, s->m, (size_t) c->o.layers * SMAL); else memset(n->m, 0, (size_t) c->o.layers * SMAL);
    if (homes(c, i)) { if (s && !s->at) enter(c, i, s); leave(c, i); inside(c, n, i); } else { n->own = mem((size_t) c->o.layers * BIGL); outside(n); if (s) memcpy(n->own, s->own, (size_t) c->o.layers * BIGL); } unref(s); return c->s[i] = n; }
void q4c_room(q4ctx * c, int from, int to) { for (int i = from / SEGW; i * SEGW < to; ++i) mine(c, i); }
/* ---- index keys and queries ---- */
static void turn(const q4ctx * c, float * x, int pos) { for (int i = 0; i < 32; ++i) { double s, k; sincos(pos * c->inv[i], &s, &k); const float a = x[i], b = x[i + 32], co = (float) k, si = (float) s; x[i] = a * co - b * si; x[i + 32] = a * si + b * co; } }
static void norm(float * x, const float * g) { double e = 0; for (int i = 0; i < ID; ++i) e += (double) x[i] * x[i]; const float k = 1.0f / sqrtf((float) (e / ID) + 1e-6f); for (int i = 0; i < ID; ++i) x[i] *= k * g[i]; }
static float eight(const float * x, int8_t * q) { float m = 1e-12f; for (int i = 0; i < ID; ++i) { const float a = fabsf(x[i]); if (a > m) m = a; } const float k = 127 / m; for (int i = 0; i < ID; ++i) q[i] = (int8_t) lrintf(x[i] * k); return m / 127; }
static void pooled(const q4ctx * c, int l, float raw[4][ID], int pool, int8_t * q, float * s) { float x[ID]; for (int i = 0; i < ID; ++i) x[i] = (raw[0][i] + raw[1][i] + raw[2][i] + raw[3][i]) * .25f; norm(x, c->gk[l]); turn(c, x, pool * 4); *s = eight(x, q); }
static void query_of(const q4ctx * c, int l, const float * iq, int pos, query * y) { for (int h = 0; h < IH; ++h) { float x[ID]; int8_t q[ID]; memcpy(x, iq + h * ID, sizeof x); norm(x, c->gq[l]); turn(c, x, pos); y->s[h] = eight(x, q); for (int i = 0; i < 16; ++i) memcpy((char *) y->b[h >> 1][i] + 8 * (h & 1), q + 8 * i, 8); } }
/* scores of pools 0 .. n - 1 (without the constant 1 / sqrt(128)): sum over the heads of max(0, query . key); r has room for n + 8 */
static void scores(const q4ctx * c, int l, const query * y, int j, int e, float * r) { const float32x4_t s0 = { y->s[0], y->s[1], y->s[0], y->s[1] }, s1 = { y->s[2], y->s[3], y->s[2], y->s[3] }; const int32x4_t z = vdupq_n_s32(0); const uint8_t * m = small(c->s[j / SEGP], l); const int8_t * k = (const int8_t *) m + O_KEY; const float * ks = (const float *) (m + O_KS);
    for (int i = 0; i < e; i += 8, k += 8 * ID) { int32x4_t a[8]; for (int q = 0; q < 8; ++q) a[q] = z; for (int v = 0; v < 16; ++v) { const int8x16_t b0 = vld1q_s8((const int8_t *) y->b[0][v]), b1 = vld1q_s8((const int8_t *) y->b[1][v]); for (int q = 0; q < 4; ++q) { const int8x16_t x = vld1q_s8(k + (size_t) q * 256 + (size_t) v * 16); a[q] = vmmlaq_s32(a[q], x, b0); a[q + 4] = vmmlaq_s32(a[q + 4], x, b1); } }
        float32x4_t o[4]; for (int q = 0; q < 4; ++q) { const float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmaxq_s32(a[q], z)), s0), t = vmulq_f32(vcvtq_f32_s32(vmaxq_s32(a[q + 4], z)), s1); o[q] = vaddq_f32(p, t); } vst1q_f32(r + i, vmulq_f32(vpaddq_f32(o[0], o[1]), vld1q_f32(ks + i))); vst1q_f32(r + i + 4, vmulq_f32(vpaddq_f32(o[2], o[3]), vld1q_f32(ks + i + 4))); } }
void q4c_par(q4ctx * c, int n, int step, void (*fn)(q4ctx *, int, void *), void * arg);
typedef struct { float s; int i; } cand; static int bycand(const void * a, const void * b) { const cand * x = a, * y = b; return x->s > y->s ? -1 : x->s < y->s ? 1 : x->i - y->i; }
/* the best 512 of n > 512 scores (all >= 0), rising numbers; equal scores: the smaller number */
static void best_of(const float * s, int n, uint16_t * ids) { static _Thread_local uint16_t bk[NP + 16]; static _Thread_local uint16_t h[2][HN]; static _Thread_local cand cd[NP]; float32x4_t m = vdupq_n_f32(0); int i = 0; for (; i + 4 <= n; i += 4) m = vmaxq_f32(m, vld1q_f32(s + i)); float mx = vmaxvq_f32(m); for (; i < n; ++i) if (s[i] > mx) mx = s[i]; const float k = mx > 0 ? (HN - 1) / mx : 0;
    for (i = 0; i < n; i += 8) { const uint32x4_t a = vcvtq_u32_f32(vmulq_n_f32(vld1q_f32(s + i), k)), b = vcvtq_u32_f32(vmulq_n_f32(vld1q_f32(s + i + 4), k)); vst1q_u16(bk + i, vcombine_u16(vqmovn_u32(a), vqmovn_u32(b))); } memset(h, 0, sizeof h); for (i = 0; i + 2 <= n; i += 2) { ++h[0][bk[i]]; ++h[1][bk[i + 1]]; } if (i < n) ++h[0][bk[i]];
    int up = 0, b = HN - 1; for (; b > 0; --b) { const int v = h[0][b] + h[1][b]; if (up + v >= q4c_nbest) break; up += v; } int nc = 0, out = 0; const uint16x8_t t = vdupq_n_u16((uint16_t) b); uint16_t all[8]; for (i = n; i < (n + 7) / 8 * 8; ++i) bk[i] = 0;
    /* border: of the candidates in the last group only the best stay */ if (b == 0 || h[0][b] + h[1][b] > q4c_nbest - up) { for (i = 0; i < n; ++i) if (bk[i] == b) { cd[nc].s = s[i]; cd[nc++].i = i; } qsort(cd, (size_t) nc, sizeof *cd, bycand); for (int q = q4c_nbest - up; q < nc; ++q) bk[cd[q].i] = 0xFFFF; }
    for (i = 0; i < n; i += 8) { const uint16x8_t v = vld1q_u16(bk + i), y = vandq_u16(vcgeq_u16(v, t), vcltq_u16(v, vdupq_n_u16(0xFFFF))); if (!vmaxvq_u16(y)) continue; vst1q_u16(all, y); for (int q = 0; q < 8; ++q) if (all[q] && i + q < n && out < q4c_nbest) ids[out++] = (uint16_t) (i + q); } }
/* many pools: every 16th score tells about where the border is, then only the scores above it (about 700) are looked at */
static void best(const float * s, int n, uint16_t * ids) { static _Thread_local float v[NP + 16]; static _Thread_local uint16_t at[NP + 16]; if (n < 2048 || n < 4 * q4c_nbest) { best_of(s, n, ids); return; } uint16_t h[256] = { 0 }; float mx = 0; int k = 0; for (int i = 0; i < n; i += 16) if (s[i] > mx) mx = s[i]; const float q = mx > 0 ? 255 / mx : 0; for (int i = 0; i < n; i += 16, ++k) ++h[(int) (s[i] * q)]; int want = (q4c_nbest + 96) * k / n * 5 / 4 + 6;
    for (;; want *= 2) { int b = 255, up = 0; for (; b > 0; --b) { up += h[b]; if (up >= want) break; } if (b == 0) { best_of(s, n, ids); return; } const float cut = (float) b / q; const float32x4_t c = vdupq_n_f32(cut); int m = 0; for (int i = 0; i < n; i += 8) { const uint32x4_t x = vcgeq_f32(vld1q_f32(s + i), c), y = vcgeq_f32(vld1q_f32(s + i + 4), c); uint64_t z = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcombine_u16(vmovn_u32(x), vmovn_u32(y)))), 0); while (z) { const int r_ = __builtin_ctzll(z) / 8, j = i + r_; z &= ~(0xFFull << (8 * r_)); if (j < n) { v[m] = s[j]; at[m++] = (uint16_t) j; } } }
        if (m == q4c_nbest) { memcpy(ids, at, (size_t) q4c_nbest * 2); return; } if (m > q4c_nbest) { best_of(v, m, ids); for (int i = 0; i < q4c_nbest; ++i) ids[i] = at[ids[i]]; return; } } }
static void one(q4ctx * c, int t) { const int l = c->cl, p = c->cf + t, np = (p + 1) / 4; static float r[NP + 16]; if (np <= q4c_nbest) { for (int i = 0; i < np; ++i) c->ids[t][i] = (uint16_t) i; c->nid[t] = np; return; }
    const int in = c->temp >= 0 && np > c->temp ? c->temp : np; for (int j = 0; j < in; j += SEGP) scores(c, l, &c->qy[t], j, in - j < SEGP ? in - j : SEGP, r + j); if (in < np) { float s = 0; for (int h = 0; h < IH; ++h) { int32_t d = 0; const int8_t * b = (const int8_t *) c->qy[t].b[h >> 1]; for (int i = 0; i < ID; ++i) d += b[(i >> 3) * 16 + 8 * (h & 1) + (i & 7)] * c->tk.q[i]; if (d > 0) s += (float) d * c->qy[t].s[h]; } r[in] = s * c->tk.s; } best(r, np, c->ids[t]); c->nid[t] = q4c_nbest; }
static void run(q4ctx * c, int n) { const int st = c->step; for (;;) { const int i = __atomic_fetch_add(&c->next, st, __ATOMIC_RELAXED); if (i >= n) return; for (int k = i; k < i + st && k < n; ++k) c->fn(c, k, c->arg); } }
static void * worker(void * a) { q4ctx * c = a; long g = 0; pthread_mutex_lock(&c->m); for (;;) { while (!c->stop && (c->gen == g || !c->jobs)) { g = c->gen; pthread_cond_wait(&c->go, &c->m); } if (c->stop) break; g = c->gen; ++c->busy; const int n = c->jobs; pthread_mutex_unlock(&c->m); run(c, n); pthread_mutex_lock(&c->m); if (!--c->busy) pthread_cond_signal(&c->end); } pthread_mutex_unlock(&c->m); return NULL; }
/* fn(c, 0 .. n - 1, arg) spread over the threads; the caller works too and only waits for those who have come */
void q4c_par(q4ctx * c, int n, int step, void (*fn)(q4ctx *, int, void *), void * arg) { if (!c->nt || n <= step) { for (int i = 0; i < n; ++i) fn(c, i, arg); return; } pthread_mutex_lock(&c->m); c->next = 0; c->jobs = n; c->step = step; c->fn = fn; c->arg = arg; ++c->gen; pthread_cond_broadcast(&c->go); pthread_mutex_unlock(&c->m); run(c, n); pthread_mutex_lock(&c->m); c->jobs = 0; while (c->busy) pthread_cond_wait(&c->end, &c->m); pthread_mutex_unlock(&c->m); }
/* blocks: 8 words at once over one piece of the store after the other, so the keys stay in the first cache */
static void eight_words(q4ctx * c, int g, void * a) { (void) a; const int l = c->cl, t0 = g * 8, t1 = t0 + 8 < c->cn ? t0 + 8 : c->cn; static _Thread_local float r[8][NP + 16]; const int most = (c->cf + t1) / 4; for (int i = 0; i < most; i += SEGP) for (int t = t0; t < t1; ++t) { const int np = (c->cf + t + 1) / 4; if (np > q4c_nbest && i < np) scores(c, l, &c->qy[t], i, np - i < SEGP ? np - i : SEGP, r[t - t0] + i); } for (int t = t0; t < t1; ++t) { const int np = (c->cf + t + 1) / 4; if (np > q4c_nbest) { best(r[t - t0], np, c->ids[t]); c->nid[t] = q4c_nbest; } else { for (int i = 0; i < np; ++i) c->ids[t][i] = (uint16_t) i; c->nid[t] = np; } } }
static void some_queries(q4ctx * c, int t, void * iq) { query_of(c, c->cl, (const float *) iq + (size_t) t * IH * ID, c->cf + t, &c->qy[t]); }
static void seated(q4ctx * c, int l, int writing) { q4c_stat * st = &c->st[l]; const int n = c->cn;
    /* counter: pools that the word before did not have. The guess of a drafter (t = 1 while writing) does not count */
    for (int t = 0; t < n; ++t) { if (writing && t) break; if (c->nid[t] == q4c_nbest && c->nprev[l]) { const uint16_t * a = c->ids[t], * b = c->prev[l]; int i = 0, j = 0, same = 0; while (i < c->nid[t] && j < c->nprev[l]) { if (a[i] == b[j]) { ++same; ++i; ++j; } else if (a[i] < b[j]) ++i; else ++j; } st->changed += q4c_nbest - same; ++st->words; } if (c->nid[t] == q4c_nbest) { memcpy(c->prev[l], c->ids[t], sizeof c->ids[t]); c->nprev[l] = q4c_nbest; } } }
void q4c_choose(q4ctx * c, int l, int first, int n, const float * iq, const float * ikr) { const double t0 = now(); q4c_stat * st = &c->st[l]; c->cl = l; c->cf = first; c->cn = n; c->temp = -1;
    if (ikr) { const int at = first % 4; if (at + n >= 4) { float x[4][ID]; for (int i = 0; i < 4; ++i) memcpy(x[i], i < at ? c->raw[l][i] : ikr + (size_t) (i - at) * ID, sizeof x[i]); c->temp = first / 4; pooled(c, l, x, c->temp, c->tk.q, &c->tk.s); } }
#ifdef Q4_HAS_NPOOL
    if (c->npool && c->npool_mode > 0 && n <= 2 && (first + n) / 4 > q4c_nbest) {
        if (c->temp >= 0) q4npool_put_key((q4npool *) c->npool, l, c->temp, c->tk.q, c->tk.s);
        int nps[2]; for (int t = 0; t < n; ++t) nps[t] = (first + t + 1) / 4;
        double tm[4] = { 0 };
        const int rc = q4npool_choose((q4npool *) c->npool, l, first, n, iq, nps, q4c_nbest, c->npool_mode, &c->ids[0][0], c->nid, tm);
        if (rc) { fprintf(stderr, "q4ctx: q4npool_choose failed rc=%d l=%d first=%d n=%d\n", rc, l, first, n); abort(); }
        st->npu_score_fw_ms += tm[1]; st->npu_score_tpu_ms += tm[2]; st->npu_prep_ms += tm[3];
    } else
#endif
    if (n > 2) { if ((first + n) / 4 > q4c_nbest) q4c_par(c, n, 16, some_queries, (void *) (uintptr_t) iq); q4c_par(c, (n + 7) / 8, 1, eight_words, NULL); } else { if ((first + n) / 4 > q4c_nbest) for (int t = 0; t < n; ++t) query_of(c, l, iq + (size_t) t * IH * ID, first + t, &c->qy[t]); for (int t = 0; t < n; ++t) one(c, t); }
    seated(c, l, ikr != NULL); st->score_ms += now() - t0; }
const uint16_t * q4c_chosen(const q4ctx * c, int t, int * n) { *n = c->nid[t]; return c->ids[t]; }
/* ---- store ---- */
static void code4(const float * x, int8_t * q, float * s) { static const float R[6] = { 1.0f, .92f, .84f, .76f, .68f, .6f }; float32x4_t mv_ = vdupq_n_f32(0); for (int i = 0; i < 256; i += 4) mv_ = vmaxq_f32(mv_, vabsq_f32(vld1q_f32(x + i))); const float m = vmaxvq_f32(mv_) + 1e-12f; float bst = INFINITY; int8_t t[256];      /* the codes and scale of q4_quant_cell (dn/lay.py quant_cell) */
    for (int r = 0; r < 6; ++r) { const float c = m * R[r] / 7; const float32x4_t vc = vdupq_n_f32(c); float32x4_t e = vdupq_n_f32(0); for (int i = 0; i < 256; i += 8) { const float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4); const int32x4_t lo = vdupq_n_s32(-8), hi = vdupq_n_s32(7), p = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vdivq_f32(a, vc)), lo), hi), q_ = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vdivq_f32(b, vc)), lo), hi); const float32x4_t d = vfmsq_f32(a, vcvtq_f32_s32(p), vc), g = vfmsq_f32(b, vcvtq_f32_s32(q_), vc); e = vfmaq_f32(vfmaq_f32(e, d, d), g, g); vst1_s8(t + i, vmovn_s16(vcombine_s16(vmovn_s32(p), vmovn_s32(q_)))); } const float er = vaddvq_f32(e); if (er < bst) { bst = er; *s = c; memcpy(q, t, 256); } } }
static void key_in(uint8_t * m, int j, const int8_t * q, float s) { int8_t * k = (int8_t *) m + O_KEY + (size_t) (j & ~1) * ID; for (int i = 0; i < 16; ++i) memcpy(k + 16 * i + 8 * (j & 1), q + 8 * i, 8); ((float *) (m + O_KS))[j] = s; }
static void ac_pack_wk(q4ctx * c, int l, int pool_id, const int8_t q[ID], float scale, int do_flush) {
    uint8_t * wk_base = c->ac_wk[l];
    if (!wk_base || pool_id < 0 || pool_id >= ATC_MAX_POOLS) return;
    const int ch = pool_id / 16384, n = pool_id % 16384;
    const float sc = scale * (1.0f / 127.0f);
    const size_t unit_b = 2 * 512 * 68, chunk_b = 512 * 68;
    const int b = n / 32, u = b % 32, row = (b / 32) * 32 + (n % 32);
    uint8_t * base = wk_base + (size_t) ch * 2228224 + (size_t) u * unit_b;
    for (int cc = 0; cc < 2; ++cc) {
        uint8_t * cb = base + (size_t) cc * chunk_b;
        memcpy(cb + (size_t) row * 4, &sc, 4);
        if (do_flush) c->o.clean(c->o.be, cb + (size_t) row * 4, 4);
        uint8_t * w = cb + 512 * 4;
        const int8_t * qc = q + cc * 64;
        for (int g = 0; g < 16; ++g) {
            uint8_t * d = w + ((size_t) g * 512 + row) * 4;
            d[0] = (uint8_t) (qc[4 * g + 0] + 128); d[1] = (uint8_t) (qc[4 * g + 1] + 128);
            d[2] = (uint8_t) (qc[4 * g + 2] + 128); d[3] = (uint8_t) (qc[4 * g + 3] + 128);
            if (do_flush) c->o.clean(c->o.be, d, 4);
        }
    }
}
static void ac_sync_to_ctrl(q4ctx * c, int l) {
    at_chain_ctrl * ct = c->ac_ctrl[l];
    if (!ct) return;
    ct->stamp = c->stamp;
    ct->nstamp = 0;
    ct->nbest = q4c_nbest;
    ct->nplaces = LIM[0];
    ct->max_pools = c->ac_maxp;
    memcpy(ct->gk, c->gk[l], sizeof ct->gk);
    memcpy(ct->raw_ik, c->raw[l], sizeof ct->raw_ik);
    for (int s = 0; s < ATC_LIVE_POOLS; ++s) {
        ct->pl_pool[s] = c->pl[0][l][s].pool;
        ct->pl_fill[s] = c->pl[0][l][s].fill;
        ct->pl_own[s]  = c->pl[0][l][s].own;
        ct->pl_age[s]  = c->pl[0][l][s].age;
    }
    memcpy(ct->of, c->of[0][l], sizeof ct->of);
    memset(ct->need, 0, sizeof ct->need);
    memset(ct->want, 0, sizeof ct->want);
    memcpy(ct->ks_cur, c->ks[0][l], sizeof ct->ks_cur);
    memcpy(ct->vs_cur, c->vs[0][l], sizeof ct->vs_cur);
    c->o.clean(c->o.be, ct, ATC_EX_CTRL_OFF);
    c->ac_dirty[l] = 0;
    c->ac_ran[l] = 0;
}
static void ac_sync_from_ctrl(q4ctx * c, int l) {
    at_chain_ctrl * ct = c->ac_ctrl[l];
    if (!ct || !c->ac_ran[l]) return;
    if (c->ac_fresh) c->ac_fresh(c->o.be, ct, ATC_EX_CTRL_OFF);
    for (int s = 0; s < ATC_LIVE_POOLS; ++s) {
        c->pl[0][l][s].pool = ct->pl_pool[s];
        c->pl[0][l][s].fill = ct->pl_fill[s];
        c->pl[0][l][s].own  = ct->pl_own[s];
        c->pl[0][l][s].age  = ct->pl_age[s];
    }
    memcpy(c->of[0][l], ct->of, sizeof ct->of);
    memcpy(c->ks[0][l], ct->ks_cur, sizeof ct->ks_cur);
    memcpy(c->vs[0][l], ct->vs_cur, sizeof ct->vs_cur);
    c->o.clean(c->o.be, c->ks[0][l], sizeof ct->ks_cur);
    c->o.clean(c->o.be, c->vs[0][l], sizeof ct->vs_cur);
    if (ct->stamp > c->stamp) c->stamp = ct->stamp;
    c->ac_ran[l] = 0;
}
void q4c_add(q4ctx * c, int l, int first, int n, const float * kn, const float * vn, const float * ikr) { const double t0 = now(); if (first != c->words[l] || first + n > Q4C_MAX) { fprintf(stderr, "q4ctx: layer %d has %d words, %d more come from %d on\n", l, c->words[l], n, first); abort(); }
    for (int t = 0; t < n; ++t) { const int p = first + t, w = p % SEGW, r = p % 4; seg * sg = mine(c, p / SEGW); uint8_t * m = small(sg, l), * o = sg->co[l] + (size_t) (w / 4) * Q4C_PB; float * sc = (float *) sg->sc[l] + 4 * w; if (!r) { memset(o, 0x88, Q4C_PB); for (int i = 0; i < 16; ++i) sc[i] = i & 1 ? 0 : 1; }
        if (!kn) { m[O_HOLE + w] = 1; ++c->holes[l]; memset(c->raw[l][r], 0, ID * 4); } else { m[O_HOLE + w] = 0; for (int h = 0; h < 2; ++h) { int8_t q[256]; code4(kn + (size_t) (2 * t + h) * 256, q, sc + 2 * h); uint8_t * k = o + 512 * h + r; for (int j = 0; j < 128; ++j) k[4 * j] = (uint8_t) ((q[2 * j] + 8) | (q[2 * j + 1] + 8) << 4); code4(vn + (size_t) (2 * t + h) * 256, q, sc + 2 * h + 1); uint8_t * v = o + 1024 + 512 * h + 16 * (r >> 1); for (int j = 0; j < 256; j += 16) { const uint8x16_t x = vaddq_u8(vreinterpretq_u8_s8(vld1q_s8(q + j)), vdupq_n_u8(8)); uint8_t * d = v + 2 * j; const uint8x16_t y = vld1q_u8(d); vst1q_u8(d, r & 1 ? vorrq_u8(vandq_u8(y, vdupq_n_u8(15)), vshlq_n_u8(x, 4)) : vorrq_u8(vandq_u8(y, vdupq_n_u8(0xF0)), x)); } } memcpy(c->raw[l][r], ikr + (size_t) t * ID, ID * 4); }
        if (c->ac_on && c->ac_kv[l] && p / 4 < c->ac_maxp) {
            uint8_t * kh = c->ac_kv[l] + atc_kv_holes_off(c->ac_maxp) + p;
            if (r == 3 || t == n - 1) c->o.clean(c->o.be, o, ATC_PB);
            c->o.clean(c->o.be, sc - 4 * r, 64);
            *kh = m[O_HOLE + w]; c->o.clean(c->o.be, kh, 1);
            if (c->ac_ctrl[l]) { memcpy(c->ac_ctrl[l]->raw_ik[r], c->raw[l][r], ID * 4); c->o.clean(c->o.be, c->ac_ctrl[l]->raw_ik[r], ID * 4); }
        }
        if (r == 3 && !c->bare) { int8_t q[ID]; float s; pooled(c, l, c->raw[l], p / 4, q, &s); key_in(m, w / 4, q, s);
            if (c->ac_on && c->ac_wk[l] && p / 4 < c->ac_maxp) { ac_pack_wk(c, l, p / 4, q, s, 1); if (p / 4 + 1 > c->ac_valid[l]) c->ac_valid[l] = p / 4 + 1; }
#ifdef Q4_HAS_NPOOL
            if (c->npool) { q4npool_put_key((q4npool *) c->npool, l, p / 4, q, s); if (p / 4 + 1 > c->np_valid[l]) c->np_valid[l] = p / 4 + 1; }
#endif
        } } c->words[l] = first + n; c->st[l].add_ms += now() - t0; }
int q4c_words(const q4ctx * c, int l) { return c->words[l]; }
/* ---- live block ---- */
typedef struct { int l, u, n; const int * pl; const uint8_t ** src; } barg; static void some_pools(q4ctx * c, int i, void * a) { const barg * b = a; const int at = i * 32; c->o.put(c->o.be, b->l, b->u, b->pl + at, b->src + at, b->n - at < 32 ? b->n - at : 32); }
static void bring(q4ctx * c, int l, int u, const int * pl, const int * pool, int n) { if (!n) return; if (c->em) { for (int i = 0; i < n; ++i) { place * q = &c->pl[u][l][pl[i]]; const int f = c->words[l] - 4 * pool[i]; q->pool = pool[i]; q->fill = f < 4 ? f : 4; c->em[2 * c->emn] = (uint16_t) pl[i]; c->em[2 * c->emn++ + 1] = (uint16_t) pool[i]; } c->st[l].copied += n; return; } const double t0 = now(); static const uint8_t * src[Q4C_BIG]; const int cells = 4 * c->ln[u]; float * ks = c->ks[u][l], * vs = c->vs[u][l]; if (c->ac_fresh) { c->ac_fresh(c->o.be, ks, (size_t) cells * 8); c->ac_fresh(c->o.be, vs, (size_t) cells * 8); }
    for (int i = 0; i < n; ++i) { const int s = pl[i], j = pool[i]; place * q = &c->pl[u][l][s]; const seg * sg = c->s[j / SEGP]; src[i] = sg->co[l] + (size_t) (j % SEGP) * Q4C_PB; const int f = c->words[l] - 4 * j; q->pool = j; q->fill = f < 4 ? f : 4; const float32x4x4_t x = vld4q_f32((const float *) sg->sc[l] + 16 * (j % SEGP)); vst1q_f32(ks + 4 * s, x.val[0]); vst1q_f32(vs + 4 * s, x.val[1]); vst1q_f32(ks + cells + 4 * s, x.val[2]); vst1q_f32(vs + cells + 4 * s, x.val[3]); }
    if (n < c->ln[u] / 4) for (int i = 0; i < n; ++i) { const int s = 4 * pl[i]; if (i && s / 16 == pl[i - 1] / 4) continue; c->o.clean(c->o.be, ks + s, 16); c->o.clean(c->o.be, vs + s, 16); c->o.clean(c->o.be, ks + cells + s, 16); c->o.clean(c->o.be, vs + cells + s, 16); } else { c->o.clean(c->o.be, ks, (size_t) cells * 8); c->o.clean(c->o.be, vs, (size_t) cells * 8); }
    barg ba = { l, u, n, pl, src }; q4c_par(c, (n + 31) / 32, 1, some_pools, &ba); c->st[l].copied += n; c->st[l].copy_ms += now() - t0; }
void q4c_plain(q4ctx * c, int l) { if (c->ac_on && c->ac_ran[l]) ac_sync_from_ctrl(c, l); const int w = c->words[l], np = (w + 3) / 4; int n = 0; static int pl[Q4C_LIVE], po[Q4C_LIVE]; int16_t * of = c->of[0][l]; for (int j = 0; j < np && j < Q4C_LIVE; ++j) { const int f = w - 4 * j < 4 ? w - 4 * j : 4; place * P = c->pl[0][l], * q = &P[j]; if (q->own != j) { if (q->own >= 0) of[q->own] = -1; if (of[j] >= 0) P[of[j]].own = -1; q->own = j; of[j] = (int16_t) j; q->age = 0; } if (q->pool == j && q->fill >= f) continue; pl[n] = j; po[n++] = j; } bring(c, l, 0, pl, po, n); if (c->ac_on) c->ac_dirty[l] = 1; }
/* WHERE a pool lies must not depend on what was read before this text: the NPU adds up in 16 bit in the order of the cells, so another order gives other last digits, and the same text would go on differently every time (test/order.c). So the plan (who owns which place, when it was used last) belongs to the text: empty at its start, kept in snapshots, and only the pools of the calls change it: one that has a place keeps it, a new one gets the place that was not used for the longest time. What really lies in the memory is a separate question: it is copied if it is not there (after a change of the text).
 * todo[0 .. n): pools of this call; so many words of a pool have to be there, counted from word `base` */
static void seat(q4ctx * c, int l, int u, int n, int base) { place * P = c->pl[u][l]; int16_t * of = c->of[u][l]; const int L = LIM[u]; static int pl[Q4C_BIG], po[Q4C_BIG]; static uint16_t want[Q4C_BIG]; int miss = 0, q = 0; for (int i = 0; i < n; ++i) { const int j = c->todo[i], s = of[j]; if (s < 0) { c->todo[miss++] = j; continue; } P[s].age = c->stamp; want[s] = (uint16_t) (j + 1); }
    if (miss) { int cnt[1024] = { 0 }, d = 1023, left = miss, k = 0; for (int s = 0; s < L; ++s) if (P[s].age != c->stamp) { const uint32_t g = c->stamp - P[s].age; ++cnt[P[s].own < 0 || g > 1023 ? 1023 : g]; } while (d > 0 && cnt[d] < left) left -= cnt[d--];
        for (int s = 0; s < L && k < miss; ++s) { if (P[s].age == c->stamp) continue; const uint32_t g0 = c->stamp - P[s].age; const int g = P[s].own < 0 || g0 > 1023 ? 1023 : (int) g0; if (g < d || (g == d && left-- <= 0)) continue; const int j = c->todo[k++]; if (P[s].own >= 0) of[P[s].own] = -1; P[s].own = j; P[s].age = c->stamp; of[j] = (int16_t) s; want[s] = (uint16_t) (j + 1); } }
    for (int s = 0; s < L; ++s) if (want[s]) { const int j = want[s] - 1, f = base - 4 * j < 4 ? base - 4 * j : 4; want[s] = 0; if (P[s].pool != j || P[s].fill < f) { pl[q] = s; po[q++] = j; } } bring(c, l, u, pl, po, q); }
int q4c_live(q4ctx * c, int l, int row0, int T, int a, int n, float * mask, float * om) { if (c->ac_on && c->ac_ran[l]) ac_sync_from_ctrl(c, l); const double tl0 = now(); const int base = c->cf + row0; q4c_stat * st = &c->st[l]; ++c->stamp; ++c->nstamp; ++st->calls; place * P = c->pl[0][l]; int16_t * of = c->of[0][l]; int k0 = 0, ok = 0;
    for (int t = a; t < a + n; ++t, ++ok) { const int np = (c->cf + t + 1) / 4, k = c->nid[t] + 1, was = k0; for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j >= base || c->need[j] == c->nstamp) continue; /* only words of this call, or already in the list */ if (k0 == LIM[0]) { /* full: this word has to wait for the next call */ if (!ok) { fprintf(stderr, "q4ctx: a word with too many pools\n"); abort(); } k0 = was; goto full; } c->need[j] = c->nstamp; c->todo[k0++] = j; } }
    if (0) { full: ++st->split; }
    { const double ts0 = now(), cb = st->copy_ms; seat(c, l, 0, k0, base); st->seat_ms += (now() - ts0) - (st->copy_ms - cb); } (void) P;
    const double tm0 = now();
    const float32x4_t no = vdupq_n_f32(-30000), yes = vdupq_n_f32(0); for (int r = 0; r < T; ++r) { float * m = mask + (size_t) r * Q4C_CELLS, * w = om + (size_t) r * (size_t) T; for (int i = 0; i < Q4C_CELLS; i += 16) { vst1q_f32(m + i, no); vst1q_f32(m + i + 4, no); vst1q_f32(m + i + 8, no); vst1q_f32(m + i + 12, no); } for (int i = 0; i < T; ++i) w[i] = -30000; const int t = row0 + r; if (t < a || t >= a + ok) { m[0] = -1000; w[r] = 0; continue; }
        const int np = (c->cf + t + 1) / 4, k = c->nid[t] + 1, p = c->cf + t; int open = 0; for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j + 4 <= base) { vst1q_f32(m + 4 * of[j], yes); open = 1; } else for (int q = 4 * j; q < 4 * j + 4 && q <= p; ++q) { if (q < base) { m[4 * of[j] + q - 4 * j] = 0; open = 1; } else w[q - base] = 0; } }
        if (c->holes[l]) for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j >= base) continue; const uint8_t * h = small(c->s[j / SEGP], l) + O_HOLE + 4 * (j % SEGP); for (int q = 0; q < 4; ++q) if (4 * j + q < base && h[q]) m[4 * of[j] + q] = -30000; } if (!open || c->holes[l]) { int any = 0; for (int i = 0; i < Q4C_CELLS && !any; ++i) any = m[i] == 0; if (!any) m[0] = -1000; } /* a block without any open cell gives no numbers (PROGRAMS.md 5b) */ }
    c->o.clean(c->o.be, mask, (size_t) T * Q4C_CELLS * 4); c->o.clean(c->o.be, om, (size_t) T * (size_t) T * 4);
    if (c->ac_on) c->ac_dirty[l] = 1;
    { const double tl1 = now(); st->mask_ms += tl1 - tm0; st->live_ms += tl1 - tl0; } return ok; }
/* ---- groups: words of a block that want the same pools go into one call, whatever their order. All words of the block are in the store already */
#define WORDS64(p) (((p) / 4 + 64) / 64)
static void some_bits(q4ctx * c, int t, void * a) { (void) a; uint64_t * b = c->bits[t]; memset(b, 0, sizeof c->bits[t]); for (int i = 0; i < c->nid[t]; ++i) b[c->ids[t][i] >> 6] |= 1ull << (c->ids[t][i] & 63); const int p = c->cf + t, tail = (p + 1) / 4; if (4 * tail < p) b[tail >> 6] |= 1ull << (tail & 63); }
void q4c_plan(q4ctx * c) { if (!c->bits) { c->bits = malloc(MOST * sizeof *c->bits); c->left = malloc(MOST * sizeof(int)); if (!c->bits || !c->left) { fprintf(stderr, "q4ctx: no memory\n"); abort(); } } q4c_par(c, c->cn, 16, some_bits, NULL); for (int i = 0; i < c->cn; ++i) c->left[i] = i; c->nleft = c->cn; c->rs = c->ln[1] && c->cf + c->cn > q4c_small; }
static int lacks(const uint64_t * w, const uint64_t * u, int n) { uint64x2_t s = vdupq_n_u64(0); for (int i = 0; i < n; i += 8) { uint8x16_t k = vdupq_n_u8(0); for (int q = 0; q < 8; q += 2) k = vaddq_u8(k, vcntq_u8(vreinterpretq_u8_u64(vbicq_u64(vld1q_u64(w + i + q), vld1q_u64(u + i + q))))); s = vpadalq_u32(s, vpaddlq_u16(vpaddlq_u8(k))); } return (int) vaddvq_u64(s); }
int q4c_big(const q4ctx * c) { return c->rs; }
int q4c_next(q4ctx * c, int l, int T, int * w) { if (!c->nleft) return 0; uint64_t u[NW64 + 8] = { 0 }, live[NW64 + 8] = { 0 }; const int n64 = (WORDS64(c->cf + c->cn) + 7) / 8 * 8 < NW64 ? (WORDS64(c->cf + c->cn) + 7) / 8 * 8 : NW64 / 8 * 8; for (int i = 0; i < LIM[c->rs]; ++i) { const int j = c->pl[c->rs][l][i].own; if (j >= 0) live[j >> 6] |= 1ull << (j & 63); } int n = 0, held = 0; while (n < T && c->nleft) { int at = 0, m = 1 << 30; for (int i = 0; i < c->nleft; ++i) { const int k = lacks(c->bits[c->left[i]], n ? u : live, n64); if (k < m) { m = k; at = i; if (!k) break; } } const int t = c->left[at]; if (!n) m = lacks(c->bits[t], u, n64); if (held + m > LIM[c->rs]) break; held += m; for (int i = 0; i < n64; ++i) u[i] |= c->bits[t][i]; w[n++] = t; --c->nleft; memmove(c->left + at, c->left + at + 1, (size_t) (c->nleft - at) * sizeof(int)); } return n; }
void q4c_group(q4ctx * c, int l, int T, const int * w, int n, float * mask, float * om) { if (c->ac_on && !c->rs && c->ac_ran[l]) ac_sync_from_ctrl(c, l); q4c_stat * st = &c->st[l]; ++c->stamp; ++c->nstamp; ++st->calls; const int u = c->rs, L = c->ln[u], cells = 4 * L; place * P = c->pl[u][l]; int16_t * of = c->of[u][l]; int k0 = 0; (void) P;
    for (int r = 0; r < n; ++r) { const int t = w[r], p = c->cf + t, np = (p + 1) / 4, k = c->nid[t] + 1; for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j >= p || c->need[j] == c->nstamp) continue; c->need[j] = c->nstamp; if (k0 == LIM[u]) { fprintf(stderr, "q4ctx: a group with too many pools\n"); abort(); } c->todo[k0++] = j; } } seat(c, l, u, k0, c->words[l]);
    const float32x4_t no = vdupq_n_f32(-30000), yes = vdupq_n_f32(0); for (int i = 0; i < T * T; ++i) om[i] = i % (T + 1) ? -30000 : 0; for (int r = 0; r < T; ++r) { float * m = mask + (size_t) r * (size_t) cells; for (int i = 0; i < cells; i += 16) { vst1q_f32(m + i, no); vst1q_f32(m + i + 4, no); vst1q_f32(m + i + 8, no); vst1q_f32(m + i + 12, no); } if (r >= n) { m[0] = -1000; continue; }
        const int t = w[r], p = c->cf + t, np = (p + 1) / 4, k = c->nid[t] + 1; int open = 0, own = np * 4 <= p; for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j + 3 < p) { vst1q_f32(m + 4 * of[j], yes); open = 1; } else for (int q = 4 * j; q < 4 * j + 4 && q <= p; ++q) { if (q < p) { m[4 * of[j] + q - 4 * j] = 0; open = 1; } else own = 1; } } if (!own) om[r * T + r] = -30000; if (!open) m[0] = -1000; }
    c->o.clean(c->o.be, mask, (size_t) T * (size_t) cells * 4); c->o.clean(c->o.be, om, (size_t) T * (size_t) T * 4); if (c->ac_on && !u) c->ac_dirty[l] = 1; }
/* the live block inside the weights: PROGRAMS.md section 6. Neighbours (8 places) share the cache lines of the keys, so they are written together. big: the block for reading = 1,024 places each in 4 parts; head 0: 4 times (keys, values), then head 1, 512 KB each */
void q4c_place(uint8_t * p0, int big, const int * pl, const uint8_t * const * src, int n) { static const size_t B[2][4] = { { 13652032, 14176320, 14700608, 15224896 }, { 0, 4194304, 524288, 4718592 } }; const size_t * KB = B[big], * VB = B[big] + 2; for (int i = 0; i < n;) { const int G8 = pl[i] >> 3, G = G8 & 127; int e = i + 1; while (e < n && pl[e] >> 3 == G8) ++e; uint8_t * p1 = p0 + (size_t) (G8 >> 7) * 1048576; const size_t t = (size_t) G >> 3, g = (size_t) G & 7;
        for (int h = 0; h < 2; ++h) { for (size_t b = 0; b < 8; ++b) for (size_t v = 0; v < 512; v += 64) __asm__ volatile("dc civac, %0" : : "r"(p1 + KB[h] + ((g * 8 + b) * 16 + t) * 512 + v)); for (size_t b = 0; b < 16; ++b) for (size_t v = 0; v < 256; v += 64) __asm__ volatile("dc civac, %0" : : "r"(p1 + VB[h] + ((size_t) G * 16 + b) * 256 + v)); } __asm__ volatile("dsb ish");      /* the NPU writes here too: no old copy of a line may come back */
        for (int h = 0; h < 2; ++h) { for (size_t b = 0; b < 8; ++b) { uint8_t * d = p1 + KB[h] + ((g * 8 + b) * 16 + t) * 512; for (size_t v = 0; v < 16; v += 2) { for (int q = i; q < e; ++q) { const uint32_t * s = (const uint32_t *) (src[q] + 512 * h) + b * 16 + v; ((uint32_t *) (d + v * 32))[pl[q] & 7] = s[0]; ((uint32_t *) (d + v * 32 + 32))[pl[q] & 7] = s[1]; } __asm__ volatile("dc cvac, %0" : : "r"(d + v * 32)); } }
            for (size_t b = 0; b < 16; ++b) { uint8_t * d = p1 + VB[h] + ((size_t) G * 16 + b) * 256; for (int q = i; q < e; ++q) { const int r = pl[q] & 7; vst1q_u8_x2(d + 32 * r, vld1q_u8_x2(src[q] + 1024 + 512 * h + 32 * b)); if (q + 1 == e || (pl[q + 1] & 7) >> 1 != r >> 1) __asm__ volatile("dc cvac, %0" : : "r"(d + 32 * r)); } } } i = e; } __asm__ volatile("dsb ish"); }
/* ---- open, reset, snapshots ---- */
static void empty(q4ctx * c) { for (int l = 0; l < c->o.layers; ++l) { c->ep[l] = c->words[l] = c->holes[l] = c->nprev[l] = c->np_valid[l] = c->ac_valid[l] = c->ac_ran[l] = 0; c->ac_dirty[l] = 1; for (int u = 0; u < 2; ++u) { if (!c->ln[u]) continue; memset(c->of[u][l], 0xFF, sizeof c->of[u][l]); for (int i = 0; i < c->ln[u]; ++i) c->pl[u][l][i] = (place) { -1, 0, -1, 0 }; } if (c->ac_on && c->ac_wk[l]) { memset(c->ac_wk[l], 0, 2 * 2228224); c->o.clean(c->o.be, c->ac_wk[l], 2 * 2228224); } } c->stamp = 2000; }
void q4c_reset(q4ctx * c) { for (int i = 0; i < NSEG; ++i) { unref(c->s[i]); c->s[i] = NULL; } empty(c); }
q4ctx * q4c_open(const q4c_opts * o, char * err, size_t errn) { if (o->layers < 1 || o->layers > MAXL) { snprintf(err, errn, "q4ctx: 1 .. %d layers", MAXL); return NULL; } q4ctx * c = calloc(1, sizeof *c); c->o = *o; for (int l = 0; l < o->layers; ++l) { memcpy(c->gk[l], o->knorm[l], sizeof c->gk[l]); memcpy(c->gq[l], o->qnorm[l], sizeof c->gq[l]); for (int u = 0; u < 2; ++u) { c->ks[u][l] = u ? (o->big ? o->ks2[l] : NULL) : o->ks[l]; c->vs[u][l] = u ? (o->big ? o->vs2[l] : NULL) : o->vs[l]; } } c->ln[0] = Q4C_LIVE; c->ln[1] = o->big ? Q4C_BIG : 0; c->rs = o->big != 0; const size_t L = (size_t) o->layers; c->raw = calloc(L, sizeof *c->raw); for (int u = 0; u < 1 + (o->big != 0); ++u) { c->of[u] = malloc(L * sizeof *c->of[u]); if (!c->of[u]) return NULL; for (size_t l = 0; l < L; ++l) if (!(c->pl[u][l] = malloc((size_t) c->ln[u] * sizeof(place)))) return NULL; } c->qy = malloc(MOST * sizeof *c->qy); c->ids = malloc(MOST * sizeof *c->ids); c->nid = calloc(MOST, sizeof(int)); c->prev = malloc(L * sizeof *c->prev); c->nprev = calloc(L, sizeof(int)); c->need = calloc(NP + 1, 4); c->todo = malloc((Q4C_BIG + 4) * sizeof(int)); if (!c->raw || !c->qy || !c->ids || !c->nid || !c->prev || !c->need || !c->todo) { snprintf(err, errn, "q4ctx: no memory"); return NULL; }
    for (int i = 0; i < 32; ++i) c->inv[i] = pow(1e7, -2.0 * i / 64); c->stamp = 2000; empty(c); pthread_mutex_init(&c->m, NULL); pthread_cond_init(&c->go, NULL); pthread_cond_init(&c->end, NULL); c->nt = o->threads > 1 ? (o->threads > 8 ? 8 : o->threads) - 1 : 0; for (int i = 0; i < c->nt; ++i) pthread_create(&c->th[i], NULL, worker, c); return c; }
q4csnap * q4c_save(q4ctx * c) { if (c->ac_on) { uint32_t max_st = c->stamp; for (int l = 0; l < c->o.layers; ++l) if (c->ac_ran[l] && c->ac_ctrl[l]) { if (c->ac_fresh) c->ac_fresh(c->o.be, c->ac_ctrl[l], sizeof *c->ac_ctrl[l]); if (c->ac_ctrl[l]->stamp > max_st) max_st = c->ac_ctrl[l]->stamp; } for (int l = 0; l < c->o.layers; ++l) if (c->ac_ran[l] && c->ac_ctrl[l]) { const uint32_t shift = max_st - c->ac_ctrl[l]->stamp; ac_sync_from_ctrl(c, l); if (shift) for (int i = 0; i < c->ln[0]; ++i) c->pl[0][l][i].age += shift; } c->stamp = max_st; } q4csnap * s = calloc(1, sizeof *s); if (!s) return NULL; s->layers = c->o.layers; s->ns = NSEG; memcpy(s->words, c->words, sizeof s->words); memcpy(s->holes, c->holes, sizeof s->holes); memcpy(s->raw, c->raw, (size_t) s->layers * sizeof *c->raw); for (int i = 0; i < NSEG; ++i) if ((s->s[i] = c->s[i])) ++s->s[i]->ref; memset(s->p.own, 0xFF, sizeof s->p.own); s->p.stamp = c->stamp; for (int l = 0; l < s->layers; ++l) for (int u = 0; u < 2; ++u) for (int i = 0; i < c->ln[u]; ++i) { const int k = u * Q4C_LIVE + i; s->p.own[l][k] = (int16_t) c->pl[u][l][i].own; s->p.age[l][k] = c->pl[u][l][i].age; } return s; }
void q4c_drop(q4csnap * s) { if (!s) return; for (int i = 0; i < NSEG; ++i) unref(s->s[i]); free(s); }
int q4c_load(q4ctx * c, const q4csnap * s, int same) { if (s->layers != c->o.layers) return 1; if (c->ac_on) { for (int l = 0; l < c->o.layers; ++l) if (c->ac_ran[l]) ac_sync_from_ctrl(c, l); } for (int i = 0; i < NSEG; ++i) { seg * n = s->s[i]; if (n) ++n->ref; unref(c->s[i]); c->s[i] = n; if (n) enter(c, i, n); } memcpy(c->words, s->words, sizeof s->words); memcpy(c->holes, s->holes, sizeof s->holes); memcpy(c->raw, s->raw, (size_t) s->layers * sizeof *c->raw);
    c->stamp = s->p.stamp; for (int l = 0; l < c->o.layers; ++l) { c->nprev[l] = 0; if (c->ep[l] > same / 4) c->ep[l] = same / 4; for (int u = 0; u < 2; ++u) { if (!c->ln[u]) continue; int16_t * of = c->of[u][l]; memset(of, 0xFF, sizeof c->of[u][l]); for (int i = 0; i < c->ln[u]; ++i) { place * q = &c->pl[u][l][i]; const int k = u * Q4C_LIVE + i; q->own = s->p.own[l][k]; q->age = s->p.age[l][k]; if (q->own >= 0) of[q->own] = (int16_t) i; if (q->pool >= 0 && 4 * q->pool + q->fill > same) { q->pool = -1; q->fill = 0; } } }
        if (c->ac_on && c->ac_kv[l] && c->ac_wk[l]) {
            const int keep = same / 4;
            int want_kv = (c->words[l] + 3) / 4; if (want_kv > c->ac_maxp) want_kv = c->ac_maxp;
            int want_wk = c->words[l] / 4;       if (want_wk > c->ac_maxp) want_wk = c->ac_maxp;
            if (keep < c->ac_valid[l]) c->ac_valid[l] = keep;
            const int prev_valid = c->ac_valid[l];
            if (want_kv > prev_valid) {
                uint8_t * kh_b = c->ac_kv[l] + atc_kv_holes_off(c->ac_maxp);
                for (int p = prev_valid; p < want_kv; ++p) {
                    const uint8_t * m = small(c->s[p / SEGP], l);
                    const int j = p % SEGP;
                    memcpy(kh_b + 4 * p, m + O_HOLE + 4 * j, 4);
                    if (p < want_wk) {
                        const int8_t * k = (const int8_t *) m + O_KEY + (size_t) (j & ~1) * ID;
                        int8_t q[ID];
                        for (int ii = 0; ii < 16; ++ii) memcpy(q + 8 * ii, k + 16 * ii + 8 * (j & 1), 8);
                        const float sc = ((const float *) (m + O_KS))[j];
                        ac_pack_wk(c, l, p, q, sc, 0);
                    }
                }
                c->o.clean(c->o.be, kh_b + 4 * prev_valid, (size_t) (want_kv - prev_valid) * 4);
                if (want_wk > prev_valid) c->o.clean(c->o.be, c->ac_wk[l], 2 * 2228224);
                c->ac_valid[l] = want_wk;
            }
            c->ac_dirty[l] = 1;
            c->ac_ran[l] = 0;
        }
#ifdef Q4_HAS_NPOOL
        if (c->npool) {
            const int keep = same / 4, want = c->words[l] / 4;
            if (keep < c->np_valid[l]) c->np_valid[l] = keep;
            if (want > c->np_valid[l]) {
                for (int p = c->np_valid[l]; p < want; ++p) {
                    const uint8_t * m = small(c->s[p / SEGP], l);
                    const int j = p % SEGP;
                    const int8_t * k = (const int8_t *) m + O_KEY + (size_t) (j & ~1) * ID;
                    int8_t q[ID];
                    for (int i = 0; i < 16; ++i) memcpy(q + 8 * i, k + 16 * i + 8 * (j & 1), 8);
                    const float sc = ((const float *) (m + O_KS))[j];
                    q4npool_put_key_bulk((q4npool *) c->npool, l, p, q, sc);
                }
                q4npool_flush_layer((q4npool *) c->npool, l);
                c->np_valid[l] = want;
            }
        }
#endif
    } return 0; }
static int piece_out(const seg * s, FILE * f) { for (int l = 0; l < s->layers; ++l) if (fwrite(s->co[l], L_CO, 1, f) != 1 || fwrite(s->sc[l], L_SC, 1, f) != 1 || fwrite(small(s, l), SMAL, 1, f) != 1) return 1; return 0; }
/* a piece from a file: straight to its place at home if that is free */
static seg * piece_in(q4ctx * c, int i, int layers, FILE * f) { seg * s = blank(layers); if (!s) return NULL; if (c && layers == c->o.layers && homes(c, i) && !c->hs[i] && !c->s[i]) inside(c, s, i); else { s->own = mem((size_t) layers * BIGL); outside(s); } int bad = 0; for (int l = 0; l < layers && !bad; ++l) { bad = fread(s->co[l], L_CO, 1, f) != 1 || fread(s->sc[l], L_SC, 1, f) != 1 || fread(small(s, l), SMAL, 1, f) != 1; if (s->at) { c->o.clean(c->o.be, s->co[l], L_CO); c->o.clean(c->o.be, s->sc[l], L_SC); } } if (bad) { unref(s); return NULL; } return s; }
int q4c_write(const q4csnap * s, void * file) { FILE * f = file; const int32_t h[3] = { 0x5134435A, s->layers, SEGL }, ns = NSEG; if (fwrite(h, 4, 3, f) != 3 || fwrite(s->words, sizeof s->words, 1, f) != 1 || fwrite(s->holes, sizeof s->holes, 1, f) != 1 || fwrite(s->raw, sizeof s->raw, 1, f) != 1 || fwrite(&s->p, sizeof s->p, 1, f) != 1 || fwrite(&ns, 4, 1, f) != 1) return 1; for (int i = 0; i < NSEG; ++i) { const int32_t k = s->s[i] != NULL; if (fwrite(&k, 4, 1, f) != 1 || (k && piece_out(s->s[i], f))) return 1; } return 0; }
q4csnap * q4c_read(q4ctx * c, void * file) { FILE * f = file; int32_t h[3]; q4csnap * s = calloc(1, sizeof *s); if (!s || fread(h, 4, 3, f) != 3 || h[0] < 0x51344358 || h[0] > 0x5134435A || h[1] < 1 || h[1] > MAXL || h[2] != SEGL) { free(s); return NULL; } s->layers = h[1]; s->ns = NSEG; memset(s->p.own, 0xFF, sizeof s->p.own); s->p.stamp = 2000; /* kinds: ..58 without a plan, ..59 with one, both with 72 pieces; ..5A tells the number of pieces */ int32_t ns = 72; int bad = fread(s->words, sizeof s->words, 1, f) != 1 || fread(s->holes, sizeof s->holes, 1, f) != 1 || fread(s->raw, sizeof s->raw, 1, f) != 1 || (h[0] >= 0x51344359 && fread(&s->p, sizeof s->p, 1, f) != 1) || (h[0] == 0x5134435A && fread(&ns, 4, 1, f) != 1) || ns < 1 || ns > NSEG; for (int l = 0; l < MAXL && !bad; ++l) for (int i = 0; i < Q4C_LIVE + Q4C_BIG; ++i) bad |= s->p.own[l][i] < -1; for (int l = 0; l < s->layers; ++l) bad |= s->words[l] < 0 || s->words[l] > Q4C_MAX; for (int i = 0; i < ns && !bad; ++i) { int32_t k; bad = fread(&k, 4, 1, f) != 1; if (bad || !k) continue; bad = !(s->s[i] = piece_in(c, i, s->layers, f)); } for (int l = 0; l < s->layers && !bad; ++l) for (int i = 0; i < (s->words[l] + SEGW - 1) / SEGW; ++i) bad |= !s->s[i]; if (bad) { q4c_drop(s); return NULL; } return s; }
size_t q4c_bytes(const q4ctx * c) { size_t n = 0; for (int i = 0; i < NSEG; ++i) if (c->s[i]) n += segbytes(c->s[i]); return n; }
size_t q4c_sum(const q4ctx * c, const q4csnap * const * v, int n) { size_t k = 0; for (int i = 0; i < NSEG; ++i) for (int a = 0; a < n; ++a) { const seg * s = v[a] ? v[a]->s[i] : NULL; int old = !s || s == c->s[i]; for (int b = 0; b < a && !old; ++b) old = v[b] && v[b]->s[i] == s; if (!old) k += segbytes(s); } return k; }
size_t q4c_snapbytes(const q4csnap * s) { size_t n = sizeof *s; for (int i = 0; i < NSEG; ++i) if (s->s[i] && s->s[i]->ref == 1) n += segbytes(s->s[i]); return n; }
void q4c_stats(q4ctx * c, int l, q4c_stat * s, int reset) { memset(s, 0, sizeof *s); for (int i = l < 0 ? 0 : l; i < (l < 0 ? c->o.layers : l + 1); ++i) { const q4c_stat * a = &c->st[i]; s->words += a->words; s->changed += a->changed; s->copied += a->copied; s->calls += a->calls; s->split += a->split; s->score_ms += a->score_ms; s->copy_ms += a->copy_ms; s->add_ms += a->add_ms; s->seat_ms += a->seat_ms; s->mask_ms += a->mask_ms; s->live_ms += a->live_ms; s->npu_score_tpu_ms += a->npu_score_tpu_ms; s->npu_score_fw_ms += a->npu_score_fw_ms; s->npu_prep_ms += a->npu_prep_ms; if (reset) memset(&c->st[i], 0, sizeof c->st[i]); } }
void q4c_set_npool(q4ctx * c, void * npool, int mode) { c->npool = npool; c->npool_mode = mode; memset(c->np_valid, 0, sizeof c->np_valid); }
void q4c_set_atchain(q4ctx * c, int max_pools, void ** p1_hosts, void ** ctrl_hosts, void ** kv_hosts, void (*fresh)(void * be, const void * p, size_t n)) {
    if (max_pools % SEGP) { fprintf(stderr, "q4ctx: %d pools are not a whole number of pieces\n", max_pools); abort(); }
    c->ac_on = 1;
    c->ac_maxp = max_pools;
    c->ac_fresh = fresh;
    for (int l = 0; l < c->o.layers; ++l) {
        c->ac_ctrl[l] = (at_chain_ctrl *) ctrl_hosts[l];
        c->ac_kv[l]   = kv_hosts[l] ? (uint8_t *) kv_hosts[l] : mem(atc_kv_total_bytes(max_pools)); /* a layer without its programs: ordinary memory, nothing is taken before it is written */
        if (p1_hosts[l]) {
            uint8_t * p1 = (uint8_t *) p1_hosts[l];
            c->ac_wk[l] = p1 + ATC_WK0_OFF;
            /* Pack layer indexer.q_norm as fp16 into p1 + ATC_QN_OFF! */
            __fp16 * qn = (__fp16 *) (p1 + ATC_QN_OFF);
            for (int i = 0; i < ID; ++i) qn[i] = (__fp16) c->gq[l][i];
            c->o.clean(c->o.be, qn, 256);
            memset(c->ac_wk[l], 0, 2 * 2228224);
            c->o.clean(c->o.be, c->ac_wk[l], 2 * 2228224);
        }
        c->ac_valid[l] = 0;
        c->ac_dirty[l] = 1;
        c->ac_ran[l] = 0;
        if (c->ac_ctrl[l]) ac_sync_to_ctrl(c, l);
    }
}
void q4c_chain_prep(q4ctx * c, int l, int first, int n) {
    at_chain_ctrl * ct = c->ac_ctrl[l];
    if (!ct) return;
    if (c->ac_dirty[l]) ac_sync_to_ctrl(c, l);
    ct->first = first;
    ct->n = n;
    ct->has_holes = c->holes[l] > 0;
    ct->max_pools = c->ac_maxp;
    ct->nbest = q4c_nbest;
    ct->nplaces = LIM[0];
    ct->words_in_store = c->words[l];
    ct->flags = 0;
    if ((first & 3) + n >= 4) {
        const int tp = (first >> 2) * 4;
        for (int i = 0; i < 32; ++i) {
            double si, co; sincos(tp * c->inv[i], &si, &co);
            ct->temp_cos[i] = (float) co;
            ct->temp_sin[i] = (float) si;
        }
    }
    c->o.clean(c->o.be, ct, 320);
    c->ac_ran[l] = 1;
    ++c->st[l].calls;
}
int q4c_chain_split(q4ctx * c, int l) {
    at_chain_ctrl * ct = c->ac_ctrl[l];
    if (!ct) return 0;
    if (c->ac_fresh) c->ac_fresh(c->o.be, &ct->out_copied, 64);
    c->st[l].copied += ct->out_copied;
    if (ct->out_split) ++c->st[l].split;
    return ct->out_split;
}

/* ---- blocks with the choice made on the NPU ---- */
int q4c_group_list(q4ctx * c, int l, int T, const int * w, int n, uint16_t * pairs, struct grp_row * rows, uint16_t * list, unsigned at, float * om) { if (c->ac_on && !c->rs && c->ac_ran[l]) ac_sync_from_ctrl(c, l); const int u = c->rs, L = c->ln[u], cells = 4 * L; q4c_stat * st = &c->st[l]; ++c->stamp; ++c->nstamp; ++st->calls; int16_t * of = c->of[u][l]; int k0 = 0;
    for (int r = 0; r < n; ++r) { const int t = w[r], p = c->cf + t, np = (p + 1) / 4, k = c->nid[t] + 1; for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j >= p || c->need[j] == c->nstamp) continue; c->need[j] = c->nstamp; if (k0 == LIM[u]) { fprintf(stderr, "q4ctx: a group with too many pools\n"); abort(); } c->todo[k0++] = j; } }
    c->em = pairs; c->emn = 0; seat(c, l, u, k0, c->words[l]); c->em = NULL; (void) cells; for (int i = 0; i < T * T; ++i) om[i] = i % (T + 1) ? -30000 : 0;
    for (int r = 0; r < T; ++r) { struct grp_row * q = rows + r; *q = (struct grp_row) { .at = at + (unsigned) r * 1024 }; if (r >= n) { q->none = 1; continue; } uint16_t * a = list + (size_t) r * 512; const int t = w[r], p = c->cf + t, np = (p + 1) / 4, k = c->nid[t] + 1; int own = np * 4 <= p;
        for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j + 3 < p) a[q->n++] = (uint16_t) of[j]; else for (int e = 4 * j; e < 4 * j + 4 && e <= p; ++e) { if (e < p) q->cell[q->ncell++] = (unsigned) (4 * of[j] + e - 4 * j); else own = 1; } } if (!own) om[r * T + r] = -30000; q->none = !q->n && !q->ncell; }
    if (c->ac_on && !u) c->ac_dirty[l] = 1; c->o.clean(c->o.be, om, (size_t) T * (size_t) T * 4); return c->emn; }
/* ---- up to 8 words that are still being written (q4w8.c), beyond the first 2,051: the choice is in ids (q4c_seats), nothing of these words is in the store. Their pools get places in the live block of 1,024 word after word, and as many words as fit go into one call (q4c_eight_next until it returns 0). So neither the place of a pool nor the calls of a word depend on the words behind it: wrong guesses change no digit. q4c_eight_keep: the plan as if only the first k words had been there */
typedef struct { int on, base, n, at; uint32_t stamp, start; int nid[8]; int16_t own[Q4C_LIVE]; uint32_t age[Q4C_LIVE]; uint16_t ids[8][Q4C_BEST]; } plan8; static plan8 * E8[MAXL];
/* places for the pools of word t; 1 = no room next to the words since `start` */
static int sit(q4ctx * c, int l, const plan8 * e, int t, uint32_t start) { place * P = c->pl[0][l]; int16_t * of = c->of[0][l]; const int L = LIM[0], n = e->nid[t], base = e->base, tail = (base + t + 1) / 4; const uint32_t stamp = e->stamp + 1 + (uint32_t) t; static uint8_t mine_[Q4C_LIVE]; memset(mine_, 0, sizeof mine_); int miss = 0; for (int i = 0; i <= n; ++i) { const int j = i < n ? e->ids[t][i] : tail; if (4 * j >= base) continue; const int s = of[j]; if (s < 0) c->todo[miss++] = j; else mine_[s] = 1; }
    if (miss) { int cnt[1024] = { 0 }, d = 1023, left = miss, k = 0, room = 0; for (int s = 0; s < L; ++s) if (!mine_[s]) { const uint32_t g = stamp - P[s].age; const int o = P[s].own < 0 || g > 1023 ? 1023 : (int) g; ++cnt[o]; room += o > (int) (stamp - start); } if (room < miss) return 1; while (d > 0 && cnt[d] < left) left -= cnt[d--];
        for (int s = 0; s < L && k < miss; ++s) { if (mine_[s]) continue; const uint32_t g0 = stamp - P[s].age; const int g = P[s].own < 0 || g0 > 1023 ? 1023 : (int) g0; if (g < d || (g == d && left-- <= 0)) continue; const int j = c->todo[k++]; if (P[s].own >= 0) of[P[s].own] = -1; P[s].own = j; of[j] = (int16_t) s; mine_[s] = 1; } }
    for (int s = 0; s < L; ++s) if (mine_[s]) P[s].age = stamp; return 0; }
static void unsit(q4ctx * c, int l) { plan8 * e = E8[l]; if (!e || !e->on) return; place * P = c->pl[0][l]; int16_t * of = c->of[0][l]; for (int s = 0; s < Q4C_LIVE; ++s) if (P[s].own != e->own[s] && P[s].own >= 0) of[P[s].own] = -1; for (int s = 0; s < Q4C_LIVE; ++s) { if (P[s].own != e->own[s] && e->own[s] >= 0) of[e->own[s]] = (int16_t) s; P[s].own = e->own[s]; P[s].age = e->age[s]; } e->on = 0; }
int q4c_eight_begin(q4ctx * c, int l) { if (c->ac_on && c->ac_ran[l]) ac_sync_from_ctrl(c, l); unsit(c, l); plan8 * e = E8[l]; if (!e && !(e = E8[l] = calloc(1, sizeof *e))) return 1; if (c->cn > 8) return 1; const place * P = c->pl[0][l]; for (int s = 0; s < Q4C_LIVE; ++s) { e->own[s] = (int16_t) P[s].own; e->age[s] = P[s].age; } e->on = 1; e->base = c->cf; e->n = c->cn; e->at = 0; e->stamp = e->start = c->stamp; memcpy(e->nid, c->nid, (size_t) e->n * sizeof(int)); memcpy(e->ids, c->ids, (size_t) e->n * sizeof e->ids[0]); if (c->ac_on) c->ac_dirty[l] = 1; return 0; }
int q4c_eight_next(q4ctx * c, int l, int T, int * first, uint16_t * pairs, int * npairs, struct grp_row * rows, uint16_t * list, unsigned at, float * om) { plan8 * e = E8[l]; if (e->at >= e->n) return 0; place * P = c->pl[0][l]; int16_t * of = c->of[0][l]; const int base = e->base, a = e->at; int t = a; const uint32_t start = e->stamp + 1 + (uint32_t) a; ++c->st[l].calls; while (t < e->n && !sit(c, l, e, t, start)) ++t; if (t == a) return -1; e->at = t; *first = a;
    int np = 0; for (int s = 0; s < LIM[0]; ++s) { if (P[s].own < 0 || (int32_t) (P[s].age - start) < 0) continue; const int j = P[s].own, f = base - 4 * j < 4 ? base - 4 * j : 4; if (P[s].pool == j && P[s].fill >= f) continue; P[s].pool = j; P[s].fill = f; pairs[2 * np] = (uint16_t) s; pairs[2 * np++ + 1] = (uint16_t) j; } c->st[l].copied += np; *npairs = np;
    for (int i = 0; i < T * T; ++i) om[i] = -30000; for (int r = 0; r < T; ++r) { struct grp_row * q = rows + r; *q = (struct grp_row) { .at = at + (unsigned) r * 1024 }; if (r < a || r >= t) { q->none = 1; om[r * T + r] = 0; continue; } uint16_t * z = list + (size_t) r * 512; const int p = base + r, tail = (p + 1) / 4, k = e->nid[r];
        for (int i = 0; i <= k; ++i) { const int j = i < k ? e->ids[r][i] : tail; if (4 * j + 4 <= base) z[q->n++] = (uint16_t) of[j]; else for (int x = 4 * j; x < 4 * j + 4 && x <= p; ++x) { if (x < base) q->cell[q->ncell++] = (unsigned) (4 * of[j] + x - 4 * j); else om[r * T + x - base] = 0; } } q->none = !q->n && !q->ncell; }
    c->o.clean(c->o.be, om, (size_t) T * (size_t) T * 4); return t - a; }
void q4c_eight_keep(q4ctx * c, int k) { if (k < 0) { for (int l = 0; l < MAXL; ++l) if (E8[l]) E8[l]->on = 0; return; } int any = 0; uint32_t z = c->stamp; for (int l = 0; l < c->o.layers; ++l) { plan8 * e = E8[l]; if (!e || !e->on) continue; if (!any || (int32_t) (e->stamp - z) > 0) z = e->stamp; any = 1; if (k >= e->n) { e->on = 0; continue; } unsit(c, l); uint32_t start = e->stamp + 1; for (int t = 0; t < k; ++t) if (sit(c, l, e, t, start)) { start = e->stamp + 1 + (uint32_t) t; sit(c, l, e, t, start); } } if (any) c->stamp = z + (uint32_t) k; }
int q4c_plain_list(q4ctx * c, int l, int words, uint16_t * pairs) { const int w = c->words[l]; c->words[l] = words; c->em = pairs; c->emn = 0; q4c_plain(c, l); c->em = NULL; c->words[l] = w; return c->emn; }
void q4c_bare(q4ctx * c, int on) { c->bare = on; } const float * q4c_raw(const q4ctx * c, int l) { return c->raw[l][0]; } const float * q4c_gain(const q4ctx * c, int l, int query) { return query ? c->gq[l] : c->gk[l]; }
void q4c_key_put(q4ctx * c, int l, int pool, const int8_t * q, float s) { key_in(small(mine(c, pool / SEGP), l), pool % SEGP, q, s); if (c->ac_on && c->ac_wk[l] && pool + 1 > c->ac_valid[l]) c->ac_valid[l] = pool + 1; }
void q4c_key_get(const q4ctx * c, int l, int pool, int8_t * q, float * s) { const uint8_t * m = small(c->s[pool / SEGP], l); const int j = pool % SEGP; const int8_t * k = (const int8_t *) m + O_KEY + (size_t) (j & ~1) * ID; for (int i = 0; i < 16; ++i) memcpy(q + 8 * i, k + 16 * i + 8 * (j & 1), 8); *s = ((const float *) (m + O_KS))[j]; }
uint16_t * q4c_seats(q4ctx * c, int l, int first, int n, int ** nid) { c->cl = l; c->cf = first; c->cn = n; c->temp = -1; *nid = c->nid; return c->ids[0]; } void q4c_seated(q4ctx * c, int l) { seated(c, l, 0); c->ep[l] = (c->cf + c->cn) / 4; } int q4c_epoch(const q4ctx * c, int l) { return c->ep[l]; } void q4c_seen(q4ctx * c, int l, int pools) { c->ep[l] = pools; }

/* TEST ONLY (Q4_SHADOW): does what lies in the memory of the NPU equal what the old way would have put there? */
void q4c_shadow(q4ctx * c, int l, int T, const int * w, int n, const float * mask, const uint8_t * live, const float * ks, const float * vs) { const int u = c->rs, L = c->ln[u], cells = 4 * L; static float * m0; static uint8_t * W; if (!m0) { m0 = malloc((size_t) T * (size_t) cells * 4); W = malloc(8 << 20); } int16_t * of = c->of[u][l];
    for (int i = 0; i < T * cells; ++i) m0[i] = -30000; for (int r = 0; r < T; ++r) { float * m = m0 + (size_t) r * (size_t) cells; if (r >= n) { m[0] = -1000; continue; } const int t = w[r], p = c->cf + t, np = (p + 1) / 4, k = c->nid[t] + 1; int open = 0; for (int i = 0; i < k; ++i) { const int j = i < k - 1 ? c->ids[t][i] : np; if (4 * j + 3 < p) { for (int q = 0; q < 4; ++q) m[4 * of[j] + q] = 0; open = 1; } else for (int q = 4 * j; q < 4 * j + 4 && q <= p; ++q) if (q < p) { m[4 * of[j] + q - 4 * j] = 0; open = 1; } } if (!open) m[0] = -1000; }
    int bad = 0, rowbad = 0; for (int r = 0; r < T; ++r) { int b = 0; for (int i = 0; i < cells; ++i) b += m0[(size_t) r * (size_t) cells + i] != mask[(size_t) r * (size_t) cells + i]; bad += b; rowbad += b != 0; if (b && r < 2) for (int i = 0, z = 0; i < cells && z < 4; ++i) if (m0[(size_t) r * (size_t) cells + i] != mask[(size_t) r * (size_t) cells + i]) { fprintf(stderr, "    row %d cell %d: want %g, is %g\n", r, i, m0[(size_t) r * (size_t) cells + i], mask[(size_t) r * (size_t) cells + i]); ++z; } }
    int pb = 0, sb = 0, np = 0, first = -1; for (int s = 0; s < L; ++s) { const place * P = &c->pl[u][l][s]; if (P->pool < 0) continue; ++np; const uint8_t * src = c->s[P->pool / SEGP]->co[l] + (size_t) (P->pool % SEGP) * Q4C_PB; 
        const int G8 = s >> 3, G = G8 & 127, rr = s & 7; const size_t part = (size_t) (G8 >> 7) * 1048576, t = (size_t) G >> 3, g = (size_t) G & 7; int b = 0; static const size_t KK[2][2] = { { 13652032, 14176320 }, { 0, 4194304 } }, VV[2][2] = { { 14700608, 15224896 }, { 524288, 4718592 } }; const size_t * KB = KK[u], * VB = VV[u]; for (int h = 0; h < 2; ++h) { for (size_t q = 0; q < 8; ++q) for (size_t v = 0; v < 16; ++v) b += memcmp(live + part + KB[h] + ((g * 8 + q) * 16 + t) * 512 + v * 32 + (size_t) rr * 4, src + 512 * h + (q * 16 + v) * 4, 4) != 0; for (size_t q = 0; q < 16; ++q) b += memcmp(live + part + VB[h] + ((size_t) G * 16 + q) * 256 + 32 * (size_t) rr, src + 1024 + 512 * h + 32 * q, 32) != 0; }
        const float * sc = (const float *) c->s[P->pool / SEGP]->sc[l] + 16 * (P->pool % SEGP); int e = 0; for (int q = 0; q < 4; ++q) e += ks[4 * s + q] != sc[4 * q] || vs[4 * s + q] != sc[4 * q + 1] || ks[cells + 4 * s + q] != sc[4 * q + 2] || vs[cells + 4 * s + q] != sc[4 * q + 3]; pb += b != 0; sb += e != 0; if ((b || e) && first < 0) first = s; }
    if (bad || pb || sb) fprintf(stderr, "shadow, layer %d, %d words: mask cells wrong %d in %d rows | of %d pools: codes wrong %d, scales wrong %d, first at place %d (pool %d)\n", l, n, bad, rowbad, np, pb, sb, first, first < 0 ? -1 : c->pl[u][l][first].pool); }
void q4c_sync_kvadd(const q4ctx * c, int l, void * kvadd_in_host) {
    uint8_t * base = (uint8_t *) kvadd_in_host;
    memcpy(base + Q4KVA_RAW_OFF + (size_t) l * 4 * ID * 4, c->raw[l], 4 * ID * 4);
    c->o.clean(c->o.be, base + Q4KVA_RAW_OFF + (size_t) l * 4 * ID * 4, 4 * ID * 4);
    uint8_t * cp = base + Q4KVA_POOL_OFF + (size_t) l * Q4C_PB;
    float   * cs = (float *) (base + Q4KVA_SC_OFF + (size_t) l * 64);
    const int w = c->words[l];
    if (w > 0 && (w & 3) != 0) {
        const int p = w - 1, pw = p % SEGW;
        const seg * sg = c->s[p / SEGW];
        memcpy(cp, sg->co[l] + (size_t) (pw / 4) * Q4C_PB, Q4C_PB);
        memcpy(cs, (const float *) sg->sc[l] + 4 * (pw & ~3), 64);
    } else {
        memset(cp, 0x88, Q4C_PB);
        for (int i = 0; i < 16; ++i) cs[i] = (i & 1) ? 0.0f : 1.0f;
    }
    c->o.clean(c->o.be, cp, Q4C_PB);
    c->o.clean(c->o.be, cs, 64);
}
void q4c_put_npu(q4ctx * c, int l, int first, int n, const void * lay_out, const float * raw_ik) {
    const double t0 = now();
    if (first != c->words[l] || first + n > Q4C_MAX) { fprintf(stderr, "q4ctx: layer %d has %d words, %d more come from %d on\n", l, c->words[l], n, first); abort(); }
    const q4kvadd_lay_out * lo = (const q4kvadd_lay_out *) lay_out;
    for (uint32_t s = 0; s < lo->n_pools; ++s) {
        const int pool = (int) lo->pool_id[s];
        const int seg_i = pool / SEGP, pw = (pool % SEGP) * 4;
        seg * sg = mine(c, seg_i); uint8_t * kc = sg->co[l] + (size_t) (pw / 4) * Q4C_PB; float * ks = (float *) sg->sc[l] + 4 * pw;
        memcpy(kc, lo->pool[s], Q4C_PB); memcpy(ks, lo->sc[s], 64);
        if (sg->at) { c->o.clean(c->o.be, kc, Q4C_PB); c->o.clean(c->o.be, ks, 64); }
    }
    for (int t = 0; t < n; ++t) {
        const int p = first + t, w = p % SEGW, r = p & 3;
        uint8_t * m = small(mine(c, p / SEGW), l);
        m[O_HOLE + w] = lo->hole[t];
        if (lo->hole[t]) { ++c->holes[l]; memset(c->raw[l][r], 0, ID * 4); }
        else memcpy(c->raw[l][r], raw_ik + (size_t) r * ID, ID * 4);
        if (c->ac_on && c->ac_kv[l] && p / 4 < c->ac_maxp) {
            uint8_t * kh = c->ac_kv[l] + atc_kv_holes_off(c->ac_maxp) + p;
            *kh = lo->hole[t]; c->o.clean(c->o.be, kh, 1);
            if (c->ac_ctrl[l]) { memcpy(c->ac_ctrl[l]->raw_ik[r], c->raw[l][r], ID * 4); c->o.clean(c->o.be, c->ac_ctrl[l]->raw_ik[r], ID * 4); }
        }
    }
    if (lo->has_key) {
        const int pool = (int) lo->key_pool;
        uint8_t * m = small(mine(c, pool / SEGP), l);
        key_in(m, pool % SEGP, lo->key_q, lo->key_s);
        if (c->ac_on && c->ac_wk[l] && pool < c->ac_maxp) {
            ac_pack_wk(c, l, pool, lo->key_q, lo->key_s, 1);
            if (pool + 1 > c->ac_valid[l]) c->ac_valid[l] = pool + 1;
        }
#ifdef Q4_HAS_NPOOL
        if (c->npool) { q4npool_put_key((q4npool *) c->npool, l, pool, lo->key_q, lo->key_s); if (pool + 1 > c->np_valid[l]) c->np_valid[l] = pool + 1; }
#endif
    }
    c->words[l] = first + n;
    c->st[l].add_ms += now() - t0;
}

void q4c_took(q4ctx * c, int l, int first, int n, const float * ikr) { const double t0 = now(); if (first != c->words[l] || first + n > Q4C_MAX || !c->ac_kv[l] || (first + n + 3) / 4 > c->ac_maxp) { fprintf(stderr, "q4ctx: layer %d has %d words, %d more come from %d on\n", l, c->words[l], n, first); abort(); } const int a = first / 4, b = (first + n + 3) / 4; const uint8_t * kc = c->ac_kv[l] + atc_kv_codes_off(c->ac_maxp), * ks = c->ac_kv[l] + atc_kv_scales_off(c->ac_maxp), * kh = c->ac_kv[l] + atc_kv_holes_off(c->ac_maxp);
    c->ac_fresh(c->o.be, kc + (size_t) a * Q4C_PB, (size_t) (b - a) * Q4C_PB); c->ac_fresh(c->o.be, ks + (size_t) a * 64, (size_t) (b - a) * 64); c->ac_fresh(c->o.be, kh + first, (size_t) n); for (int i = first / SEGW; i * SEGW < first + n; ++i) if (!c->s[i] || c->s[i]->ref != 1 || c->s[i]->at != c) { fprintf(stderr, "q4ctx: no room was made for words %d to %d\n", first, first + n); abort(); } for (int p = first; p < first + n; ++p) small(c->s[p / SEGW], l)[O_HOLE + p % SEGW] = 0;
    for (int t = n > 4 ? n - 4 : 0; t < n; ++t) { const int r = (first + t) % 4; memcpy(c->raw[l][r], ikr + (size_t) t * ID, ID * 4); if (c->ac_ctrl[l]) { memcpy(c->ac_ctrl[l]->raw_ik[r], c->raw[l][r], ID * 4); c->o.clean(c->o.be, c->ac_ctrl[l]->raw_ik[r], ID * 4); } } c->words[l] = first + n; c->st[l].add_ms += now() - t0; }

void q4c_key_exact(q4ctx * c, int l, int pool, const float raw[4][128], int8_t * q, float * s) { float r[4][ID]; memcpy(r, raw, sizeof r); pooled(c, l, r, pool, q, s); ac_pack_wk(c, l, pool, q, *s, 1); }
