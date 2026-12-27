/* q4npool.c : G6 NPU INT8xINT8 MXU live-weight pool scoring + RV64/NEON top-512 selection. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "q4npool.h"
#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_LAYERS = 12, CTRL_OFF_2 = 0x1000, CTRL_OFF_16 = 0x8000 };

typedef struct {
    int32_t n_chunks;
    int32_t p1_stride;
    int32_t score_off;
    int32_t score_stride;
    int32_t mode;
    int32_t T;
    int32_t K;
    int32_t chunk_pools;
    int32_t np[16];
} npool_ctrl;

struct q4npool {
    g6_dev *dev;
    int layers;
    int max_chunks;
    int enable_prefill;
    float gk[MAX_LAYERS][Q4NP_ID];
    float gq[MAX_LAYERS][Q4NP_ID];
    double inv[32];
    g6_prog *p2, *p16;
    g6_buf *w2[MAX_LAYERS];
    g6_buf *w16[MAX_LAYERS];
    void   *g2[MAX_LAYERS];
    void   *g16[MAX_LAYERS];
    g6_buf *in2,  *out2;
    g6_buf *in16, *out16;
};

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static inline void cvac(const void *p, size_t n) {
    for (uintptr_t a = (uintptr_t)p & ~63ul; a < (uintptr_t)p + n; a += 64)
        __asm__ volatile("dc cvac, %0" : : "r"(a));
    __asm__ volatile("dsb ish");
}

static inline void civac(const void *p, size_t n) {
    __asm__ volatile("dsb ish");
    for (uintptr_t a = (uintptr_t)p & ~63ul; a < (uintptr_t)p + n; a += 64)
        __asm__ volatile("dc civac, %0" : : "r"(a));
    __asm__ volatile("dsb ish");
}

static void norm_id(float *x, const float *g) {
    double e = 0;
    for (int i = 0; i < Q4NP_ID; ++i) e += (double)x[i] * x[i];
    const float k = 1.0f / sqrtf((float)(e / Q4NP_ID) + 1e-6f);
    for (int i = 0; i < Q4NP_ID; ++i) x[i] *= k * g[i];
}

static void turn_id(const double inv[32], float *x, int pos) {
    for (int i = 0; i < 32; ++i) {
        double s, c;
        sincos(pos * inv[i], &s, &c);
        const float a = x[i], b = x[i + 32], co = (float)c, si = (float)s;
        x[i]      = a * co - b * si;
        x[i + 32] = a * si + b * co;
    }
}

static float quant_eight(const float *x, int8_t *q) {
    float m = 1e-12f;
    for (int i = 0; i < Q4NP_ID; ++i) {
        float a = fabsf(x[i]);
        if (a > m) m = a;
    }
    const float k = 127.0f / m;
    for (int i = 0; i < Q4NP_ID; ++i) q[i] = (int8_t)lrintf(x[i] * k);
    return m / 127.0f;
}

/* ---- NEON fast top-K selector (used only in mode=2 hybrid; exact match to RV64 tie-break) ---- */
typedef struct { uint32_t u; uint16_t i; } ncand;
static int by_ncand(const void *a, const void *b) {
    const ncand *x = a, *y = b;
    return x->u != y->u ? (x->u > y->u ? -1 : 1) : ((int)x->i - (int)y->i);
}
static void neon_top_k(const float *s0, const float *s1, int np, int K, uint16_t *out) {
    if (np <= K) { for (int j = 0; j < np; ++j) out[j] = (uint16_t)j; return; }
    static _Thread_local uint16_t hist[2048];
    static _Thread_local ncand cd[Q4NP_MAX_POOLS];
    static _Thread_local uint64_t bits[512];
    memset(hist, 0, sizeof hist);
    memset(bits, 0, sizeof bits);

    const int n0 = np < Q4NP_CHUNK ? np : Q4NP_CHUNK;
    const int n1 = np > Q4NP_CHUNK ? np - Q4NP_CHUNK : 0;

    /* Sample every 16th score */
    for (int j = 0; j < n0; j += 16) {
        uint32_t u; memcpy(&u, s0 + j, 4); if ((int32_t)u < 0) u = 0;
        ++hist[u >> 20];
    }
    for (int j = 0; j < n1; j += 16) {
        uint32_t u; memcpy(&u, s1 + j, 4); if ((int32_t)u < 0) u = 0;
        ++hist[u >> 20];
    }
    int want = ((K + 128) >> 4) + 16, b_est = 2047, cum = 0;
    for (; b_est > 0; --b_est) { cum += hist[b_est]; if (cum >= want) break; }
    if (b_est > 0) --b_est;
    uint32_t u_est = (uint32_t)b_est << 20;

    int nc = 0;
    for (int pass = 0; pass < 2; ++pass) {
        nc = 0;
        const int32x4_t vc = vdupq_n_s32((int32_t)u_est);
        for (int seg = 0; seg < 2; ++seg) {
            const float *sp = seg == 0 ? s0 : s1;
            const int cnt = seg == 0 ? n0 : n1;
            const int base = seg * Q4NP_CHUNK;
            int j = 0;
            for (; j + 8 <= cnt; j += 8) {
                int32x4_t a = vld1q_s32((const int32_t *)(sp + j));
                int32x4_t b = vld1q_s32((const int32_t *)(sp + j + 4));
                uint32x4_t m0 = vcgeq_s32(a, vc), m1 = vcgeq_s32(b, vc);
                uint64_t z = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcombine_u16(vmovn_u32(m0), vmovn_u32(m1)))), 0);
                while (z) {
                    int r = __builtin_ctzll(z) >> 3;
                    z &= ~(0xFFull << (r << 3));
                    uint32_t u; memcpy(&u, sp + j + r, 4);
                    if ((int32_t)u < 0) u = 0;
                    cd[nc].u = u; cd[nc++].i = (uint16_t)(base + j + r);
                }
            }
            for (; j < cnt; ++j) {
                uint32_t u; memcpy(&u, sp + j, 4);
                if ((int32_t)u < 0) u = 0;
                if (u >= u_est) { cd[nc].u = u; cd[nc++].i = (uint16_t)(base + j); }
            }
        }
        if (nc >= K || u_est == 0) break;
        u_est = 0;
    }
    qsort(cd, (size_t)nc, sizeof *cd, by_ncand);
    for (int i = 0; i < K && i < nc; ++i) bits[cd[i].i >> 6] |= 1ull << (cd[i].i & 63);
    int nw = (np + 63) >> 6, k_out = 0;
    for (int w = 0; w < nw && k_out < K; ++w) {
        uint64_t v = bits[w];
        while (v && k_out < K) {
            int b = __builtin_ctzll(v); v &= v - 1;
            out[k_out++] = (uint16_t)((w << 6) | b);
        }
    }
}

q4npool *q4npool_open(const q4npool_opts *o, char *err, size_t errn) {
    if (!o || !o->dev || o->layers < 1 || o->layers > MAX_LAYERS) {
        if (err) snprintf(err, errn, "q4npool: bad opts");
        return NULL;
    }
    int chunks = (o->max_pools + Q4NP_CHUNK - 1) / Q4NP_CHUNK;
    if (chunks < 1) chunks = 1;
    if (chunks > Q4NP_MAX_CHUNKS) chunks = Q4NP_MAX_CHUNKS;

    q4npool *np = calloc(1, sizeof *np);
    if (!np) return NULL;
    np->dev = o->dev;
    np->layers = o->layers;
    np->max_chunks = chunks;
    np->enable_prefill = o->enable_prefill != 0;
    for (int i = 0; i < 32; ++i) np->inv[i] = pow(1e7, -2.0 * i / 64.0);
    for (int l = 0; l < o->layers; ++l) {
        if (o->knorm && o->knorm[l]) memcpy(np->gk[l], o->knorm[l], sizeof np->gk[l]);
        else for (int i = 0; i < Q4NP_ID; ++i) np->gk[l][i] = 1.0f;
        if (o->qnorm && o->qnorm[l]) memcpy(np->gq[l], o->qnorm[l], sizeof np->gq[l]);
        else for (int i = 0; i < Q4NP_ID; ++i) np->gq[l][i] = 1.0f;
    }

    char path[512];
    snprintf(path, sizeof path, "%s/sp_pscore2_16k_qi8_loop", o->prog_dir);
    np->p2 = g6_load(o->dev, path);
    if (!np->p2) { if (err) snprintf(err, errn, "q4npool: load %s failed", path); q4npool_close(np); return NULL; }
    if (np->enable_prefill) {
        snprintf(path, sizeof path, "%s/sp_pscore16_16k_qi8_loop", o->prog_dir);
        np->p16 = g6_load(o->dev, path);
        if (!np->p16) { if (err) snprintf(err, errn, "q4npool: load %s failed", path); q4npool_close(np); return NULL; }
    }

    for (int l = 0; l < o->layers; ++l) {
        np->w2[l] = g6_alloc(o->dev, (size_t)chunks * Q4NP_P1_STRIDE_2);
        if (!np->w2[l]) { if (err) snprintf(err, errn, "q4npool: alloc w2 L%d failed", l); q4npool_close(np); return NULL; }
        if (np->enable_prefill) {
            np->w16[l] = g6_alloc(o->dev, (size_t)chunks * Q4NP_P1_STRIDE_16);
            if (!np->w16[l]) { if (err) snprintf(err, errn, "q4npool: alloc w16 L%d failed", l); q4npool_close(np); return NULL; }
        }
        q4npool_reset(np, l);
        np->g2[l] = g6_bind_buf(o->dev, np->p2, np->w2[l]);
        if (!np->g2[l]) { if (err) snprintf(err, errn, "q4npool: bind g2 L%d failed", l); q4npool_close(np); return NULL; }
        if (np->enable_prefill) {
            np->g16[l] = g6_bind_buf(o->dev, np->p16, np->w16[l]);
            if (!np->g16[l]) { if (err) snprintf(err, errn, "q4npool: bind g16 L%d failed", l); q4npool_close(np); return NULL; }
        }
    }

    const size_t sstride2  = (size_t)2  * Q4NP_CHUNK * 4;
    const size_t sstride16 = (size_t)16 * Q4NP_CHUNK * 4;
    np->in2  = g6_alloc(o->dev, CTRL_OFF_2 + 4096);
    np->out2 = g6_alloc(o->dev, Q4NP_SCORE_OFF + (size_t)chunks * sstride2);
    if (!np->in2 || !np->out2) { if (err) snprintf(err, errn, "q4npool: alloc io2 failed"); q4npool_close(np); return NULL; }
    memset(np->in2->host, 0, np->in2->size);   g6_flush(np->in2);
    memset(np->out2->host, 0, np->out2->size); g6_flush(np->out2);
    if (np->enable_prefill) {
        np->in16  = g6_alloc(o->dev, CTRL_OFF_16 + 4096);
        np->out16 = g6_alloc(o->dev, Q4NP_SCORE_OFF + (size_t)chunks * sstride16);
        if (!np->in16 || !np->out16) { if (err) snprintf(err, errn, "q4npool: alloc io16 failed"); q4npool_close(np); return NULL; }
        memset(np->in16->host, 0, np->in16->size);   g6_flush(np->in16);
        memset(np->out16->host, 0, np->out16->size); g6_flush(np->out16);
    }
    return np;
}

void q4npool_close(q4npool *np) {
    if (!np) return;
    for (int l = 0; l < np->layers; ++l) {
        if (np->g2[l])  g6_unbind(np->dev, np->g2[l]);
        if (np->g16[l]) g6_unbind(np->dev, np->g16[l]);
        if (np->w2[l])  g6_buf_free(np->w2[l]);
        if (np->w16[l]) g6_buf_free(np->w16[l]);
    }
    if (np->in2)   g6_buf_free(np->in2);
    if (np->out2)  g6_buf_free(np->out2);
    if (np->in16)  g6_buf_free(np->in16);
    if (np->out16) g6_buf_free(np->out16);
    free(np);
}

void q4npool_reset(q4npool *np, int layer) {
    int a = layer < 0 ? 0 : layer, b = layer < 0 ? np->layers : layer + 1;
    for (int l = a; l < b; ++l) {
        if (np->w2[l])  { memset(np->w2[l]->host, 0, np->w2[l]->size);   g6_flush(np->w2[l]); }
        if (np->w16[l]) { memset(np->w16[l]->host, 0, np->w16[l]->size); g6_flush(np->w16[l]); }
    }
}

void q4npool_flush_layer(q4npool *np, int layer) {
    if (np->w2[layer])  g6_flush(np->w2[layer]);
    if (np->w16[layer]) g6_flush(np->w16[layer]);
}

/* Incremental live-weight writer for BOTH exact MXU hardware layouts:
 *   w2  (pscore2_16k_qi8):  g6_pack_i8(N=16384, K=128, C=64, U=32, sx=1/127)
 *   w16 (pscore16_16k_qi8): 512 blocks x 4,224 B (128 B f32 scales + 32 groups x 128 B) */
static void put_key_nolush(q4npool *np, int layer, int pool_id, const int8_t q_i8[Q4NP_ID], float scale, int do_flush) {
    const int ch = pool_id / Q4NP_CHUNK;
    const int n  = pool_id % Q4NP_CHUNK;
    const float sc = scale * (1.0f / 127.0f);

    /* 1. Write into w2 (U=32, nch=2, C=64) */
    {
        const int U = 32, nch = 2, C = 64;
        const size_t unit_b = (size_t)nch * 512 * (4 + C);   /* 69,632 B */
        const size_t chunk_b = (size_t)512 * (4 + C);        /* 34,816 B */
        const int b = n / 32, u = b % U, l = (b / U) * 32 + (n % 32);
        uint8_t *base = (uint8_t *)np->w2[layer]->host + (size_t)ch * Q4NP_P1_STRIDE_2 + (size_t)u * unit_b;
        for (int c = 0; c < nch; ++c) {
            uint8_t *cb = base + (size_t)c * chunk_b;
            memcpy(cb + (size_t)l * 4, &sc, 4);
            if (do_flush) cvac(cb + (size_t)l * 4, 4);
            uint8_t *w = cb + 512 * 4;
            const int8_t *qc = q_i8 + c * C;
            for (int g = 0; g < C / 4; ++g) {
                uint8_t *d = w + ((size_t)g * 512 + l) * 4;
                d[0] = (uint8_t)(qc[4 * g + 0] + 128);
                d[1] = (uint8_t)(qc[4 * g + 1] + 128);
                d[2] = (uint8_t)(qc[4 * g + 2] + 128);
                d[3] = (uint8_t)(qc[4 * g + 3] + 128);
                if (do_flush) cvac(d, 4);
            }
        }
    }

    /* 2. Write into w16 (512 blocks of 4,224 B: 32 scales + 32 groups x 32 rows x 4 B) */
    if (np->w16[layer]) {
        const int b = n / 32, r = n % 32;
        uint8_t *blk = (uint8_t *)np->w16[layer]->host + (size_t)ch * Q4NP_P1_STRIDE_16 + (size_t)b * 4224;
        memcpy(blk + (size_t)r * 4, &sc, 4);
        if (do_flush) cvac(blk + (size_t)r * 4, 4);
        uint8_t *w = blk + 128;
        for (int g = 0; g < 32; ++g) {
            uint8_t *d = w + (size_t)g * 128 + (size_t)r * 4;
            d[0] = (uint8_t)(q_i8[4 * g + 0] + 128);
            d[1] = (uint8_t)(q_i8[4 * g + 1] + 128);
            d[2] = (uint8_t)(q_i8[4 * g + 2] + 128);
            d[3] = (uint8_t)(q_i8[4 * g + 3] + 128);
            if (do_flush) cvac(d, 4);
        }
    }
}

void q4npool_put_key(q4npool *np, int layer, int pool_id, const int8_t q_i8[Q4NP_ID], float scale) {
    put_key_nolush(np, layer, pool_id, q_i8, scale, 1);
}

void q4npool_put_key_bulk(q4npool *np, int layer, int pool_id, const int8_t q_i8[Q4NP_ID], float scale) {
    put_key_nolush(np, layer, pool_id, q_i8, scale, 0);
}

void q4npool_put_raw(q4npool *np, int layer, int pool_id, const float raw4[4][Q4NP_ID]) {
    float x[Q4NP_ID];
    for (int i = 0; i < Q4NP_ID; ++i)
        x[i] = (raw4[0][i] + raw4[1][i] + raw4[2][i] + raw4[3][i]) * 0.25f;
    norm_id(x, np->gk[layer]);
    turn_id(np->inv, x, pool_id * 4);
    int8_t q[Q4NP_ID];
    float s = quant_eight(x, q);
    put_key_nolush(np, layer, pool_id, q, s, 1);
}

void q4npool_prep_queries(const q4npool *np, int layer, int first_pos, int n, const float *iq_raw, float *q_out) {
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < Q4NP_IH; ++h) {
            float *dst = q_out + ((size_t)t * Q4NP_IH + h) * Q4NP_ID;
            memcpy(dst, iq_raw + ((size_t)t * Q4NP_IH + h) * Q4NP_ID, Q4NP_ID * sizeof(float));
            norm_id(dst, np->gq[layer]);
            turn_id(np->inv, dst, first_pos + t);
        }
    }
}

int q4npool_choose(q4npool *np, int layer, int first_pos, int n, const float *iq_raw,
                   const int *np_per_tok, int k_best, int mode,
                   uint16_t *ids_out, int *n_out, double t_ms[4]) {
    const double t0 = now_ms();
    const int use16 = (n > 2);
    const int Tcap  = use16 ? 16 : 2;
    if (n < 1 || n > Tcap || (use16 && !np->enable_prefill)) return -1;

    int max_np = 0;
    for (int t = 0; t < n; ++t) if (np_per_tok[t] > max_np) max_np = np_per_tok[t];
    int n_chunks = (max_np + Q4NP_CHUNK - 1) / Q4NP_CHUNK;
    if (n_chunks < 1) n_chunks = 1;
    if (n_chunks > np->max_chunks) return -2;

    g6_buf *bin  = use16 ? np->in16  : np->in2;
    g6_buf *bout = use16 ? np->out16 : np->out2;
    void   *gr   = use16 ? np->g16[layer] : np->g2[layer];
    const size_t ctrl_off = use16 ? CTRL_OFF_16 : CTRL_OFF_2;
    const int32_t score_stride = Tcap * Q4NP_CHUNK * 4;
    const int32_t p1_stride    = use16 ? Q4NP_P1_STRIDE_16 : Q4NP_P1_STRIDE_2;
    const int K = k_best > Q4NP_BEST ? Q4NP_BEST : k_best;

    float *qbuf = (float *)bin->host;
    q4npool_prep_queries(np, layer, first_pos, n, iq_raw, qbuf);
    if (n < Tcap) memset(qbuf + (size_t)n * Q4NP_IH * Q4NP_ID, 0, (size_t)(Tcap - n) * Q4NP_IH * Q4NP_ID * 4);

    npool_ctrl *ctrl = (npool_ctrl *)((uint8_t *)bin->host + ctrl_off);
    memset(ctrl, 0, sizeof *ctrl);
    ctrl->n_chunks     = n_chunks;
    ctrl->p1_stride    = p1_stride;
    ctrl->score_off    = Q4NP_SCORE_OFF;
    ctrl->score_stride = score_stride;
    ctrl->mode         = (mode == 1) ? 1 : 0;   /* mode 2 runs MXU on NPU (0) then NEON top-K on CPU */
    ctrl->T            = n;
    ctrl->K            = K;
    ctrl->chunk_pools  = Q4NP_CHUNK;
    for (int t = 0; t < n; ++t) ctrl->np[t] = np_per_tok[t];

    cvac(bin->host, ctrl_off + sizeof *ctrl);
    const double t_prep = now_ms() - t0;

    void *req = g6_submit(np->dev, gr, &bin, 1, &bout, 1);
    if (!req) return -3;
    double tm[3] = {0};
    int rc = g6_wait_timing(req, tm);
    if (rc) return rc;

    const double t_post0 = now_ms();
    if (mode == 1) {
        civac(bout->host, (size_t)n * 1024);
        civac((uint8_t *)bout->host + 0x4000, 64);
        if (ids_out) memcpy(ids_out, bout->host, (size_t)n * Q4NP_BEST * sizeof(uint16_t));
        if (n_out)   memcpy(n_out, (uint8_t *)bout->host + 0x4000, (size_t)n * sizeof(int32_t));
    } else {
        civac((uint8_t *)bout->host + Q4NP_SCORE_OFF, (size_t)n_chunks * (size_t)score_stride);
        if (mode == 2 && ids_out) {
            const float *base = (const float *)((const uint8_t *)bout->host + Q4NP_SCORE_OFF);
            const int ssf = score_stride / 4;
            for (int t = 0; t < n; ++t) {
                const float *s0 = base + t * Q4NP_CHUNK;
                const float *s1 = n_chunks > 1 ? base + ssf + t * Q4NP_CHUNK : NULL;
                neon_top_k(s0, s1, np_per_tok[t], K, ids_out + (size_t)t * Q4NP_BEST);
                if (n_out) n_out[t] = np_per_tok[t] < K ? np_per_tok[t] : K;
            }
        }
    }
    const double t_post = now_ms() - t_post0;

    if (t_ms) {
        t_ms[0] = now_ms() - t0;
        t_ms[1] = tm[1];
        t_ms[2] = tm[2];
        t_ms[3] = t_prep + t_post;
    }
    return 0;
}

const float *q4npool_last_scores(const q4npool *np, int use16, int *score_stride_floats) {
    g6_buf *bout = use16 ? np->out16 : np->out2;
    if (score_stride_floats) *score_stride_floats = (use16 ? 16 : 2) * Q4NP_CHUNK;
    return (const float *)((const uint8_t *)bout->host + Q4NP_SCORE_OFF);
}
