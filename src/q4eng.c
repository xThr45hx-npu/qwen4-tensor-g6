/* q4eng.c: see q4eng.h */
#include "q4eng.h"
#include <math.h>
#include <stdio.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "q4eng_i.h"
#include "q4fl.h"
#include "q4w.h"
#include "q4rows.h"
#include "q4npu_ops.h"
#include "at_chain_abi.h"
#include "dn_ex_abi.h"
#include "dnex3_abi.h"
#ifdef Q4_HAS_NPOOL
#include "q4npool.h"
#endif
#define send q4i_send
#define fail q4i_fail
#define done q4i_done
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
#define MAXSZ(a, b) ((size_t)(a) > (size_t)(b) ? (size_t)(a) : (size_t)(b))
void q4i_fill_rope_tab(float * tab) {
    double inv[32];
    for (int i = 0; i < 32; ++i) inv[i] = pow(1e7, -2.0 * i / 64.0);
    for (int hi = 0; hi < Q4OP_ROPE_HI; ++hi) {
        float * p = tab + (size_t) hi * 128;
        for (int i = 0; i < 32; ++i) {
            const double th = (double) (hi * Q4OP_ROPE_LO) * inv[i];
            const double c = cos(th), s = sin(th);
            const float cf = (float) c, sf = (float) s;
            p[i] = cf; p[32 + i] = (float) (c - (double) cf);
            p[64 + i] = sf; p[96 + i] = (float) (s - (double) sf);
        }
    }
    for (int lo = 0; lo < Q4OP_ROPE_LO; ++lo) {
        float * p = tab + (size_t) (Q4OP_ROPE_HI + lo) * 128;
        for (int i = 0; i < 32; ++i) {
            const double th = (double) lo * inv[i];
            const double c = cos(th), s = sin(th);
            const float cf = (float) c, sf = (float) s;
            p[i] = cf; p[32 + i] = (float) (c - (double) cf);
            p[64 + i] = sf; p[96 + i] = (float) (s - (double) sf);
        }
    }
}
#define AL(n) ({ q4buf * z_ = b->alloc(b, (n)); if (!z_) { snprintf(err, errn, "no memory (%zu bytes)", (size_t) (n)); return NULL; } z_; })
#define VW(p, o, n) ({ q4buf * z_ = b->view(b, (p), (o), (n)); if (!z_) { snprintf(err, errn, "no window into a buffer"); return NULL; } z_; })
static void c_put(void * a, int l, int big, const int * p, const uint8_t * const * s, int n) { q4eng * e = a; e->b->places(e->b, l == 10 ? MTP : 4 * l + 3, big, p, s, n); } static void c_clean(void * a, const void * p, size_t n) { q4eng * e = a; e->b->clean(e->b, p, n); } static void c_fresh(void * a, const void * p, size_t n) { q4eng * e = a; e->b->fresh(e->b, p, n); }
/* the cache of the attention layers (q4ctx.h) and the buffers between their two programs */
static int long_open(q4eng * e, char * err, size_t errn) { q4be * b = e->b; static float N[2][11][128]; const float * k[11], * q[11]; float * ks[11] = { 0 }, * vs[11] = { 0 }, * ks2[11] = { 0 }, * vs2[11] = { 0 }; int any = 0; for (int i = 0; i < 11; ++i) { const int l = i == 10 ? MTP : 4 * i + 3; k[i] = N[0][i]; q[i] = N[1][i]; if (!e->a[l].ks) continue; any = 1; ks[i] = (float *) e->a[l].ks->host; vs[i] = (float *) e->a[l].vs->host; if (e->o.blocks && l != MTP) { e->a[l].ks2 = b->alloc(b, 4 * CELLS16 * 4); /* both scales in one piece: sp_group writes them */ e->a[l].vs2 = e->a[l].ks2 ? b->view(b, e->a[l].ks2, 2 * CELLS16 * 4, 2 * CELLS16 * 4) : NULL; if (!e->a[l].ks2 || !e->a[l].vs2) { snprintf(err, errn, "no memory"); return 1; } ks2[i] = (float *) e->a[l].ks2->host; vs2[i] = (float *) e->a[l].vs2->host; } if (!e->o.weights) { snprintf(err, errn, "the engine needs the folder of the export"); return 1; } char part[8]; snprintf(part, sizeof part, "L%02d", l); q4wf f; if (q4w_open(&f, e->o.weights, part, err, errn)) return 1; memcpy(N[0][i], q4w_need(&f, "indexer.k_norm", "f32", 128), 512); memcpy(N[1][i], q4w_need(&f, "indexer.q_norm", "f32", 128), 512); q4w_close(&f); } if (!any) return 0;
    const q4c_opts co = { 11, k, q, e->o.threads ? e->o.threads : 4, c_put, c_clean, e, ks, vs, e->o.blocks != 0, ks2, vs2 }; if (!(e->cx = q4c_open(&co, err, errn))) return 1;
    if (e->kvadd_in) {
        for (int i = 0; i < 11; ++i) {
            memcpy(e->kvadd_in->host + Q4KVA_GK_OFF + (size_t) i * 128 * 4, k[i], 128 * 4);
            e->kvadd_pos[i] = -1;
        }
        b->clean(b, e->kvadd_in->host + Q4KVA_GK_OFF, 11 * 128 * 4);
    }
    if (b->has_atchain && b->p1_host) {
        int maxp = getenv("QWEN_ATCHAIN_MAX") ? (atoi(getenv("QWEN_ATCHAIN_MAX")) + 255) / 256 * 256 /* whole pieces of 1,024 words, never less than asked for */ : 16384; if (maxp > ATC_MAX_POOLS) maxp = ATC_MAX_POOLS; if (maxp < 256) maxp = 256;
        void * p1h[11] = { 0 }, * cth[11] = { 0 }, * kvh[11] = { 0 };
        const size_t kv_sz = atc_kv_total_bytes(maxp);
        for (int i = 0; i < 11; ++i) {
            const int l = i == 10 ? MTP : 4 * i + 3;
            if (!e->a[l].ks) continue;
            e->a[l].ctrl  = b->alloc(b, sizeof(at_chain_ctrl));
            e->a[l].kv    = b->alloc(b, kv_sz);
            if (!e->a[l].ctrl || !e->a[l].kv) { snprintf(err, errn, "no memory for atchain L%d", l); return 1; }
            e->a[l].ex_wt = b->view(b, e->a[l].ctrl, ATC_EX_WT_OFF, 256);
            e->a[l].ex_Y  = b->view(b, e->a[l].ctrl, ATC_EX_Y_OFF,  YBYTES);
            e->a[l].ex_YE = b->view(b, e->a[l].ctrl, ATC_EX_Y_OFF,  16 * ROWB);
            if (!e->a[l].ex_wt || !e->a[l].ex_Y || !e->a[l].ex_YE) { snprintf(err, errn, "no view for atex L%d", l); return 1; }
            at_chain_ctrl * ct = (at_chain_ctrl *) e->a[l].ctrl->host;
            ct->ex.enable = 0; ct->ex.h256_off = b->h256_off;
            b->clean(b, &ct->ex.words, 64);
            q4x_table2(e->x, l, ct->ex.tab);
            p1h[i] = b->p1_host(b, l);
            cth[i] = e->a[l].ctrl->host;
            kvh[i] = e->a[l].kv->host;
        }
        q4c_set_atchain(e->cx, maxp, p1h, cth, kvh, c_fresh);
        e->atchain_max_pools = maxp;
        fprintf(stderr, "[atchain] enabled single-submit NPU attention: max_pools=%d (kv=%.1f MB x layers)\n", maxp, kv_sz / 1048576.0);
    }
#ifdef Q4_HAS_NPOOL
    if (!e->atchain_max_pools && b->npu_dev) {
        const char * env_np = getenv("QWEN_NPOOL");
        const int mode = (env_np && *env_np) ? atoi(env_np) : 1; /* default ON (1 = 100% NPU MXU+RV64) */
        if (mode > 0) {
            const char * pdir = getenv("NPOOL_PROGS");
            if (!pdir || !*pdir) pdir = "model/npool";
            const int maxp = getenv("QWEN_NPOOL_MAX") ? atoi(getenv("QWEN_NPOOL_MAX")) : 32768;
            const q4npool_opts po = { (g6_dev *) b->npu_dev, pdir, 11, maxp, 0, k, q };
            q4npool * np = q4npool_open(&po, err, errn);
            if (!np) return 1;
            q4c_set_npool(e->cx, np, mode);
            fprintf(stderr, "[q4npool] enabled mode=%d max_pools=%d progs=%s\n", mode, maxp, pdir);
        }
    }
#endif
    struct { q4buf ** p; size_t n; } A[] = { { &e->sb.in[0], 65536 }, { &e->sb.in[1], 32 }, { &e->sb.in[2], 32768 }, { &e->sb.in[3], 32768 }, { &e->sb.iq, 4096 }, { &e->lmask, 2 * CELLS * 4 }, { &e->lom, 16 }, { &e->xo[0], 2 * NX * 4 }, { &e->xo[1], ROWB }, { &e->xo[2], 4 * ROWB }, { &e->xo[3], 32 }, { &e->xo[4], ROWB } };
    for (size_t i = 0; i < sizeof A / sizeof *A; ++i) if (!(*A[i].p = b->alloc(b, A[i].n))) { snprintf(err, errn, "no memory (%zu bytes)", A[i].n); return 1; } return 0; }
q4eng * q4e_open(const q4e_opts * o, q4be * b, q4x * x, char * err, size_t errn) { q4eng * e = calloc(1, sizeof *e); e->o = *o; e->b = b; e->x = x; e->early = 0; /* measured 12-25: 1 ms per word less, 6 ms more CPU time */
    { const char * de = getenv("QWEN_DNEX_EARLY"); e->dnex_early = (de && *de) ? atoi(de) : 0; /* 0 = sleep until the NPU is done (sp_dnex3 stops by itself when an expert is missing): 2.9 ms CPU a word; 3 = short naps, looks early: 3.6 ms, 3 % faster; 1 = busy loop (12-29) */ }
    for (int i = 0; i < 4; ++i) { e->R[i] = AL(65536); e->B[i] = AL(32); e->Hs[i] = AL(ROWB); e->Wt[i] = AL(256); e->Y[i] = AL(YBYTES); e->YE[i] = VW(e->Y[i], 0, 16 * ROWB); e->YWt[i] = VW(e->Y[i], 0x40000, 256); }
    e->zR = AL(65536); e->zB = AL(32); e->zE = AL(16 * ROWB); e->zW = AL(128); e->zH = AL(ROWB);
    if (!b->has_dnex3) {
        e->zS = AL((size_t) SV * b->sbytes); e->one = AL(16384); e->zU = AL(32768); e->zK = AL(16384);
        for (int i = 0; i < 4096; ++i) ((float *) e->one->host)[i] = 1;
        b->clean(b, e->one->host, 16384);
    }
    e->mask = AL(MAXSZ(16384, b->has_prep ? b->op_min_in1 : 0));
    if (b->has_prep) {
        e->prep_in  = AL(MAXSZ(Q4PREP_IN_BYTES,  b->op_min_in0));
        e->prep_out = AL(MAXSZ(Q4PREP_OUT_BYTES, b->op_min_out));
        q4i_fill_rope_tab((float *) (e->prep_in->host + Q4PREP_TAB_OFF));
        b->clean(b, e->prep_in->host + Q4PREP_TAB_OFF, Q4OP_ROPE_B);
        e->emb = VW(e->prep_out, Q4PREP_OUT_EMB, 65536);
        e->cs  = VW(e->prep_out, Q4PREP_OUT_CS,  512);
        e->inj = VW(e->prep_out, Q4PREP_OUT_INJ, ROWB);
    } else {
        e->cs = AL(512); e->emb = AL(65536); e->inj = AL(ROWB);
    }
    if (b->has_kvadd) {
        e->kvadd_in  = AL(MAXSZ(Q4KVA_IN_BYTES,      b->op_min_in0));
        e->kvadd_out = AL(MAXSZ(sizeof(q4kvadd_out), b->op_min_out));
        q4i_fill_rope_tab((float *) (e->kvadd_in->host + Q4KVA_TAB_OFF));
        b->clean(b, e->kvadd_in->host + Q4KVA_TAB_OFF, Q4OP_ROPE_B);
    }
    e->feed = AL(65536);
    if (b->has_dnex3) {
        const size_t s_sz = (size_t) SV * (size_t) b->sbytes;
        const size_t h_sz = (size_t) HR * (size_t) HRB;
        const size_t lay_sz = 2u * (s_sz + 32768u + 65536u + 16384u) + h_sz;
        const size_t hdr_sz = s_sz + 16384u + 32768u + 16384u;
        e->dn3_state = AL(hdr_sz + 30u * lay_sz);
        uint32_t off = 0u;
        e->dn3_zS_off  = off; e->zS  = VW(e->dn3_state, off, s_sz);   off += (uint32_t) s_sz;
        e->dn3_one_off = off; e->one = VW(e->dn3_state, off, 16384u); off += 16384u;
        e->dn3_zU_off  = off; e->zU  = VW(e->dn3_state, off, 32768u); off += 32768u;
        e->dn3_zK_off  = off; e->zK  = VW(e->dn3_state, off, 16384u); off += 16384u;
        for (int i = 0; i < 4096; ++i) ((float *) e->one->host)[i] = 1.0f;
        b->clean(b, e->one->host, 16384u);
        for (int l = 0; l < NL; ++l) {
            if (IS_AT(l)) continue;
            for (int i = 0; i < 2; ++i) {
                e->dn3_off_S[l][i]  = off; off += (uint32_t) s_sz;
                e->dn3_off_Do[l][i] = off; off += 32768u;
                e->dn3_off_Uo[l][i] = off; off += 65536u;
                e->dn3_off_k[l][i]  = off; off += 16384u;
            }
            e->dn3_off_H[l] = off; off += (uint32_t) h_sz;
        }
        e->dn3_work = AL(DNEX3_WORK_BYTES);
        e->dn3_meta = AL(4096);
        e->dn3_dum_in = AL(1048576);
        static const size_t DN3_OSZ[11] = { 4096, 16384, 65536, 32, 16384, 1048576, 32768, 65536, 16384, 65536, YBYTES };
        for (int i = 0; i < 11; ++i) e->dn3_dum_out[i] = (i == 0 || i == 2 || i == 5) ? NULL : AL(DN3_OSZ[i]);
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            e->dn3_ctrl[b_idx] = AL(sizeof(dnex3_ctrl_t));
            dnex3_ctrl_t * ct = (dnex3_ctrl_t *) e->dn3_ctrl[b_idx]->host;
            ct->h256_off = b->h256_off;
            for (int g = 0; g < 3; ++g) for (int k = 0; k < 256; ++k) ct->tab[g][k] = -1;
            b->clean(b, ct, sizeof *ct);
        }
        e->dn3_wR[0]  = VW(e->dn3_work, DNEX3_W_R0_OFF,  65536);
        e->dn3_wR[1]  = VW(e->dn3_work, DNEX3_W_R1_OFF,  65536);
        e->dn3_wB[0]  = VW(e->dn3_work, DNEX3_W_B0_OFF,  32);
        e->dn3_wB[1]  = VW(e->dn3_work, DNEX3_W_B1_OFF,  32);
        e->dn3_wHs[0] = VW(e->dn3_work, DNEX3_W_HS0_OFF, ROWB);
        e->dn3_wHs[1] = VW(e->dn3_work, DNEX3_W_HS1_OFF, ROWB);
        e->dn3_wWt[0] = VW(e->dn3_work, DNEX3_W_WT0_OFF, 256);
        e->dn3_wWt[1] = VW(e->dn3_work, DNEX3_W_WT1_OFF, 256);
        e->dn3_wY[0]  = VW(e->dn3_work, DNEX3_W_Y0_OFF,  YBYTES);
        e->dn3_wY[1]  = VW(e->dn3_work, DNEX3_W_Y1_OFF,  YBYTES);
        e->dn3_wYE[0] = VW(e->dn3_work, DNEX3_W_Y0_OFF,  16 * ROWB);
        e->dn3_wYE[1] = VW(e->dn3_work, DNEX3_W_Y1_OFF,  16 * ROWB);
    }
    for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) { if (l > o->last && l != MTP) continue; e->X[l] = AL(XBYTES); e->Xr[l] = VW(e->X[l], 0, ROWB); e->Xl[l] = VW(e->X[l], LG, 2 * NX * 4); int32_t * c = (int32_t *) (e->X[l]->host + CB); c[18] = ROWB; c[20] = 1; c[22] = WA; c[24] = (int32_t) (b->h256_off & 0xffffffffu); c[25] = (int32_t) (b->h256_off >> 32);
        if (IS_AT(l)) { q4x_table(x, l, (int16_t *) (c + 64)); b->clean(b, c, 1024); atl * a = &e->a[l]; a->ks = AL(65536); /* both scales in one piece: sp_group writes them */ a->vs = b->view(b, a->ks, 32768, 32768); if (!a->vs) { snprintf(err, errn, "no window"); return NULL; }
            if (e->kvadd_in) { const size_t base_o = Q4KVA_KVN_OFF + (size_t) CX(l) * Q4KVA_LAY_STRIDE; a->kn = VW(e->kvadd_in, base_o, 4096); a->vn = VW(e->kvadd_in, base_o + 4096, 4096); a->ik = VW(e->kvadd_in, base_o + 8192, 1024); }
            else { a->kn = AL(4096); a->vn = AL(4096); a->ik = AL(1024); } }
        else { dnl * d = &e->d[l]; if (b->has_dnex && (!b->has_dnex3 || l == 0)) { d->ctrl = AL(sizeof(dnex_ctrl_t)); ((dnex_ctrl_t *) d->ctrl->host)->h256_off = b->h256_off; b->clean(b, &((dnex_ctrl_t *) d->ctrl->host)->words, 64); q4x_table(x, l, ((dnex_ctrl_t *) d->ctrl->host)->tab); } else { q4x_table(x, l, (int16_t *) (c + 64)); } if (b->has_dnex3 && l >= 1) { const int bi = l / 4, l0 = (bi == 0) ? 1 : 4 * bi; q4x_table2(x, l, ((dnex3_ctrl_t *) e->dn3_ctrl[bi]->host)->tab[l - l0]); } b->clean(b, c, 1024); for (int i = 0; i < 2; ++i) { if (b->has_dnex3) { d->S[i] = VW(e->dn3_state, e->dn3_off_S[l][i], (size_t) SV * b->sbytes); d->Do[i] = VW(e->dn3_state, e->dn3_off_Do[l][i], 32768); d->Uo[i] = VW(e->dn3_state, e->dn3_off_Uo[l][i], 65536); d->k[i] = VW(e->dn3_state, e->dn3_off_k[l][i], 16384); for (int v = 0; v < 2; ++v) { d->vD[i][v] = VW(e->dn3_state, e->dn3_off_Do[l][i] + (size_t) v * 16384, 16384); d->vU[i][v] = VW(e->dn3_state, e->dn3_off_Uo[l][i] + (size_t) v * 32768, 32768); } } else { d->S[i] = AL((size_t) SV * b->sbytes); d->Do[i] = AL(32768); d->Uo[i] = AL(65536); d->k[i] = AL(16384); for (int v = 0; v < 2; ++v) { d->vD[i][v] = VW(d->Do[i], (size_t) v * 16384, 16384); d->vU[i][v] = VW(d->Uo[i], (size_t) v * 32768, 32768); } } } d->H = b->has_dnex3 ? VW(e->dn3_state, e->dn3_off_H[l], HR * HRB) : AL(HR * HRB); for (int i = 0; i + 1 < HR; ++i) d->win[i] = b->has_dnex3 ? VW(e->dn3_state, e->dn3_off_H[l] + (size_t) i * HRB, 2 * HRB) : VW(d->H, (size_t) i * HRB, 2 * HRB); } }
    if (long_open(e, err, errn)) return NULL; if (o->first <= 1 && o->last >= 1) { e->P = AL(PR * HRB); for (int i = 0; i + 1 < PR; ++i) e->pw[i] = VW(e->P, (size_t) i * HRB, 2 * HRB); }
    if (o->head) {
        if (b->has_pick && o->weights) {
            q4wf hf;
            if (q4w_open(&hf, o->weights, "head", err, errn)) return NULL;
            const void * oq = q4w_need(&hf, "output.q", "u4", (int64_t) VOC * D);
            const void * os = q4w_need(&hf, "output.s", "f16", VOC);
            const size_t qb = (size_t) VOC * 1024, sb = (size_t) VOC * 2;
            {
                (void) oq;
                const q4t * tq = q4w_get(&hf, "output.q");
                e->head_q_off = tq->off;
                e->head_s = malloc(sb);
                if (!e->head_s) { q4w_close(&hf); snprintf(err, errn, "no memory for head scales"); return NULL; }
                memcpy(e->head_s, os, sb);
                q4w_close(&hf);
                char hp[300]; snprintf(hp, sizeof hp, "%s/head.bin", o->weights);
                e->head_fd = open(hp, O_RDONLY | O_CLOEXEC);
                if (e->head_fd < 0) { snprintf(err, errn, "cannot open %s", hp); return NULL; }
                posix_fadvise(e->head_fd, 0, 0, POSIX_FADV_RANDOM);
                e->pick_rows = AL(MAXSZ(Q4PICK_ROWS_BYTES, b->op_min_in1));
                const char * env_hc = getenv("QWEN_HEAD_CACHE_MB");
                const int hc_mb = (env_hc && *env_hc) ? atoi(env_hc) : 16;
                if (hc_mb > 0) {
                    uint32_t nsets = 1;
                    uint32_t want_rows = (uint32_t) hc_mb * 1024u;
                    if (want_rows > (uint32_t) VOC) want_rows = (uint32_t) VOC;
                    while ((nsets << 2) <= want_rows) nsets <<= 1;
                    const uint32_t nrows = nsets * 2u;
                    e->hc_data = malloc((size_t) nrows * 1024u);
                    e->hc_tag  = malloc((size_t) nrows * sizeof(int32_t));
                    e->hc_lru  = calloc(nsets, 1);
                    if (e->hc_data && e->hc_tag && e->hc_lru) {
                        e->hc_nsets = nsets;
                        e->hc_mask  = nsets - 1u;
                        e->hc_mb    = (int) (nrows / 1024u);
                        /* Pre-seed 2-way cache with lowest BPE IDs 0..nrows-1 in 1 sequential pread (0 collisions) */
                        const size_t seed_b = (size_t) nrows * 1024u;
                        if (pread(e->head_fd, e->hc_data, seed_b, (off_t) e->head_q_off) == (ssize_t) seed_b) {
                            for (uint32_t s = 0; s < nsets; ++s) {
                                e->hc_tag[s]         = (int32_t) s;
                                e->hc_tag[s + nsets] = (int32_t) (s + nsets);
                            }
                        } else {
                            for (uint32_t i = 0; i < nrows; ++i) e->hc_tag[i] = -1;
                        }
                    } else {
                        free(e->hc_data); free(e->hc_tag); free(e->hc_lru);
                        e->hc_data = NULL; e->hc_tag = NULL; e->hc_lru = NULL;
                    }
                }
                fprintf(stderr, "[npu_ops] 2-mode sp_q4pick enabled (pick_rows=%.0f KB DMA-BUF, head_s=%.0f KB, hot_cache=%d MB / %u rows; saved %.1f MB locked DMA-BUF)\n",
                        e->pick_rows->size / 1024.0, sb / 1024.0, e->hc_mb, e->hc_nsets * 2u, (qb + sb - e->pick_rows->size) / 1048576.0);
            }
            e->hy       = AL(MAXSZ(Q4PICK_HY_BYTES,  b->op_min_in0));
            e->pick_out = AL(MAXSZ(Q4PICK_OUT_BYTES, b->op_min_out));
            e->h = VW(e->hy, Q4PICK_H_OFF, ROWB);
            e->y = VW(e->hy, Q4PICK_Y_OFF, 2 * VOC * 2);
        } else {
            e->h = AL(ROWB); e->y = AL(2 * VOC * 2);
        }
    }
    if (o->mtp && q4d_open(e, err, errn)) return NULL; q4e_reset(e); return e; }
void q4e_reset(q4eng * e) { q4be * b = e->b; if (e->fl) q4fl_reset(e->fl); e->pos = e->bad = e->words = e->pick_valid = e->dpick_valid = 0; for (int i = 0; i < 11; ++i) e->kvadd_pos[i] = -1; if (e->cx) q4c_reset(e->cx); for (int i = 0; i < CELLS; ++i) ((float *) e->mask->host)[i] = -30000; b->clean(b, e->mask->host, 16384);
    for (int l = e->o.first; l <= e->o.last; ++l) if (IS_AT(l)) { atl * a = &e->a[l]; for (int i = 0; i < 2 * CELLS; ++i) { ((float *) a->ks->host)[i] = 1; ((float *) a->vs->host)[i] = 0; } b->clean(b, a->ks->host, 32768); b->clean(b, a->vs->host, 32768); } else { dnl * d = &e->d[l]; d->cur = d->set = d->ver = d->nopend = 0; d->fresh = 1; d->t = 3; memset(d->H->host, 0, 3 * HRB); b->clean(b, d->H->host, 3 * HRB); }
    if (e->o.mtp) q4d_reset(e);
    e->pt = 9; if (e->P) { memset(e->P->host, 0, 9 * HRB); b->clean(b, e->P->host, 9 * HRB); } }
q4ctx * q4e_ctx(q4eng * e) { return e->cx; }
int q4e_pos(const q4eng * e) { return e->pos; } const int32_t * q4e_tokens(const q4eng * e) { return e->tok; }
/* ---- n-gram rows: constants of the GGUF (qwen4exp.ple.*), as ple_rows in ../qwen4_ref/ref/q4ref.h */
void q4_ngram_rows(const int32_t * tok, int p, int32_t * row) { static const uint64_t M[3] = { 23703573157769ull, 20109073645365ull, 8052911324071ull }; static const uint32_t V[16] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 }; enum { END = 248044 };
    int64_t c[3] = { tok[p], END, END }; for (int s = 1; s < 3 && p - s >= 0 && tok[p - s] != END; ++s) c[s] = tok[p - s]; uint32_t off = 0; for (int h = 0; h < 16; ++h) { const int n = h < 8 ? 2 : 3; uint64_t m = 0; for (int j = 0; j < n; ++j) m ^= (uint64_t) c[j] * M[j]; row[h] = (int32_t) (m % V[h] + off); off += V[h]; } }
void q4_quant_cell(const float * x, int8_t * q, float * s) { static const float R[6] = { 1.0f, .92f, .84f, .76f, .68f, .6f }; float m = 0; for (int i = 0; i < 256; ++i) { const float a = fabsf(x[i]); if (a > m) m = a; } m += 1e-12f; float best = INFINITY; int8_t t[256]; for (int r = 0; r < 6; ++r) { const float c = m * R[r] / 7; float er = 0; for (int i = 0; i < 256; ++i) { float v = rintf(x[i] / c); v = v < -8 ? -8 : v > 7 ? 7 : v; t[i] = (int8_t) v; er += (v * c - x[i]) * (v * c - x[i]); } if (er < best) { best = er; *s = c; memcpy(q, t, 256); } } }
/* ---- a pass ---- */
void * q4i_send(q4eng * e, int k, int l, q4buf ** in, int ni, q4buf ** out, int no, int w) { const double z_ = now(); void * r = e->b->submit(e->b, k, l, in, ni, out, no, w); e->st.send_ms += now() - z_; return r; }
int q4i_fail(q4eng * e, const char * w, int l) { fprintf(stderr, "engine: %s, layer %d, position %d\n", w, l, e->pos); e->bad = 1; return 1; }
int q4i_done(q4eng * e, void ** r) { if (!*r) return 0; const double z_ = now(); const int x = e->b->wait(e->b, *r, &e->st.work_ms); e->st.wait_ms += now() - z_; *r = NULL; ++e->st.calls; return x; }
int q4e_pass(q4eng * e, const int32_t * tok, int words) { q4be * b = e->b; if (e->bad) return 1; if (words < 1 || words > 2 || e->pos + words > Q4_MAXPOS) return fail(e, "no room for more words", -1); if (q4d_fill(e, tok[0])) return 1; const double t0 = now(); e->ln = e->lfed = e->llive = 0; e->lpos = e->pos; const int32_t two[2] = { tok[0], words > 1 ? tok[1] : tok[0] }; e->tok[e->pos] = two[0]; e->tok[e->pos + 1] = two[1]; e->words = words;
    void * rp = NULL;
    e->pick_valid = 0;
    const int npu_emb = e->prep_in && !e->o.feed && e->o.embed == q4r_embed && e->o.ctx != NULL;
    if (npu_emb) {
        uint8_t * eraw = (uint8_t *) (e->prep_in->host + Q4PREP_EMB_RAW);
        for (int t = 0; t < words; ++t) if (q4r_embed_raw(e->o.ctx, two[t], eraw + (size_t) t * 2056)) return fail(e, "no embedding row", -1);
        b->clean(b, eraw, (size_t) words * 2056);
        q4prep_ctrl * pc = (q4prep_ctrl *) e->prep_in->host;
        *pc = (q4prep_ctrl) {
            .mode = Q4P_EMBED | Q4P_ROPE, .words = (uint32_t) words,
            .pos = { (uint32_t) e->pos, (uint32_t) (e->pos + (words > 1 ? 1 : 0)) },
            .emb_streams = 4, .out_emb_off = Q4PREP_OUT_EMB, .out_cs_off = Q4PREP_OUT_CS,
        };
        b->clean(b, pc, sizeof *pc);
        q4buf * pin[2] = { e->prep_in, e->mask };
        rp = send(e, K_PREP, 0, pin, 2, &e->prep_out, 1, words);
        if (!rp) return fail(e, "prep embed/rope not started", -1);
    } else if (!e->o.feed) {
        float * r = (float *) e->emb->host; for (int t = 0; t < 2; ++t) { if (t < words) { if (e->o.embed(e->o.ctx, two[t], r + t * 8192)) return fail(e, "no embedding row", -1); } else memcpy(r + 8192, r, D * 4); for (int s = 1; s < 4; ++s) memcpy(r + t * 8192 + s * D, r + t * 8192, D * 4); } b->clean(b, r, 65536);
    }
    int32_t nr[2][16]; if (e->P) { for (int t = 0; t < words; ++t) q4_ngram_rows(e->tok, e->pos + t, nr[t]); if (e->o.ahead) e->o.ahead(e->o.ctx, nr[0], words); }
    e->st.rows_ms += now() - t0;
    if (!npu_emb) { const double zr_ = now(); float * cs = (float *) e->cs->host; for (int t = 0; t < 2; ++t) for (int i = 0; i < 32; ++i) { const double th = (e->pos + (t < words ? t : 0)) * pow(1e7, -2.0 * i / 64); cs[t * 64 + i] = (float) cos(th); cs[t * 64 + 32 + i] = (float) sin(th); } b->clean(b, cs, 512); e->st.rope_ms += now() - zr_; }
    else if (done(e, &rp)) return fail(e, "prep embed/rope failed", 0);
    void * re = NULL; q4buf * res = e->emb, * bb = e->zB, * E = e->zE, * w = e->zW, * sh = e->zH;
    for (int l = e->o.first; l <= e->o.last; ++l) { const int n1 = (l + 1) & 3; if (e->o.feed) { float * r = (float *) e->feed->host; for (int t = 0; t < 2; ++t) memcpy(r + t * 8192, e->o.feed(e->o.ctx, l, t < words ? t : 0), HRB); b->clean(b, r, 65536); res = e->feed; bb = e->zB; E = e->zE; w = e->zW; sh = e->zH; }
        if (l == 1) {
            if (done(e, &rp)) return fail(e, "prep embed/rope failed", 0);
            const double z_ = now();
            const int npu_ng = e->prep_in && e->o.ngram == q4r_ngram && e->o.ctx != NULL;
            void * rng = NULL;
            if (npu_ng) {
                uint8_t * nraw = (uint8_t *) (e->prep_in->host + Q4PREP_NG_RAW);
                uint32_t nb = 4, nf = 3;
                for (int t = 0; t < words; ++t)
                    if (q4r_ngram_raw(e->o.ctx, nr[t], nraw + (size_t) t * 16 * 132, 132, &nb, &nf)) return fail(e, "no n-gram rows", -1);
                b->clean(b, nraw, (size_t) words * 16 * 132);
                q4prep_ctrl * pc = (q4prep_ctrl *) e->prep_in->host;
                *pc = (q4prep_ctrl) {
                    .mode = Q4P_NGRAM, .words = (uint32_t) words,
                    .out_inj_off = Q4PREP_OUT_INJ, .ng_bits = nb, .ng_flags = nf, .ng_rec_stride = 132,
                };
                b->clean(b, pc, sizeof *pc);
                e->st.rows_ms += now() - z_;
                q4buf * pin[2] = { e->prep_in, e->mask };
                rng = send(e, K_PREP, 1, pin, 2, &e->prep_out, 1, words);
                if (!rng || done(e, &rng)) return fail(e, "prep ngram failed", 1);
            } else {
                float * n_ = (float *) e->inj->host; for (int t = 0; t < words; ++t) if (e->o.ngram(e->o.ctx, nr[t], n_ + t * D)) return fail(e, "no n-gram rows", -1); if (words < 2) memcpy(n_ + D, n_, D * 4); b->clean(b, n_, ROWB); e->st.rows_ms += now() - z_;
            }
            q4buf * in[9] = { res, bb, E, w, sh, e->inj, e->pw[e->pt - 9], e->pw[e->pt - 6], e->pw[e->pt - 3] }, * out[2] = { e->R[3], e->pw[e->pt] }; void * r = send(e, K_PLE, 1, in, 9, out, 2, words); if (done(e, &re) || done(e, &rng) || !r || done(e, &r)) return fail(e, "n-gram block failed", 1); res = e->R[3]; bb = e->zB; E = e->zE; w = e->zW; sh = e->zH; }      /* R[3] is free here: layer 0 wrote R[1] */
        int32_t * c = (int32_t *) (e->X[l]->host + CB);
        q4buf * lo[5] = { e->Xl[l], e->Xr[l], e->R[n1], e->B[n1], e->Hs[n1] };
        if (b->has_dnex3 && !e->o.see && (l == 1 || (l >= 4 && l < NL && (l % 4) == 0))) {
            const int bi = l / 4;
            const int ng = (bi == 0) ? 2 : 3;
            dnex3_ctrl_t * ct = (dnex3_ctrl_t *) e->dn3_ctrl[bi]->host;
            dnex3_meta_t * mt = (dnex3_meta_t *) e->dn3_meta->host;
            ct->n_layers = (uint32_t) ng;
            ct->start_layer = 0u;
            ct->mode = DNEX3_MODE_FRESH;
            ct->words = (uint32_t) words;
            ct->resume_n = 0u;
            ct->h256_off = b->h256_off;
            for (int g = 0; g < ng; ++g) {
                const int li = l + g;
                const dnl * dg = &e->d[li];
                const int k = dg->set ^ 1;
                ct->layer[g].p1_off    = (uint64_t) g * (uint64_t) b->dn3_stride;
                ct->layer[g].win_in[0] = e->dn3_off_H[li] + (uint32_t) (dg->t - 3) * HRB;
                ct->layer[g].win_in[1] = e->dn3_off_H[li] + (uint32_t) (dg->t - 2) * HRB;
                ct->layer[g].win_in[2] = e->dn3_off_H[li] + (uint32_t) (dg->t - 1) * HRB;
                ct->layer[g].s_in      = dg->fresh ? e->dn3_zS_off : e->dn3_off_S[li][dg->cur];
                ct->layer[g].vd_in     = (dg->fresh || dg->nopend) ? e->dn3_one_off : (e->dn3_off_Do[li][dg->set] + (uint32_t) dg->ver * 16384u);
                ct->layer[g].vu_in     = (dg->fresh || dg->nopend) ? e->dn3_zU_off  : (e->dn3_off_Uo[li][dg->set] + (uint32_t) dg->ver * 32768u);
                ct->layer[g].k_in      = (dg->fresh || dg->nopend) ? e->dn3_zK_off  : e->dn3_off_k[li][dg->set];
                ct->layer[g].win_out   = e->dn3_off_H[li] + (uint32_t) dg->t * HRB;
                ct->layer[g].s_out     = e->dn3_off_S[li][dg->cur ^ 1];
                ct->layer[g].do_out    = e->dn3_off_Do[li][k];
                ct->layer[g].uo_out    = e->dn3_off_Uo[li][k];
                ct->layer[g].k_out     = e->dn3_off_k[li][k];
            }
            q4buf * in14[14] = {
                res, bb, E, w, sh,
                e->dn3_dum_in, b->slots, e->dn3_dum_in, e->dn3_dum_in, e->dn3_dum_in, e->dn3_dum_in, e->dn3_dum_in,
                e->dn3_ctrl[bi], e->dn3_dum_in
            };
            q4buf * out11[11] = {
                e->dn3_meta, e->dn3_dum_out[1], e->dn3_work, e->dn3_dum_out[3], e->dn3_dum_out[4],
                e->dn3_state, e->dn3_dum_out[6], e->dn3_dum_out[7], e->dn3_dum_out[8], e->dn3_dum_out[9], e->dn3_dum_out[10]
            };
            ++e->dn3_groups;
            int grp_calls = 0, lru_next = 0;
            for (;;) {
                if (++e->dnex_seq == DNEX3_MARK || !e->dnex_seq) ++e->dnex_seq;
                ct->seq = e->dnex_seq;
                b->clean(b, ct, sizeof *ct);
                mt->seq = DNEX3_MARK;
                b->clean(b, mt, 256);
                void * r = send(e, K_DNEX3, bi, in14, 14, out11, 11, words);
                if (!r) return fail(e, "dnex3 not started", l);
                ++e->dn3_calls;
                ++grp_calls;
                if (grp_calls == 1 && done(e, &re)) return fail(e, "experts before dnex3 failed", l);
                /* If resuming the final layer of the group, no further miss is possible -> block on IRQ (0 wake-ups!) */
                const int can_miss = (ct->mode == DNEX3_MODE_FRESH) || ((int) ct->start_layer + 1 < ng);
                if (e->dnex_early > 0 && can_miss) {
                    const double zw = now();
                    if (e->dnex_early == 1 || e->dnex_early == 3) usleep(550);
                    const volatile uint32_t * sp = &mt->seq;
                    int late = 0;
                    for (int iter = 1; ; ++iter) {
                        b->fresh(b, mt, 256);
                        if (*sp == ct->seq) break;
                        if (!(iter & 63) && now() - zw > 30.0) { late = 1; break; }
                        if (e->dnex_early == 3) usleep(iter <= 3 ? 100 : 250); else __asm__ volatile("yield");
                    }
                    e->st.wait_ms += now() - zw;
                    if (late) { ++e->st.late; if (done(e, &r)) return fail(e, "dnex3 failed", l); b->fresh(b, mt, 256); }
                } else {
                    if (done(e, &r)) return fail(e, "dnex3 failed", l);
                    b->fresh(b, mt, 256);
                }
                const double zrt = now();
                const int stop_g = (int) mt->stop_layer;
                const int lru_end = (mt->status == DNEX3_STATUS_NEED_EX) ? (stop_g - 1) : stop_g;
                for (; lru_next <= lru_end; ++lru_next) {
                    int ln = (int) mt->layer_ntot[lru_next];
                    if (ln > 0 && ln <= 16) {
                        int lid[16], lrow[16];
                        for (int i = 0; i < ln; ++i) lid[i] = mt->layer_id[lru_next][i];
                        (void) q4x_need(e->x, l + lru_next, lid, ln, lrow);
                    }
                }
                if (mt->status == DNEX3_STATUS_NEED_EX) {
                    ++e->dn3_early;
                    ++e->st.second;
                    int id[16], row[16];
                    const int n = (int) mt->n_total;
                    for (int i = 0; i < n; ++i) id[i] = mt->id[i];
                    const int m = q4x_need(e->x, l + stop_g, id, n, row);
                    e->st.route_ms += now() - zrt;
                    lru_next = stop_g + 1;
                    if (done(e, &r)) return fail(e, "dnex3 early failed", l + stop_g);
                    { const double z_ = now(); if (q4x_ready(e->x)) return fail(e, "experts not readable", l + stop_g); e->st.load_ms += now() - z_; }
                    ct->mode = DNEX3_MODE_RESUME_EX;
                    ct->start_layer = (uint32_t) stop_g;
                    ct->resume_n = (uint32_t) m;
                    for (int i = 0; i < m; ++i) {
                        ct->resume_slot[i] = (uint16_t) q4x_slot(e->x, l + stop_g, id[row[i]]);
                        ct->resume_row[i]  = (uint8_t) row[i];
                    }
                    continue;
                }
                e->st.route_ms += now() - zrt;
                if (grp_calls == 1) ++e->dn3_allhit;
                re = r;
                const uint32_t sl = mt->last_slot & 1u;
                res = e->dn3_wR[sl]; bb = e->dn3_wB[sl]; E = e->dn3_wYE[sl]; w = e->dn3_wWt[sl]; sh = e->dn3_wHs[sl];
                l += ng - 1;
                break;
            }
            continue;
        }
        if (!IS_AT(l) && b->has_dnex && !e->o.see) {
            dnl * d = &e->d[l]; const int k = d->set ^ 1;
            dnex_ctrl_t * dc = (dnex_ctrl_t *) d->ctrl->host;
            dc->words = (uint32_t) words;
            if (++e->dnex_seq == DNEX_MARK || !e->dnex_seq) ++e->dnex_seq;
            dc->seq = e->dnex_seq;
            b->clean(b, &dc->words, 64);
            dnex_meta_t * meta = (dnex_meta_t *) (e->Wt[n1]->host + DNEX_META_OFF);
            meta->seq = DNEX_MARK;
            b->clean(b, meta, 64);
            q4buf * in14[14] = { res, bb, E, w, sh, d->win[d->t - 3], d->win[d->t - 2], d->win[d->t - 1], d->fresh ? e->zS : d->S[d->cur], d->fresh || d->nopend ? e->one : d->vD[d->set][d->ver], d->fresh || d->nopend ? e->zU : d->vU[d->set][d->ver], d->fresh || d->nopend ? e->zK : d->k[d->set], d->ctrl, e->Wt[n1] };
            q4buf * out11[11] = { lo[0], lo[1], lo[2], lo[3], lo[4], d->S[d->cur ^ 1], d->Do[k], d->Uo[k], d->k[k], d->win[d->t], e->Y[l & 3] };
            void * r = send(e, K_DNEX, l, in14, 14, out11, 11, words);
            if (!r) return fail(e, "dnex not started", l);
            if (done(e, &re)) return fail(e, "experts of the layer before failed", l);
            if (e->dnex_early > 0) {
                const double zw = now();
                if (e->dnex_early == 1 || e->dnex_early == 3) usleep(550);
                const volatile uint32_t * sp = &meta->seq;
                int late = 0;
                for (int iter = 1; ; ++iter) {
                    b->fresh(b, meta, 64);
                    if (*sp == dc->seq) break;
                    if (!(iter & 63) && now() - zw > 20.0) { late = 1; break; }
                    if (e->dnex_early == 3) usleep(50); else __asm__ volatile("yield");
                }
                e->st.wait_ms += now() - zw;
                if (late) { ++e->st.late; if (done(e, &r)) return fail(e, "dnex failed", l); b->fresh(b, meta, 64); }
            } else {
                if (done(e, &r)) return fail(e, "dnex failed", l);
                b->fresh(b, meta, 64);
            }
            const double zrt = now();
            int id[16], row[16];
            const int n = (int) meta->n_total;
            for (int i = 0; i < n; ++i) id[i] = meta->id[i];
            const int m = q4x_need(e->x, l, id, n, row);
            e->st.route_ms += now() - zrt;
            if (m) {
                if (done(e, &r)) return fail(e, "dnex failed", l);
                { const double z_ = now(); if (q4x_ready(e->x)) return fail(e, "experts not readable", l); e->st.load_ms += now() - z_; }
                for (int i = 0; i < m; ++i) c[i] = q4x_slot(e->x, l, id[row[i]]) | row[i] << 16;
                c[16] = m; c[20] = words; b->clean(b, c, 128);
                re = send(e, K_EX, l, &e->X[l], 1, &e->Y[l & 3], 1, words);
                if (!re) return fail(e, "missing experts not started", l);
                e->again[l] = 1; ++e->st.second;
            } else {
                re = r;
            }
            res = e->R[n1]; bb = e->B[n1]; E = e->YE[l & 3]; w = e->Wt[n1]; sh = e->Hs[n1];
            continue;
        }
        if (IS_AT(l) && e->pos + words > q4c_old && b->has_atex && !e->o.see && e->atchain_max_pools && e->a[l].ctrl && e->a[l].kv && e->pos + words <= e->atchain_max_pools * 4 && ((e->pos + words <= 65536) ? (b->has_atex & 2) : (b->has_atex & 1))) {
            atl * a = &e->a[l];
            q4buf * in5[5] = { res, bb, E, w, sh };
            void * r = NULL;
            if (q4i_at_ex(e, l, in5, e->cs, e->pos, words, 1, lo, &r)) return fail(e, "atex failed", l);
            if (done(e, &re)) return fail(e, "experts of the layer before failed", l);
            at_chain_ctrl * ct = (at_chain_ctrl *) a->ctrl->host;
            dnex_meta_t * meta = (dnex_meta_t *) (a->ex_wt->host + ATC_EX_META_OFF);
            if (e->dnex_early > 0) {
                const double zw = now();
                if (e->dnex_early == 1 || e->dnex_early == 3) usleep(550);
                const volatile uint32_t * sp = &meta->seq;
                int late = 0;
                for (int iter = 1; ; ++iter) {
                    b->fresh(b, meta, 64);
                    if (*sp == ct->ex.seq) break;
                    if (!(iter & 63) && now() - zw > 30.0) { late = 1; break; }
                    if (e->dnex_early == 3) usleep(50); else __asm__ volatile("yield");
                }
                e->st.wait_ms += now() - zw;
                if (late) { ++e->st.late; if (done(e, &r)) return fail(e, "atex failed", l); b->fresh(b, meta, 64); }
            } else {
                if (done(e, &r)) return fail(e, "atex failed", l);
                b->fresh(b, meta, 64);
            }
            if (q4c_chain_split(e->cx, CX(l))) return fail(e, "atchain split overflow (unexpected)", l);
            const double zrt = now();
            int id[16], row[16];
            const int n = (int) meta->n_total;
            for (int i = 0; i < n; ++i) id[i] = meta->id[i];
            const int m = q4x_need(e->x, l, id, n, row);
            e->st.route_ms += now() - zrt;
            if (m) {
                if (done(e, &r)) return fail(e, "atex failed", l);
                { const double z_ = now(); if (q4x_ready(e->x)) return fail(e, "experts not readable", l); e->st.load_ms += now() - z_; }
                for (int i = 0; i < m; ++i) c[i] = q4x_slot(e->x, l, id[row[i]]) | row[i] << 16;
                c[16] = m; c[20] = words; c[26] = 0; b->clean(b, c, 128);
                re = send(e, K_EX, l, &e->X[l], 1, &a->ex_Y, 1, words);
                if (!re) return fail(e, "missing experts not started", l);
                e->again[l] = 1; ++e->st.second;
            } else {
                re = r;
            }
            res = e->R[n1]; bb = e->B[n1]; E = a->ex_YE; w = a->ex_wt; sh = e->Hs[n1];
            continue;
        }
        const int use_exwt = b->has_exwt && !e->o.see;
        uint32_t exwt_seq = 0;
        if (use_exwt) {
            if (++e->dnex_seq == DNEX_MARK || !e->dnex_seq) ++e->dnex_seq;
            exwt_seq = e->dnex_seq;
            c[16] = 0; c[20] = words; c[26] = (int32_t) exwt_seq; e->again[l] = 0; b->clean(b, c, 128);
            dnex_meta_t * meta = (dnex_meta_t *) (e->YWt[l & 3]->host + DNEX_META_OFF);
            meta->seq = DNEX_MARK; b->clean(b, meta, 64);
        } else if (e->again[l] || c[20] != words || c[26] != 0) { c[16] = 0; c[20] = words; c[26] = 0; e->again[l] = 0; b->clean(b, c, 128); }
        void * r; int split = 0;
        if (IS_AT(l) && e->pos + words > q4c_old) { q4buf * in[5] = { res, bb, E, w, sh }; split = 1; if (q4i_at(e, l, in, e->cs, e->pos, words, lo, &r)) return fail(e, "attention failed", l); }
        else if (IS_AT(l)) { atl * a = &e->a[l]; q4buf * in[9] = { res, bb, E, w, sh, e->cs, a->ks, a->vs, e->mask }, * out[8] = { lo[0], lo[1], lo[2], lo[3], lo[4], a->kn, a->vn, a->ik }; r = send(e, K_AT, l, in, 9, out, 8, words); }
        else { dnl * d = &e->d[l]; const int k = d->set ^ 1; q4buf * in[12] = { res, bb, E, w, sh, d->win[d->t - 3], d->win[d->t - 2], d->win[d->t - 1], d->fresh ? e->zS : d->S[d->cur], d->fresh || d->nopend ? e->one : d->vD[d->set][d->ver], d->fresh || d->nopend ? e->zU : d->vU[d->set][d->ver], d->fresh || d->nopend ? e->zK : d->k[d->set] }, * out[10] = { lo[0], lo[1], lo[2], lo[3], lo[4], d->S[d->cur ^ 1], d->Do[k], d->Uo[k], d->k[k], d->win[d->t] }; r = send(e, K_DN, l, in, 12, out, 10, words); }
        if (!r && !split) return fail(e, "layer not started", l); void * rx = send(e, K_EX, l, &e->X[l], 1, &e->Y[l & 3], 1, words); if (!rx) return fail(e, "experts not started", l); if (done(e, &r)) return fail(e, "layer failed", l); if (IS_AT(l) && split && e->atchain_max_pools && e->a[l].ctrl && q4c_chain_split(e->cx, CX(l))) return fail(e, "atchain split overflow (unexpected)", l); if (done(e, &re)) return fail(e, "experts of the layer before failed", l); re = rx;
        int id[16], row[16], n;
        if (use_exwt) {
            dnex_meta_t * meta = (dnex_meta_t *) (e->YWt[l & 3]->host + DNEX_META_OFF);
            if (e->dnex_early > 0) {
                const double zw = now();
                const volatile uint32_t * sp = &meta->seq;
                int late = 0;
                for (int iter = 1; ; ++iter) {
                    b->fresh(b, meta, 64);
                    if (*sp == exwt_seq) break;
                    if (!(iter & 63) && now() - zw > 20.0) { late = 1; break; }
                    if (e->dnex_early == 3) usleep(50); else __asm__ volatile("yield");
                }
                e->st.wait_ms += now() - zw;
                if (late) { ++e->st.late; if (done(e, &re)) return fail(e, "experts failed", l); b->fresh(b, meta, 64); }
            } else {
                if (done(e, &re)) return fail(e, "experts failed", l);
                b->fresh(b, meta, 64);
            }
            const double zrt_ = now();
            n = (int) meta->n_total;
            for (int i = 0; i < n; ++i) id[i] = meta->id[i];
            { static int exact = -1; if (exact < 0) exact = getenv("Q4_EXACTW") != NULL; if (exact) { /* TEST ONLY: the weights with the rounding of the way before; everything else stays on the NPU */ int id2[16]; float wt[2][16]; const float * lg_ = (const float *) e->Xl[l]->host; b->fresh(b, lg_, 2 * NX * 4); const int n2 = q4_choose(lg_, words, id2, wt[0]); if (n2 != n || memcmp(id2, id, (size_t) n * sizeof *id)) return fail(e, "the NPU chose other experts", l); b->fresh(b, e->YWt[l & 3]->host, 128); memcpy(e->YWt[l & 3]->host, wt, 128); b->clean(b, e->YWt[l & 3]->host, 128); } }
            const int m = q4x_need(e->x, l, id, n, row);
            e->st.route_ms += now() - zrt_;
            if (m) { if (done(e, &re)) return fail(e, "experts failed", l); { const double z_ = now(); if (q4x_ready(e->x)) return fail(e, "experts not readable", l); e->st.load_ms += now() - z_; } for (int i = 0; i < m; ++i) c[i] = q4x_slot(e->x, l, id[row[i]]) | row[i] << 16; c[16] = m; c[26] = 0; b->clean(b, c, 128); re = send(e, K_EX, l, &e->X[l], 1, &e->Y[l & 3], 1, words); if (!re) return fail(e, "missing experts not started", l); e->again[l] = 1; ++e->st.second; }
            res = e->R[n1]; bb = e->B[n1]; E = e->YE[l & 3]; w = e->YWt[l & 3]; sh = e->Hs[n1];
        } else {
            const double zrt_ = now();
            const float * lg = (const float *) e->Xl[l]->host; b->fresh(b, lg, 2 * NX * 4); n = q4_choose(lg, words, id, (float *) e->Wt[n1]->host); b->clean(b, e->Wt[n1]->host, 128); const int m = q4x_need(e->x, l, id, n, row);
            e->st.route_ms += now() - zrt_;
            if (m) { if (done(e, &re)) return fail(e, "experts failed", l); { const double z_ = now(); if (q4x_ready(e->x)) return fail(e, "experts not readable", l); e->st.load_ms += now() - z_; } for (int i = 0; i < m; ++i) c[i] = q4x_slot(e->x, l, id[row[i]]) | row[i] << 16; c[16] = m; c[26] = 0; b->clean(b, c, 128); re = send(e, K_EX, l, &e->X[l], 1, &e->Y[l & 3], 1, words); if (!re) return fail(e, "missing experts not started", l); e->again[l] = 1; ++e->st.second; }
            res = e->R[n1]; bb = e->B[n1]; E = e->YE[l & 3]; w = e->Wt[n1]; sh = e->Hs[n1];
            if (e->o.see) { if (done(e, &re)) return fail(e, "experts failed", l); b->fresh(b, res->host, 65536); b->fresh(b, bb->host, 32); b->fresh(b, sh->host, ROWB); b->fresh(b, E->host, 16 * ROWB); b->fresh(b, e->Xr[l]->host, ROWB); e->o.see(e->o.ctx, l, words, lg, (const float *) e->Xr[l]->host, (const float *) res->host, (const float *) bb->host, (const float *) sh->host, (const float *) E->host, (const float *) w->host, id, n); }
        } }
    if (done(e, &rp)) return fail(e, "prep failed", 0);
    e->lres = res; e->lb = bb; e->lE = E; e->lw = w; e->lsh = sh; e->llive = 1;
    if (e->o.head) {
        q4buf * in[5] = { res, bb, E, w, sh }, * out[2] = { e->h, e->y };
        if (e->o.feed) { float * r = (float *) e->feed->host; for (int t = 0; t < 2; ++t) memcpy(r + t * 8192, e->o.feed(e->o.ctx, NL, t < words ? t : 0), HRB); b->clean(b, r, 65536); in[0] = e->feed; in[1] = e->zB; in[2] = e->zE; in[3] = e->zW; in[4] = e->zH; }
        void * r = send(e, K_HM, NL, in, 5, out, 1, words), * r2 = r ? send(e, K_HO, NL, &e->h, 1, &e->y, 1, words) : NULL;
        if (!r2 || done(e, &re) || done(e, &r) || done(e, &r2)) return fail(e, "head failed", NL);
        if (e->pick_rows) {
            if (q4i_pick_run(e, e->hy, e->pick_out, NL, words)) return fail(e, "pick failed", NL);
            b->fresh(b, e->h->host, ROWB);
            e->pick_valid = 1;
        } else {
            b->fresh(b, e->h->host, ROWB); b->fresh(b, e->y->host, 2 * VOC * 2);
        }
    }
    else if (done(e, &re)) return fail(e, "experts failed", e->o.last); ++e->st.passes; e->st.ms += now() - t0; return 0; }
int q4i_pick_run(q4eng * e, q4buf * hy, q4buf * pout, int layer, int words) {
    q4be * b = e->b;
    q4pick_ctrl * pc = (q4pick_ctrl *) hy->host;
    const int who = hy == e->mhy; q4draw_in * di = (q4draw_in *) (hy->host + Q4DRAW_OFF); if (!e->armed[who]) di->rows = 0; e->drawn[who] = 0; b->clean(b, di, sizeof *di);
    if (!e->pick_rows || e->head_fd < 0 || !e->head_s) return 1;
    /* Phase 1 (NPU): top-64 bf16 filter + deduplicated ascending vocab IDs */
    const double t1 = now();
    *pc = (q4pick_ctrl) {
        .words = (uint32_t) words, .h_off = e->pick_h_off ? e->pick_h_off : Q4PICK_H_OFF, .y_off = e->pick_y_off ? e->pick_y_off : Q4PICK_Y_OFF,
        .voc = VOC, .q_off = 0, .s_off = Q4PICK_ROWS_S_OFF, .mode = Q4PICK_MODE_TOPK
    };
    b->clean(b, pc, sizeof *pc);
    q4buf * pin[2] = { hy, e->pick_rows };
    void * r1 = send(e, K_PICK, layer, pin, 2, &pout, 1, words);
    if (!r1 || done(e, &r1)) return 1;
    b->fresh(b, pout->host, Q4PICK_OUT_BYTES);
    e->pick_npu1_ms += now() - t1;
    const q4pick_out * po = (const q4pick_out *) pout->host;
    const uint32_t n_uniq = po->n_uniq;
    if (po->magic != Q4PICK_MAGIC || n_uniq == 0 || n_uniq > Q4PICK_MAX_UNIQ) return 1;

    /* Host glue (zero CPU math): gather n_uniq packed u4 rows + f16 scales into 192 KB DMA-BUF */
    const double tg = now();
    uint8_t  * dst_q = (uint8_t  *) e->pick_rows->host;
    uint16_t * dst_s = (uint16_t *) (e->pick_rows->host + Q4PICK_ROWS_S_OFF);
    for (uint32_t u = 0; u < n_uniq; ++u) {
        const int32_t id = po->uniq_id[u];
        if ((uint32_t) id >= (uint32_t) VOC) return 1;
        dst_s[u] = e->head_s[id];
        uint8_t * qout = dst_q + (size_t) u * 1024u;
        if (e->hc_data) {
            const uint32_t s = (uint32_t) id & e->hc_mask;
            const size_t i0 = (size_t) s;
            const size_t i1 = (size_t) s + e->hc_nsets;
            if (e->hc_tag[i0] == id) {
                memcpy(qout, e->hc_data + i0 * 1024u, 1024u);
                e->hc_lru[s] = 1;
                ++e->pick_hits;
            } else if (e->hc_tag[i1] == id) {
                memcpy(qout, e->hc_data + i1 * 1024u, 1024u);
                e->hc_lru[s] = 0;
                ++e->pick_hits;
            } else {
                const uint8_t way = e->hc_lru[s];
                const size_t idx = way ? i1 : i0;
                uint8_t * slot = e->hc_data + idx * 1024u;
                if (pread(e->head_fd, slot, 1024u, (off_t) (e->head_q_off + (size_t) id * 1024u)) != 1024) return 1;
                e->hc_tag[idx] = id;
                e->hc_lru[s] = way ^ 1u;
                memcpy(qout, slot, 1024u);
                ++e->pick_misses;
            }
        } else {
            if (pread(e->head_fd, qout, 1024u, (off_t) (e->head_q_off + (size_t) id * 1024u)) != 1024) return 1;
            ++e->pick_misses;
        }
    }
    b->clean(b, dst_q, (size_t) n_uniq * 1024u);
    b->clean(b, dst_s, (size_t) n_uniq * 2u);
    pc->mode   = Q4PICK_MODE_SCORE;
    pc->n_uniq = n_uniq;
    memcpy(pc->ids, po->ids, sizeof pc->ids);
    memcpy(pc->uniq_idx, po->uniq_idx, sizeof pc->uniq_idx);
    b->clean(b, pc, sizeof *pc);
    e->pick_gather_ms += now() - tg;

    /* Phase 2 (NPU): unpack u4 rows + score against h[0..words-1] + sort top-64 candidates */
    const double t2 = now();
    void * r2 = send(e, K_PICK, layer, pin, 2, &pout, 1, words);
    if (!r2 || done(e, &r2)) return 1;
    b->fresh(b, pout->host, Q4PICK_OUT_BYTES);
    e->pick_npu2_ms += now() - t2;
    e->drawn[who] = e->armed[who]; e->armed[who] = 0; if (e->drawn[who] && ((const q4draw_out *) (pout->host + Q4DRAW_OUT))->magic != Q4DRAW_MAGIC) return 1;
    ++e->pick_calls;
    e->pick_rows_total += n_uniq;
    return 0;
}
int q4i_kvadd(q4eng * e, const int * layers, int nl, int first, int n) {
    q4be * b = e->b;
    if (!e->kvadd_in || !nl) return 1;
    q4kvadd_ctrl * kc = (q4kvadd_ctrl *) e->kvadd_in->host;
    kc->nl = (uint32_t) nl; kc->first = (uint32_t) first; kc->n = (uint32_t) n; kc->has_kn = 1u;
    for (int i = 0; i < nl; ++i) {
        const int ci = CX(layers[i]);
        kc->lay_idx[i] = (uint32_t) ci;
        if (e->kvadd_pos[ci] != q4c_words(e->cx, ci)) q4c_sync_kvadd(e->cx, ci, e->kvadd_in->host);
    }
    b->clean(b, kc, sizeof *kc);
    q4buf * in2[2] = { e->kvadd_in, e->kvadd_in };
    void * r = q4i_send(e, K_KVADD, layers[0], in2, 2, &e->kvadd_out, 1, n);
    if (!r || q4i_done(e, &r)) return 1;
    const q4kvadd_out * ko = (const q4kvadd_out *) e->kvadd_out->host;
    b->fresh(b, ko, (size_t) nl * sizeof(q4kvadd_lay_out));
    b->fresh(b, &ko->magic, 16);
    if (ko->magic != Q4KVA_MAGIC) return 1;
    for (int i = 0; i < nl; ++i) {
        const int l = layers[i], ci = CX(l);
        const float * raw_ik = (const float *) (e->kvadd_in->host + Q4KVA_RAW_OFF + (size_t) ci * 4 * 128 * 4);
        b->fresh(b, raw_ik, 4 * 128 * 4);
        q4c_put_npu(e->cx, ci, first, n, &ko->lay[i], raw_ik);
        e->kvadd_pos[ci] = first + n;
        if (l != MTP && first + n <= q4c_old) q4c_plain(e->cx, ci);
    }
    return 0;
}
void q4e_cells(q4eng * e, int l, int first, int n, const float * kn, const float * vn, const float * ik) { q4c_add(e->cx, CX(l), first, n, kn, vn, ik); if (l != MTP && first + n <= q4c_old) q4c_plain(e->cx, CX(l)); }
/* ---- attention in two programs ---- */
int q4i_post(q4eng * e, int l, int n, const sbuf * s, q4buf ** out, void ** r) { q4be * b = e->b; atl * a = &e->a[l]; q4buf * in[10] = { s->in[0], s->in[1], s->in[2], s->in[3], s->in[4], s->in[5], a->ks, a->vs, e->lmask, e->lom }; *r = NULL;
    for (int at = 0; at < n;) { const int k = q4c_live(e->cx, CX(l), 0, 2, at, n - at, (float *) e->lmask->host, (float *) e->lom->host), whole = !at && k == n; void * q = q4i_send(e, K_APOST, l, in, 10, whole ? out : e->xo, 5, n); if (!q) return 1; if (whole) { *r = q; return 0; } if (q4i_done(e, &q)) return 1;
        static const size_t R[5] = { NX * 4, D * 4, 4 * D * 4, 16, D * 4 }; for (int i = 0; i < 5; ++i) { const char * f = e->xo[i]->host + (size_t) at * R[i]; char * t = out[i]->host + (size_t) at * R[i]; b->fresh(b, f, (size_t) k * R[i]); memcpy(t, f, (size_t) k * R[i]); b->clean(b, t, (size_t) k * R[i]); } at += k; } return 0; }
/* early look: the caller stays awake and watches the results themselves (index queries and keys: 80 cache lines, marked with a number that no program writes) instead of sleeping until the driver reports the end. 0 = all there */
enum { MARK = 0x7FC1A5E3 }; static void mark(q4be * b, q4buf * x) { b->fresh(b, x->host, x->size); for (size_t i = 0; i < x->size / 4; i += 16) { ((int32_t *) x->host)[i] = MARK; ((int32_t *) x->host)[i + 15] = MARK; } b->clean(b, x->host, x->size); }
static int look(q4be * b, const q4buf * x, size_t n, double until) { for (size_t i = 0; i < n / 4; i += 16) { const volatile int32_t * p = (const int32_t *) x->host + i; for (int k = 1; p[0] == MARK || p[15] == MARK; ++k) { b->fresh(b, (const void *) p, 64); if (!(k & 63) && now() > until) return 1; } } return 0; }
void q4e_early(q4eng * e, int on) { e->early = on; }
int q4i_at_ex(q4eng * e, int l, q4buf ** in, q4buf * cs, int first, int n, int run_ex, q4buf ** out, void ** r) { q4be * b = e->b; atl * a = &e->a[l];
    if (e->atchain_max_pools && a->ctrl && a->kv && first + n <= e->atchain_max_pools * 4) {
        q4c_chain_prep(e->cx, CX(l), first, n);
        at_chain_ctrl * ct = (at_chain_ctrl *) a->ctrl->host;
        ct->ex.enable = run_ex ? 1u : 0u;
        if (run_ex) {
            ct->ex.words = (uint32_t) n;
            if (++e->dnex_seq == ATC_EX_MARK || !e->dnex_seq) ++e->dnex_seq;
            ct->ex.seq = e->dnex_seq;
            ct->ex.h256_off = b->h256_off;
            dnex_meta_t * meta = (dnex_meta_t *) (a->ex_wt->host + ATC_EX_META_OFF);
            meta->seq = ATC_EX_MARK;
            b->clean(b, meta, 64);
        }
        b->clean(b, &ct->ex.words, 64);
        q4buf * ci[8] = { in[0], in[1], in[2], in[3], in[4], cs, a->ctrl, a->kv };
        q4buf * co[8] = { out[0], out[1], out[2], out[3], out[4], a->kn, a->vn, a->ik };
        const int kind = ((b->has_atchain & 2) && first + n <= 65536) ? K_ATCHAIN64 : K_ATCHAIN;
        void * q = q4i_send(e, kind, l, ci, 8, co, 8, n);
        if (!q) return 1;
        *r = q;
        return 0;
    }
    const sbuf s = { { e->sb.in[0], e->sb.in[1], e->sb.in[2], e->sb.in[3], a->kn, a->vn }, e->sb.iq }; q4buf * i1[6] = { in[0], in[1], in[2], in[3], in[4], cs }, * o1[8] = { s.in[0], s.in[1], s.in[2], s.in[3], s.in[4], s.in[5], a->ik, s.iq }; const int early = b->early && e->early; if (early) { mark(b, s.iq); mark(b, a->ik); }
    void * q = q4i_send(e, K_APRE, l, i1, 6, o1, 8, n); if (!q) return 1; if (early) { const double z = now(); const int late = look(b, s.iq, 4096, z + 20) || look(b, a->ik, 1024, z + 20); e->st.wait_ms += now() - z; e->st.late += late; if (late && q4i_done(e, &q)) return 1; } else if (q4i_done(e, &q)) return 1; b->fresh(b, s.iq->host, 4096); b->fresh(b, a->ik->host, 1024);
    q4c_choose(e->cx, CX(l), first, n, (const float *) s.iq->host, (const float *) a->ik->host); const int bad = q4i_post(e, l, n, &s, out, r); return (q && q4i_done(e, &q)) || bad; }
int q4i_at(q4eng * e, int l, q4buf ** in, q4buf * cs, int first, int n, q4buf ** out, void ** r) { return q4i_at_ex(e, l, in, cs, first, n, 0, out, r); }
int q4e_accept(q4eng * e, int n) { q4be * b = e->b; if (e->bad || n < 1 || n > e->words) return 1; const double z_ = now();
    if (e->kvadd_in) {
        int atl_list[11], nat = 0;
        for (int l = e->o.first; l <= e->o.last; ++l) if (IS_AT(l)) atl_list[nat++] = l;
        if (nat && q4i_kvadd(e, atl_list, nat, e->pos, n)) return fail(e, "npu kvadd failed", -1);
    }
    for (int l = e->o.first; l <= e->o.last; ++l) if (IS_AT(l)) { if (!e->kvadd_in) { atl * a = &e->a[l]; b->fresh(b, a->kn->host, 4096); b->fresh(b, a->vn->host, 4096); b->fresh(b, a->ik->host, 1024); q4e_cells(e, l, e->pos, n, (const float *) a->kn->host, (const float *) a->vn->host, (const float *) a->ik->host); } }
        else { dnl * d = &e->d[l]; d->cur ^= 1; d->set ^= 1; d->ver = n - 1; d->fresh = d->nopend = 0; d->t += n; if (d->t + 2 > HR) { b->fresh(b, d->H->host + (size_t) (d->t - 3) * HRB, 3 * HRB); memcpy(d->H->host, d->H->host + (size_t) (d->t - 3) * HRB, 3 * HRB); b->clean(b, d->H->host, 3 * HRB); d->t = 3; } }
    if (e->P) { e->pt += n; if (e->pt + 2 > PR) { b->fresh(b, e->P->host + (size_t) (e->pt - 9) * HRB, 9 * HRB); memcpy(e->P->host, e->P->host + (size_t) (e->pt - 9) * HRB, 9 * HRB); b->clean(b, e->P->host, 9 * HRB); e->pt = 9; } }
    if (e->pos + n <= CELLS) {
        if (e->prep_in) {
            q4prep_ctrl * pc = (q4prep_ctrl *) e->prep_in->host;
            *pc = (q4prep_ctrl) { .mode = Q4P_MASK, .words = 1, .mask_from = (uint32_t) e->pos, .mask_count = (uint32_t) n };
            b->clean(b, pc, sizeof *pc);
            q4buf * pin[2] = { e->prep_in, e->mask };
            void * rm = send(e, K_PREP, 0, pin, 2, &e->prep_out, 1, 1);
            if (!rm || done(e, &rm)) return fail(e, "npu mask failed", -1);
        } else {
            for (int t = 0; t < n; ++t) ((float *) e->mask->host)[e->pos + t] = 0; b->clean(b, (float *) e->mask->host + e->pos, (size_t) n * 4);
        }
    } e->pos += n; e->words = 0; e->ln = n; e->st.accept_ms += now() - z_; return 0; }
const float * q4e_h(q4eng * e, int t) { return (const float *) e->h->host + t * D; } const uint16_t * q4e_filter(q4eng * e, int t) { return (const uint16_t *) e->y->host + (size_t) t * VOC; }
/* the final draw (q4draw.h): settings for the next pass (who = 0) or the next call of the drafter (1); what came out, NULL if there were no settings; once more from the same 64 candidates with the settings that are there now */
q4draw_in * q4e_draw_in(q4eng * e, int who) { q4buf * h = who ? e->mhy : e->hy; if (!h || !e->pick_rows) return NULL; e->armed[who] = 1; e->drawn[who] = 0; return (q4draw_in *) (h->host + Q4DRAW_OFF); }
const q4draw_out * q4e_drawn(const q4eng * e, int who) { const q4buf * o = who ? e->mpick_out : e->pick_out; return o && e->drawn[who] ? (const q4draw_out *) (o->host + Q4DRAW_OUT) : NULL; }
const q4draw_out * q4e_draw_again(q4eng * e, int who) { q4be * b = e->b; q4buf * h = who ? e->mhy : e->hy, * o = who ? e->mpick_out : e->pick_out; if (!h || !o || !e->pick_rows || !(who ? e->dpick_valid : e->pick_valid)) return NULL; q4pick_ctrl * pc = (q4pick_ctrl *) h->host; pc->mode = Q4PICK_MODE_DRAW; b->clean(b, h->host, Q4DRAW_OFF + sizeof(q4draw_in)); q4buf * in[2] = { h, e->pick_rows }; void * r = send(e, K_PICK, who ? MTP + 1 : NL, in, 2, &o, 1, 1); if (!r || done(e, &r)) return NULL; b->fresh(b, o->host, Q4PICK_OUT_BYTES); e->armed[who] = 0; e->drawn[who] = 1; const q4draw_out * w = (const q4draw_out *) (o->host + Q4DRAW_OUT); return w->magic == Q4DRAW_MAGIC ? w : NULL; }
const void * q4e_cand(const q4eng * e, int t) { return (e->pick_out && e->pick_valid) ? (const void *) &((const q4pick_out *) e->pick_out->host)->c[t][0] : NULL; }
const void * q4e_dcand(const q4eng * e, int t) { return (e->mpick_out && e->dpick_valid) ? (const void *) &((const q4pick_out *) e->mpick_out->host)->c[t][0] : NULL; }
void q4e_stats(q4eng * e, q4e_stat * s, int reset) { *s = e->st; if (reset) { if (e->dn3_groups > 0) { fprintf(stderr, "[dnex3_stats] groups=%ld calls=%ld (%.2f/grp) early_exits=%ld (%.1f%% of calls) all_hit_groups=%ld (%.1f%% of groups)\n", e->dn3_groups, e->dn3_calls, (double)e->dn3_calls/e->dn3_groups, e->dn3_early, 100.0*e->dn3_early/e->dn3_calls, e->dn3_allhit, 100.0*e->dn3_allhit/e->dn3_groups); e->dn3_groups = e->dn3_calls = e->dn3_early = e->dn3_allhit = 0; } memset(&e->st, 0, sizeof e->st); } }
/* ---- snapshots: per DeltaNet layer the state it would read next, the update that is still pending, three history rows; nine rows of the n-gram block; the attention caches as shared pieces (q4ctx).
 * The CPU writes whole buffers here that programs write too: every line is cleaned at once, none stays dirty */
struct q4snap { int pos, fresh; size_t cap; char * d; q4csnap * c; void * fl; /* ring of the block drafter */ };
const void * q4e_snapdata(const q4snap * s) { return s->d; }
static size_t one_dn(const q4eng * e) { return (size_t) SV * e->b->sbytes + 16384 + 32768 + 16384 + 3 * HRB; }
size_t q4e_snapfixed(const q4eng * e) { size_t n = e->P ? 9 * HRB : 0; for (int l = e->o.first; l <= e->o.last; ++l) n += IS_AT(l) ? 0 : one_dn(e); return n + (e->o.mtp ? q4d_bytes() : 0); }
size_t q4e_snapown(const q4eng * e, const q4snap * s) { return q4e_snapfixed(e) + (s->c ? q4c_snapbytes(s->c) : 0); }
int q4e_snappos(const q4snap * s) { return s->pos; } size_t q4e_snapsum(const q4eng * e, q4snap * const * v, int n) { const q4csnap * t[32]; for (int i = 0; i < n && i < 32; ++i) t[i] = v[i] ? v[i]->c : NULL; return e->cx ? q4c_sum(e->cx, t, n < 32 ? n : 32) : 0; }
void q4e_snapfree(q4snap * s) { if (s) { q4c_drop(s->c); free(s->fl); free(s->d); free(s); } }
q4snap * q4e_save(q4eng * e, q4snap * s) { q4be * b = e->b; if (e->bad || e->words) return NULL; const size_t need = q4e_snapfixed(e); if (!s) s = calloc(1, sizeof *s); if (s->cap < need) { free(s->d); s->d = malloc(need); s->cap = s->d ? need : 0; } if (!s->d) { q4c_drop(s->c); free(s->fl); free(s); return NULL; } if (e->fl) s->fl = q4fl_save(e->fl, s->fl); q4c_drop(s->c); s->c = e->cx ? q4c_save(e->cx) : NULL; s->pos = e->pos; s->fresh = 1; char * p = s->d;
    #define GET(buf, n) do { const char * h_ = (buf); const size_t n_ = (n); b->fresh(b, h_, n_); memcpy(p, h_, n_); p += n_; } while (0)
    for (int l = e->o.first; l <= e->o.last; ++l) { if (IS_AT(l)) continue;
        const dnl * d = &e->d[l]; if (d->fresh) { memset(p, 0, one_dn(e)); p += one_dn(e); continue; } s->fresh = 0; GET(d->S[d->cur]->host, (size_t) SV * b->sbytes); GET((d->nopend ? e->one : d->vD[d->set][d->ver])->host, 16384); GET((d->nopend ? e->zU : d->vU[d->set][d->ver])->host, 32768); GET((d->nopend ? e->zK : d->k[d->set])->host, 16384); GET(d->H->host + (size_t) (d->t - 3) * HRB, 3 * HRB); } if (e->P) GET(e->P->host + (size_t) (e->pt - 9) * HRB, 9 * HRB); if (e->o.mtp) p = q4d_save(e, p); return s; }
int q4e_load(q4eng * e, const q4snap * s, int same) { q4be * b = e->b; const char * p = s->d; e->bad = e->words = e->pick_valid = e->dpick_valid = 0; for (int i = 0; i < 11; ++i) e->kvadd_pos[i] = -1; if (same < 0 || same > s->pos) return 1; if (e->fl) q4fl_load(e->fl, s->fl, s->pos); if (e->cx && (!s->c || q4c_load(e->cx, s->c, same))) return 1;
    #define PUT(buf, n) do { char * h_ = (buf); const size_t n_ = (n); memcpy(h_, p, n_); b->clean(b, h_, n_); p += n_; } while (0)
    for (int l = e->o.first; l <= e->o.last; ++l) { if (IS_AT(l)) { if (s->pos <= q4c_old) q4c_plain(e->cx, CX(l)); continue; }
        dnl * d = &e->d[l]; d->t = 3; d->fresh = s->fresh; d->nopend = 0; if (s->fresh) { memset(d->H->host, 0, 3 * HRB); b->clean(b, d->H->host, 3 * HRB); p += one_dn(e); continue; } PUT(d->S[d->cur]->host, (size_t) SV * b->sbytes); PUT(d->vD[d->set][d->ver]->host, 16384); PUT(d->vU[d->set][d->ver]->host, 32768); PUT(d->k[d->set]->host, 16384); PUT(d->H->host, 3 * HRB); } if (e->P) { PUT(e->P->host, 9 * HRB); e->pt = 9; } if (e->o.mtp) p = q4d_load(e, p, s->pos);
    for (int i = 0; i < CELLS; ++i) ((float *) e->mask->host)[i] = i < s->pos ? 0 : -30000; b->clean(b, e->mask->host, 16384); e->pos = s->pos; return 0; }
int q4e_snapwrite(const q4snap * s, const char * path) { char t[600]; snprintf(t, sizeof t, "%s.part", path); FILE * f = fopen(t, "wb"); if (!f) return 1; const int64_t h[5] = { 0x3151534E41503451, s->pos, s->fresh, (int64_t) s->cap, s->c != NULL }; int bad = fwrite(h, 8, 5, f) != 5 || fwrite(s->d, 1, s->cap, f) != s->cap || (s->c && q4c_write(s->c, f)); const int64_t rn = (int64_t) (s->fl ? q4fl_bytes(s->fl) : 0); bad |= fwrite(&rn, 8, 1, f) != 1 || (rn && fwrite(s->fl, 1, (size_t) rn, f) != (size_t) rn); /* ring of the block drafter */ bad |= fflush(f) || fsync(fileno(f)); bad |= fclose(f) != 0; if (bad) { remove(t); return 1; } return rename(t, path) != 0; }
q4snap * q4e_snapread(const q4eng * e, const char * path) { FILE * f = fopen(path, "rb"); if (!f) return NULL; int64_t h[5]; q4snap * s = NULL; if (fread(h, 8, 5, f) == 5 && h[0] == 0x3151534E41503451 && h[3] == (int64_t) q4e_snapfixed(e) && h[1] >= 0 && h[1] <= Q4_MAXPOS && (s = calloc(1, sizeof *s))) { s->pos = (int) h[1]; s->fresh = (int) h[2]; s->cap = (size_t) h[3]; s->d = malloc(s->cap); if (!s->d || fread(s->d, 1, s->cap, f) != s->cap || (h[4] && !(s->c = q4c_read(e->cx, f)))) { q4e_snapfree(s); s = NULL; } int64_t rn = 0; if (s && fread(&rn, 8, 1, f) == 1 && rn > 0 && rn < 64 << 20 && (s->fl = malloc((size_t) rn))) { if (fread(s->fl, 1, (size_t) rn, f) != (size_t) rn || (int64_t) q4fl_bytes(s->fl) != rn) { free(s->fl); s->fl = NULL; } } } fclose(f); return s; }
void q4e_settokens(q4eng * e, const int32_t * t, int n) { memcpy(e->tok, t, (size_t) n * 4); }
