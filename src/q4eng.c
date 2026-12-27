/* q4eng.c: see q4eng.h */
#include "q4eng.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "q4eng_i.h"
#include "q4w.h"
#include "at_chain_abi.h"
#include "dn_ex_abi.h"
#ifdef Q4_HAS_NPOOL
#include "q4npool.h"
#endif
#define send q4i_send
#define fail q4i_fail
#define done q4i_done
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
#define AL(n) ({ q4buf * z_ = b->alloc(b, (n)); if (!z_) { snprintf(err, errn, "no memory (%zu bytes)", (size_t) (n)); return NULL; } z_; })
#define VW(p, o, n) ({ q4buf * z_ = b->view(b, (p), (o), (n)); if (!z_) { snprintf(err, errn, "no window into a buffer"); return NULL; } z_; })
static void c_put(void * a, int l, int big, const int * p, const uint8_t * const * s, int n) { q4eng * e = a; e->b->places(e->b, l == 10 ? MTP : 4 * l + 3, big, p, s, n); } static void c_clean(void * a, const void * p, size_t n) { q4eng * e = a; e->b->clean(e->b, p, n); } static void c_fresh(void * a, const void * p, size_t n) { q4eng * e = a; e->b->fresh(e->b, p, n); }
/* the cache of the attention layers (q4ctx.h) and the buffers between their two programs */
static int long_open(q4eng * e, char * err, size_t errn) { q4be * b = e->b; static float N[2][11][128]; const float * k[11], * q[11]; float * ks[11] = { 0 }, * vs[11] = { 0 }, * ks2[11] = { 0 }, * vs2[11] = { 0 }; int any = 0; for (int i = 0; i < 11; ++i) { const int l = i == 10 ? MTP : 4 * i + 3; k[i] = N[0][i]; q[i] = N[1][i]; if (!e->a[l].ks) continue; any = 1; ks[i] = (float *) e->a[l].ks->host; vs[i] = (float *) e->a[l].vs->host; if (e->o.blocks && l != MTP) { e->a[l].ks2 = b->alloc(b, 2 * CELLS16 * 4); e->a[l].vs2 = b->alloc(b, 2 * CELLS16 * 4); if (!e->a[l].ks2 || !e->a[l].vs2) { snprintf(err, errn, "no memory"); return 1; } ks2[i] = (float *) e->a[l].ks2->host; vs2[i] = (float *) e->a[l].vs2->host; } if (!e->o.weights) { snprintf(err, errn, "the engine needs the folder of the export"); return 1; } char part[8]; snprintf(part, sizeof part, "L%02d", l); q4wf f; if (q4w_open(&f, e->o.weights, part, err, errn)) return 1; memcpy(N[0][i], q4w_need(&f, "indexer.k_norm", "f32", 128), 512); memcpy(N[1][i], q4w_need(&f, "indexer.q_norm", "f32", 128), 512); q4w_close(&f); } if (!any) return 0;
    const q4c_opts co = { 11, k, q, e->o.threads ? e->o.threads : 4, c_put, c_clean, e, ks, vs, e->o.blocks != 0, ks2, vs2 }; if (!(e->cx = q4c_open(&co, err, errn))) return 1;
    if (b->has_atchain && b->p1_host) {
        const int maxp = getenv("QWEN_ATCHAIN_MAX") ? atoi(getenv("QWEN_ATCHAIN_MAX")) : 16384;
        void * p1h[11] = { 0 }, * cth[11] = { 0 }, * kvh[11] = { 0 };
        const size_t kv_sz = atc_kv_total_bytes(maxp);
        for (int i = 0; i < 11; ++i) {
            const int l = i == 10 ? MTP : 4 * i + 3;
            if (!e->a[l].ks) continue;
            e->a[l].ctrl = b->alloc(b, sizeof(at_chain_ctrl));
            e->a[l].kv   = b->alloc(b, kv_sz);
            if (!e->a[l].ctrl || !e->a[l].kv) { snprintf(err, errn, "no memory for atchain L%d", l); return 1; }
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
    { const char * de = getenv("QWEN_DNEX_EARLY"); e->dnex_early = (de && *de) ? atoi(de) : 1; }
    for (int i = 0; i < 4; ++i) { e->R[i] = AL(65536); e->B[i] = AL(32); e->Hs[i] = AL(ROWB); e->Wt[i] = AL(256); e->Y[i] = AL(YBYTES); e->YE[i] = VW(e->Y[i], 0, 16 * ROWB); }
    e->zR = AL(65536); e->zB = AL(32); e->zE = AL(16 * ROWB); e->zW = AL(128); e->zH = AL(ROWB); e->zS = AL((size_t) SV * b->sbytes); e->one = AL(16384); e->zU = AL(32768); e->zK = AL(16384); for (int i = 0; i < 4096; ++i) ((float *) e->one->host)[i] = 1; b->clean(b, e->one->host, 16384); e->mask = AL(16384); e->cs = AL(512); e->emb = AL(65536); e->inj = AL(ROWB); e->feed = AL(65536);
    for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) { if (l > o->last && l != MTP) continue; e->X[l] = AL(XBYTES); e->Xr[l] = VW(e->X[l], 0, ROWB); e->Xl[l] = VW(e->X[l], LG, 2 * NX * 4); int32_t * c = (int32_t *) (e->X[l]->host + CB); c[18] = ROWB; c[20] = 1; c[22] = WA; c[24] = (int32_t) (b->h256_off & 0xffffffffu); c[25] = (int32_t) (b->h256_off >> 32);
        if (IS_AT(l)) { q4x_table(x, l, (int16_t *) (c + 64)); b->clean(b, c, 1024); atl * a = &e->a[l]; a->ks = AL(32768); a->vs = AL(32768); a->kn = AL(4096); a->vn = AL(4096); a->ik = AL(1024); }
        else { dnl * d = &e->d[l]; if (b->has_dnex) { d->ctrl = AL(sizeof(dnex_ctrl_t)); ((dnex_ctrl_t *) d->ctrl->host)->h256_off = b->h256_off; b->clean(b, &((dnex_ctrl_t *) d->ctrl->host)->words, 64); q4x_table(x, l, ((dnex_ctrl_t *) d->ctrl->host)->tab); } else { q4x_table(x, l, (int16_t *) (c + 64)); } b->clean(b, c, 1024); for (int i = 0; i < 2; ++i) { d->S[i] = AL((size_t) SV * b->sbytes); d->Do[i] = AL(32768); d->Uo[i] = AL(65536); d->k[i] = AL(16384); for (int v = 0; v < 2; ++v) { d->vD[i][v] = VW(d->Do[i], (size_t) v * 16384, 16384); d->vU[i][v] = VW(d->Uo[i], (size_t) v * 32768, 32768); } } d->H = AL(HR * HRB); for (int i = 0; i + 1 < HR; ++i) d->win[i] = VW(d->H, (size_t) i * HRB, 2 * HRB); } }
    if (long_open(e, err, errn)) return NULL; if (o->first <= 1 && o->last >= 1) { e->P = AL(PR * HRB); for (int i = 0; i + 1 < PR; ++i) e->pw[i] = VW(e->P, (size_t) i * HRB, 2 * HRB); } if (o->head) { e->h = AL(ROWB); e->y = AL(2 * VOC * 2); } if (o->mtp && q4d_open(e, err, errn)) return NULL; q4e_reset(e); return e; }
void q4e_reset(q4eng * e) { q4be * b = e->b; e->pos = e->bad = e->words = 0; if (e->cx) q4c_reset(e->cx); for (int i = 0; i < CELLS; ++i) ((float *) e->mask->host)[i] = -30000; b->clean(b, e->mask->host, 16384);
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
    if (!e->o.feed) { float * r = (float *) e->emb->host; for (int t = 0; t < 2; ++t) { if (t < words) { if (e->o.embed(e->o.ctx, two[t], r + t * 8192)) return fail(e, "no embedding row", -1); } else memcpy(r + 8192, r, D * 4); for (int s = 1; s < 4; ++s) memcpy(r + t * 8192 + s * D, r + t * 8192, D * 4); } b->clean(b, r, 65536); }
    int32_t nr[2][16]; if (e->P) { for (int t = 0; t < words; ++t) q4_ngram_rows(e->tok, e->pos + t, nr[t]); if (e->o.ahead) e->o.ahead(e->o.ctx, nr[0], words); }
    e->st.rows_ms += now() - t0; { const double zr_ = now(); float * cs = (float *) e->cs->host; for (int t = 0; t < 2; ++t) for (int i = 0; i < 32; ++i) { const double th = (e->pos + (t < words ? t : 0)) * pow(1e7, -2.0 * i / 64); cs[t * 64 + i] = (float) cos(th); cs[t * 64 + 32 + i] = (float) sin(th); } b->clean(b, cs, 512); e->st.rope_ms += now() - zr_; }
    void * re = NULL; q4buf * res = e->emb, * bb = e->zB, * E = e->zE, * w = e->zW, * sh = e->zH;
    for (int l = e->o.first; l <= e->o.last; ++l) { const int n1 = (l + 1) & 3; if (e->o.feed) { float * r = (float *) e->feed->host; for (int t = 0; t < 2; ++t) memcpy(r + t * 8192, e->o.feed(e->o.ctx, l, t < words ? t : 0), HRB); b->clean(b, r, 65536); res = e->feed; bb = e->zB; E = e->zE; w = e->zW; sh = e->zH; }
        if (l == 1) { const double z_ = now(); float * n_ = (float *) e->inj->host; for (int t = 0; t < words; ++t) if (e->o.ngram(e->o.ctx, nr[t], n_ + t * D)) return fail(e, "no n-gram rows", -1); if (words < 2) memcpy(n_ + D, n_, D * 4); b->clean(b, n_, ROWB); e->st.rows_ms += now() - z_;
            q4buf * in[9] = { res, bb, E, w, sh, e->inj, e->pw[e->pt - 9], e->pw[e->pt - 6], e->pw[e->pt - 3] }, * out[2] = { e->R[3], e->pw[e->pt] }; void * r = send(e, K_PLE, 1, in, 9, out, 2, words); if (done(e, &re) || !r || done(e, &r)) return fail(e, "n-gram block failed", 1); res = e->R[3]; bb = e->zB; E = e->zE; w = e->zW; sh = e->zH; }      /* R[3] is free here: layer 0 wrote R[1] */
        int32_t * c = (int32_t *) (e->X[l]->host + CB);
        q4buf * lo[5] = { e->Xl[l], e->Xr[l], e->R[n1], e->B[n1], e->Hs[n1] };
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
                if (e->dnex_early == 1) usleep(550);
                const volatile uint32_t * sp = &meta->seq;
                int late = 0;
                for (int iter = 1; ; ++iter) {
                    b->fresh(b, meta, 64);
                    if (*sp == dc->seq) break;
                    if (!(iter & 63) && now() - zw > 20.0) { late = 1; break; }
                    __asm__ volatile("yield");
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
        if (e->again[l] || c[20] != words) { c[16] = 0; c[20] = words; e->again[l] = 0; b->clean(b, c, 128); }
        void * r; int split = 0;
        if (IS_AT(l) && e->pos + words > q4c_old) { q4buf * in[5] = { res, bb, E, w, sh }; split = 1; if (q4i_at(e, l, in, e->cs, e->pos, words, lo, &r)) return fail(e, "attention failed", l); }
        else if (IS_AT(l)) { atl * a = &e->a[l]; q4buf * in[9] = { res, bb, E, w, sh, e->cs, a->ks, a->vs, e->mask }, * out[8] = { lo[0], lo[1], lo[2], lo[3], lo[4], a->kn, a->vn, a->ik }; r = send(e, K_AT, l, in, 9, out, 8, words); }
        else { dnl * d = &e->d[l]; const int k = d->set ^ 1; q4buf * in[12] = { res, bb, E, w, sh, d->win[d->t - 3], d->win[d->t - 2], d->win[d->t - 1], d->fresh ? e->zS : d->S[d->cur], d->fresh || d->nopend ? e->one : d->vD[d->set][d->ver], d->fresh || d->nopend ? e->zU : d->vU[d->set][d->ver], d->fresh || d->nopend ? e->zK : d->k[d->set] }, * out[10] = { lo[0], lo[1], lo[2], lo[3], lo[4], d->S[d->cur ^ 1], d->Do[k], d->Uo[k], d->k[k], d->win[d->t] }; r = send(e, K_DN, l, in, 12, out, 10, words); }
        if (!r && !split) return fail(e, "layer not started", l); void * rx = send(e, K_EX, l, &e->X[l], 1, &e->Y[l & 3], 1, words); if (!rx) return fail(e, "experts not started", l); if (done(e, &r)) return fail(e, "layer failed", l); if (IS_AT(l) && split && e->atchain_max_pools && e->a[l].ctrl && q4c_chain_split(e->cx, CX(l))) return fail(e, "atchain split overflow (unexpected)", l); if (done(e, &re)) return fail(e, "experts of the layer before failed", l); re = rx;
        const double zrt_ = now();
        const float * lg = (const float *) e->Xl[l]->host; int id[16], row[16]; b->fresh(b, lg, 2 * NX * 4); const int n = q4_choose(lg, words, id, (float *) e->Wt[n1]->host); b->clean(b, e->Wt[n1]->host, 128); const int m = q4x_need(e->x, l, id, n, row);
        e->st.route_ms += now() - zrt_;
        if (m) { if (done(e, &re)) return fail(e, "experts failed", l); { const double z_ = now(); if (q4x_ready(e->x)) return fail(e, "experts not readable", l); e->st.load_ms += now() - z_; } for (int i = 0; i < m; ++i) c[i] = q4x_slot(e->x, l, id[row[i]]) | row[i] << 16; c[16] = m; b->clean(b, c, 128); re = send(e, K_EX, l, &e->X[l], 1, &e->Y[l & 3], 1, words); if (!re) return fail(e, "missing experts not started", l); e->again[l] = 1; ++e->st.second; }
        res = e->R[n1]; bb = e->B[n1]; E = e->YE[l & 3]; w = e->Wt[n1]; sh = e->Hs[n1];
        if (e->o.see) { if (done(e, &re)) return fail(e, "experts failed", l); b->fresh(b, res->host, 65536); b->fresh(b, bb->host, 32); b->fresh(b, sh->host, ROWB); b->fresh(b, E->host, 16 * ROWB); b->fresh(b, e->Xr[l]->host, ROWB); e->o.see(e->o.ctx, l, words, lg, (const float *) e->Xr[l]->host, (const float *) res->host, (const float *) bb->host, (const float *) sh->host, (const float *) E->host, (const float *) w->host, id, n); } }
    e->lres = res; e->lb = bb; e->lE = E; e->lw = w; e->lsh = sh; e->llive = 1;
    if (e->o.head) { q4buf * in[5] = { res, bb, E, w, sh }, * out[2] = { e->h, e->y }; if (e->o.feed) { float * r = (float *) e->feed->host; for (int t = 0; t < 2; ++t) memcpy(r + t * 8192, e->o.feed(e->o.ctx, NL, t < words ? t : 0), HRB); b->clean(b, r, 65536); in[0] = e->feed; in[1] = e->zB; in[2] = e->zE; in[3] = e->zW; in[4] = e->zH; } void * r = send(e, K_HM, NL, in, 5, out, 1, words), * r2 = r ? send(e, K_HO, NL, &e->h, 1, &e->y, 1, words) : NULL; if (!r2 || done(e, &re) || done(e, &r) || done(e, &r2)) return fail(e, "head failed", NL); b->fresh(b, e->h->host, ROWB); b->fresh(b, e->y->host, 2 * VOC * 2); }
    else if (done(e, &re)) return fail(e, "experts failed", e->o.last); ++e->st.passes; e->st.ms += now() - t0; return 0; }
void q4e_cells(q4eng * e, int l, int first, int n, const float * kn, const float * vn, const float * ik) { q4c_add(e->cx, CX(l), first, n, kn, vn, ik); if (l != MTP && first + n <= q4c_old) q4c_plain(e->cx, CX(l)); }
/* ---- attention in two programs ---- */
int q4i_post(q4eng * e, int l, int n, const sbuf * s, q4buf ** out, void ** r) { q4be * b = e->b; atl * a = &e->a[l]; q4buf * in[10] = { s->in[0], s->in[1], s->in[2], s->in[3], s->in[4], s->in[5], a->ks, a->vs, e->lmask, e->lom }; *r = NULL;
    for (int at = 0; at < n;) { const int k = q4c_live(e->cx, CX(l), 0, 2, at, n - at, (float *) e->lmask->host, (float *) e->lom->host), whole = !at && k == n; void * q = q4i_send(e, K_APOST, l, in, 10, whole ? out : e->xo, 5, n); if (!q) return 1; if (whole) { *r = q; return 0; } if (q4i_done(e, &q)) return 1;
        static const size_t R[5] = { NX * 4, D * 4, 4 * D * 4, 16, D * 4 }; for (int i = 0; i < 5; ++i) { const char * f = e->xo[i]->host + (size_t) at * R[i]; char * t = out[i]->host + (size_t) at * R[i]; b->fresh(b, f, (size_t) k * R[i]); memcpy(t, f, (size_t) k * R[i]); b->clean(b, t, (size_t) k * R[i]); } at += k; } return 0; }
/* early look: the caller stays awake and watches the results themselves (index queries and keys: 80 cache lines, marked with a number that no program writes) instead of sleeping until the driver reports the end. 0 = all there */
enum { MARK = 0x7FC1A5E3 }; static void mark(q4be * b, q4buf * x) { b->fresh(b, x->host, x->size); for (size_t i = 0; i < x->size / 4; i += 16) { ((int32_t *) x->host)[i] = MARK; ((int32_t *) x->host)[i + 15] = MARK; } b->clean(b, x->host, x->size); }
static int look(q4be * b, const q4buf * x, size_t n, double until) { for (size_t i = 0; i < n / 4; i += 16) { const volatile int32_t * p = (const int32_t *) x->host + i; for (int k = 1; p[0] == MARK || p[15] == MARK; ++k) { b->fresh(b, (const void *) p, 64); if (!(k & 63) && now() > until) return 1; } } return 0; }
void q4e_early(q4eng * e, int on) { e->early = on; }
int q4i_at(q4eng * e, int l, q4buf ** in, q4buf * cs, int first, int n, q4buf ** out, void ** r) { q4be * b = e->b; atl * a = &e->a[l];
    if (e->atchain_max_pools && a->ctrl && a->kv && first + n <= e->atchain_max_pools * 4) {
        q4c_chain_prep(e->cx, CX(l), first, n);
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
int q4e_accept(q4eng * e, int n) { q4be * b = e->b; if (e->bad || n < 1 || n > e->words) return 1; const double z_ = now();
    for (int l = e->o.first; l <= e->o.last; ++l) if (IS_AT(l)) { atl * a = &e->a[l]; b->fresh(b, a->kn->host, 4096); b->fresh(b, a->vn->host, 4096); b->fresh(b, a->ik->host, 1024); q4e_cells(e, l, e->pos, n, (const float *) a->kn->host, (const float *) a->vn->host, (const float *) a->ik->host); }
        else { dnl * d = &e->d[l]; d->cur ^= 1; d->set ^= 1; d->ver = n - 1; d->fresh = d->nopend = 0; d->t += n; if (d->t + 2 > HR) { b->fresh(b, d->H->host + (size_t) (d->t - 3) * HRB, 3 * HRB); memcpy(d->H->host, d->H->host + (size_t) (d->t - 3) * HRB, 3 * HRB); b->clean(b, d->H->host, 3 * HRB); d->t = 3; } }
    if (e->P) { e->pt += n; if (e->pt + 2 > PR) { b->fresh(b, e->P->host + (size_t) (e->pt - 9) * HRB, 9 * HRB); memcpy(e->P->host, e->P->host + (size_t) (e->pt - 9) * HRB, 9 * HRB); b->clean(b, e->P->host, 9 * HRB); e->pt = 9; } }
    if (e->pos + n <= CELLS) { for (int t = 0; t < n; ++t) ((float *) e->mask->host)[e->pos + t] = 0; b->clean(b, (float *) e->mask->host + e->pos, (size_t) n * 4); } e->pos += n; e->words = 0; e->ln = n; e->st.accept_ms += now() - z_; return 0; }
const float * q4e_h(q4eng * e, int t) { return (const float *) e->h->host + t * D; } const uint16_t * q4e_filter(q4eng * e, int t) { return (const uint16_t *) e->y->host + (size_t) t * VOC; }
void q4e_stats(q4eng * e, q4e_stat * s, int reset) { *s = e->st; if (reset) memset(&e->st, 0, sizeof e->st); }
/* ---- snapshots: per DeltaNet layer the state it would read next, the update that is still pending, three history rows; nine rows of the n-gram block; the attention caches as shared pieces (q4ctx).
 * The CPU writes whole buffers here that programs write too: every line is cleaned at once, none stays dirty */
struct q4snap { int pos, fresh; size_t cap; char * d; q4csnap * c; };
const void * q4e_snapdata(const q4snap * s) { return s->d; }
static size_t one_dn(const q4eng * e) { return (size_t) SV * e->b->sbytes + 16384 + 32768 + 16384 + 3 * HRB; }
size_t q4e_snapfixed(const q4eng * e) { size_t n = e->P ? 9 * HRB : 0; for (int l = e->o.first; l <= e->o.last; ++l) n += IS_AT(l) ? 0 : one_dn(e); return n + (e->o.mtp ? q4d_bytes() : 0); }
size_t q4e_snapown(const q4eng * e, const q4snap * s) { return q4e_snapfixed(e) + (s->c ? q4c_snapbytes(s->c) : 0); }
int q4e_snappos(const q4snap * s) { return s->pos; } size_t q4e_snapsum(const q4eng * e, q4snap * const * v, int n) { const q4csnap * t[32]; for (int i = 0; i < n && i < 32; ++i) t[i] = v[i] ? v[i]->c : NULL; return e->cx ? q4c_sum(e->cx, t, n < 32 ? n : 32) : 0; }
void q4e_snapfree(q4snap * s) { if (s) { q4c_drop(s->c); free(s->d); free(s); } }
q4snap * q4e_save(q4eng * e, q4snap * s) { q4be * b = e->b; if (e->bad || e->words) return NULL; const size_t need = q4e_snapfixed(e); if (!s) s = calloc(1, sizeof *s); if (s->cap < need) { free(s->d); s->d = malloc(need); s->cap = s->d ? need : 0; } if (!s->d) { q4c_drop(s->c); free(s); return NULL; } q4c_drop(s->c); s->c = e->cx ? q4c_save(e->cx) : NULL; s->pos = e->pos; s->fresh = 1; char * p = s->d;
    #define GET(buf, n) do { const char * h_ = (buf); const size_t n_ = (n); b->fresh(b, h_, n_); memcpy(p, h_, n_); p += n_; } while (0)
    for (int l = e->o.first; l <= e->o.last; ++l) { if (IS_AT(l)) continue;
        const dnl * d = &e->d[l]; if (d->fresh) { memset(p, 0, one_dn(e)); p += one_dn(e); continue; } s->fresh = 0; GET(d->S[d->cur]->host, (size_t) SV * b->sbytes); GET((d->nopend ? e->one : d->vD[d->set][d->ver])->host, 16384); GET((d->nopend ? e->zU : d->vU[d->set][d->ver])->host, 32768); GET((d->nopend ? e->zK : d->k[d->set])->host, 16384); GET(d->H->host + (size_t) (d->t - 3) * HRB, 3 * HRB); } if (e->P) GET(e->P->host + (size_t) (e->pt - 9) * HRB, 9 * HRB); if (e->o.mtp) p = q4d_save(e, p); return s; }
int q4e_load(q4eng * e, const q4snap * s, int same) { q4be * b = e->b; const char * p = s->d; e->bad = e->words = 0; if (same < 0 || same > s->pos) return 1; if (e->cx && (!s->c || q4c_load(e->cx, s->c, same))) return 1;
    #define PUT(buf, n) do { char * h_ = (buf); const size_t n_ = (n); memcpy(h_, p, n_); b->clean(b, h_, n_); p += n_; } while (0)
    for (int l = e->o.first; l <= e->o.last; ++l) { if (IS_AT(l)) { if (s->pos <= q4c_old) q4c_plain(e->cx, CX(l)); continue; }
        dnl * d = &e->d[l]; d->t = 3; d->fresh = s->fresh; d->nopend = 0; if (s->fresh) { memset(d->H->host, 0, 3 * HRB); b->clean(b, d->H->host, 3 * HRB); p += one_dn(e); continue; } PUT(d->S[d->cur]->host, (size_t) SV * b->sbytes); PUT(d->vD[d->set][d->ver]->host, 16384); PUT(d->vU[d->set][d->ver]->host, 32768); PUT(d->k[d->set]->host, 16384); PUT(d->H->host, 3 * HRB); } if (e->P) { PUT(e->P->host, 9 * HRB); e->pt = 9; } if (e->o.mtp) p = q4d_load(e, p, s->pos);
    for (int i = 0; i < CELLS; ++i) ((float *) e->mask->host)[i] = i < s->pos ? 0 : -30000; b->clean(b, e->mask->host, 16384); e->pos = s->pos; return 0; }
int q4e_snapwrite(const q4snap * s, const char * path) { char t[600]; snprintf(t, sizeof t, "%s.part", path); FILE * f = fopen(t, "wb"); if (!f) return 1; const int64_t h[5] = { 0x3151534E41503451, s->pos, s->fresh, (int64_t) s->cap, s->c != NULL }; int bad = fwrite(h, 8, 5, f) != 5 || fwrite(s->d, 1, s->cap, f) != s->cap || (s->c && q4c_write(s->c, f)); bad |= fclose(f) != 0; if (bad) { remove(t); return 1; } return rename(t, path) != 0; }
q4snap * q4e_snapread(const q4eng * e, const char * path) { FILE * f = fopen(path, "rb"); if (!f) return NULL; int64_t h[5]; q4snap * s = NULL; if (fread(h, 8, 5, f) == 5 && h[0] == 0x3151534E41503451 && h[3] == (int64_t) q4e_snapfixed(e) && h[1] >= 0 && h[1] <= Q4_MAXPOS && (s = calloc(1, sizeof *s))) { s->pos = (int) h[1]; s->fresh = (int) h[2]; s->cap = (size_t) h[3]; s->d = malloc(s->cap); if (!s->d || fread(s->d, 1, s->cap, f) != s->cap || (h[4] && !(s->c = q4c_read(f)))) { q4e_snapfree(s); s = NULL; } } fclose(f); return s; }
void q4e_settokens(q4eng * e, const int32_t * t, int n) { memcpy(e->tok, t, (size_t) n * 4); }
