/* q4draft.c: the drafter (MTP block, PROGRAMS.md 5c): guesses the word after next. Word k goes in as [what layer 39 left behind for word k - 1 ; embedding of word k], position k, cell k (cell 0 stays a hole, and so do words that went by while the drafter was off).
 * So the cell of the last accepted word can only be made when the word behind it is known: until then the last pass is "not fed" (lfed = 0) and its output buffers, or a copy of them, are kept. */
#include "q4eng.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "q4eng_i.h"
#include "q4rows.h"
#include "q4npu_ops.h"
#include "at_chain_abi.h"
#include "dn_ex_abi.h"
#define DMAXSZ(a, b) ((size_t)(a) > (size_t)(b) ? (size_t)(a) : (size_t)(b))
enum { DR = 8192 };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int q4d_open(q4eng * e, char * err, size_t errn) { q4be * b = e->b; struct { q4buf ** p; size_t n; } A[] = { { &e->mR[0], 65536 }, { &e->mR[1], 65536 }, { &e->mB, 32 }, { &e->mS, ROWB }, { &e->mW, 128 }, { &e->mY, YBYTES }, { &e->mI, 65536 } };
    for (size_t i = 0; i < sizeof A / sizeof *A; ++i) if (!(*A[i].p = b->alloc(b, A[i].n))) { snprintf(err, errn, "no memory for the drafter (%zu bytes)", A[i].n); return 1; }
    if (e->prep_out) { e->me = b->view(b, e->prep_out, Q4PREP_OUT_ME, ROWB); e->mcs = b->view(b, e->prep_out, Q4PREP_OUT_MCS, 512); }
    else { e->me = b->alloc(b, ROWB); e->mcs = b->alloc(b, 512); }
    if (e->pick_rows) {
        e->mhy       = b->alloc(b, DMAXSZ(Q4PICK_HY_BYTES,  b->op_min_in0));
        e->mpick_out = b->alloc(b, DMAXSZ(Q4PICK_OUT_BYTES, b->op_min_out));
        e->mh = e->mhy ? b->view(b, e->mhy, Q4PICK_H_OFF, ROWB) : NULL;
        e->my = e->mhy ? b->view(b, e->mhy, Q4PICK_Y_OFF, 2 * VOC * 2) : NULL;
    } else {
        e->mh = b->alloc(b, ROWB); e->my = b->alloc(b, 2 * VOC * 2);
    }
    if (!e->me || !e->mcs || !e->mh || !e->my || !(e->mYE = b->view(b, e->mY, 0, 16 * ROWB)) || !(e->mYWt = b->view(b, e->mY, 0x40000, 256))) { snprintf(err, errn, "no window into a buffer"); return 1; } e->last = calloc(2 * DR, 4); e->dron = 1; return 0; }
int q4e_has_drafter(const q4eng * e) { return e->o.mtp; } void q4e_drafter(q4eng * e, int on) { e->dron = on && e->o.mtp; }
void q4d_reset(q4eng * e) { e->ln = e->lfed = e->llive = e->lpos = 0; }
/* residual behind the last layer with its experts, in plain numbers: res + 2 sigmoid(b) (sum w E + sh) for each of the four streams */
void q4d_hold(q4eng * e) { q4be * b = e->b; if (!e->o.mtp || !e->llive || !e->ln || e->lfed) return; const float * res = (const float *) e->lres->host, * bb = (const float *) e->lb->host, * E = (const float *) e->lE->host, * w = (const float *) e->lw->host, * sh = (const float *) e->lsh->host; b->fresh(b, res, 65536); b->fresh(b, bb, 32); b->fresh(b, E, 16 * ROWB); b->fresh(b, sh, ROWB);
    for (int t = 0; t < e->ln; ++t) { float y[D]; memcpy(y, sh + t * D, sizeof y); for (int j = 0; j < 16; ++j) { const float k = w[t * 16 + j], * x = E + (2 * j + t) * D; if (k != 0) for (int i = 0; i < D; ++i) y[i] += k * x[i]; } for (int s = 0; s < 4; ++s) { const float k = 2.0f / (1.0f + expf(-bb[t * 4 + s])); for (int i = 0; i < D; ++i) e->last[t * DR + s * D + i] = res[t * DR + s * D + i] + k * y[i]; } } e->llive = 0; }
/* embeddings, angles, inputs of the first program for the n words of the last pass */
static int front(q4eng * e, int n, int32_t next, q4buf ** in) { q4be * b = e->b;
    if (e->prep_in && e->o.embed == q4r_embed && e->o.ctx != NULL) {
        uint8_t * eraw = (uint8_t *) (e->prep_in->host + Q4PREP_EMB_RAW);
        for (int t = 0; t < n; ++t)
            if (q4r_embed_raw(e->o.ctx, t + 1 < n ? e->tok[e->lpos + t + 1] : next, eraw + (size_t) t * 2056)) return q4i_fail(e, "no embedding row", MTP);
        b->clean(b, eraw, (size_t) n * 2056);
        q4prep_ctrl * pc = (q4prep_ctrl *) e->prep_in->host;
        *pc = (q4prep_ctrl) {
            .mode = Q4P_EMBED | Q4P_ROPE, .words = (uint32_t) n,
            .pos = { (uint32_t) (e->lpos + 1), (uint32_t) (e->lpos + (n > 1 ? 2 : 1)) },
            .emb_streams = 1, .out_emb_off = Q4PREP_OUT_ME, .out_cs_off = Q4PREP_OUT_MCS,
        };
        b->clean(b, pc, sizeof *pc);
        q4buf * pin[2] = { e->prep_in, e->mask };
        void * rp = q4i_send(e, K_PREP, MTP, pin, 2, &e->prep_out, 1, n);
        if (!rp || q4i_done(e, &rp)) return q4i_fail(e, "drafter prep failed", MTP);
    } else {
        float * m = (float *) e->me->host, * cs = (float *) e->mcs->host;
        for (int t = 0; t < 2; ++t) { const int q = t < n ? t : 0; if (e->o.embed(e->o.ctx, q + 1 < n ? e->tok[e->lpos + q + 1] : next, m + t * D)) return q4i_fail(e, "no embedding row", MTP); for (int i = 0; i < 32; ++i) { const double th = (e->lpos + q + 1) * pow(1e7, -2.0 * i / 64); cs[t * 64 + i] = (float) cos(th); cs[t * 64 + 32 + i] = (float) sin(th); } } b->clean(b, m, ROWB); b->clean(b, cs, 512);
    }
    if (e->llive) { in[0] = e->lres; in[1] = e->lb; in[2] = e->lE; in[3] = e->lw; in[4] = e->lsh; } else { float * r = (float *) e->mI->host; for (int t = 0; t < 2; ++t) memcpy(r + t * DR, e->last + (t < n ? t : 0) * DR, DR * 4); b->clean(b, r, 65536); in[0] = e->mI; in[1] = e->zB; in[2] = e->zE; in[3] = e->zW; in[4] = e->zH; } in[5] = e->me; return 0; }
void q4d_gap(q4eng * e, int to) { const int w = q4c_words(e->cx, CX(MTP)); if (w < to) q4c_add(e->cx, CX(MTP), w, to - w, NULL, NULL, NULL); }
static int layer_ex(q4eng * e, int n, int run_ex, void ** r0, q4buf ** i0, void ** r1) { q4d_gap(e, e->lpos + 1); q4buf * in[5] = { e->mR[0], e->zB, e->zE, e->zW, e->zH }, * out[5] = { e->Xl[MTP], e->Xr[MTP], e->mR[1], e->mB, e->mS }; *r0 = q4i_send(e, K_MF, MTP, i0, 6, e->mR, 1, n); return !*r0 || q4i_at_ex(e, MTP, in, e->mcs, e->lpos + 1, n, run_ex, out, r1); }
static int layer(q4eng * e, int n, void ** r0, q4buf ** i0, void ** r1) { return layer_ex(e, n, 0, r0, i0, r1); }
static void keep(q4eng * e, int n) { if (e->kvadd_in) { const int mtp = MTP; if (!q4i_kvadd(e, &mtp, 1, e->lpos + 1, n)) { e->lfed = 1; return; } } q4be * b = e->b; atl * a = &e->a[MTP]; b->fresh(b, a->kn->host, 4096); b->fresh(b, a->vn->host, 4096); b->fresh(b, a->ik->host, 1024); q4e_cells(e, MTP, e->lpos + 1, n, (const float *) a->kn->host, (const float *) a->vn->host, (const float *) a->ik->host); e->lfed = 1; }
int q4d_fill(q4eng * e, int32_t next) { if (!e->o.mtp || !e->dron || !e->ln || e->lfed) return 0; if (e->bad) return 1; const double t0 = now(); const q4e_stat was = e->st; q4buf * i0[6]; void * r0; if (front(e, e->ln, next, i0)) return 1; void * r1; if (layer(e, e->ln, &r0, i0, &r1) || q4i_done(e, &r0) || q4i_done(e, &r1)) return q4i_fail(e, "drafter failed", MTP); keep(e, e->ln); const long k = was.fills + 1; e->st = was; e->st.fills = k; e->st.draft_ms += now() - t0; return 0; }
int q4e_draft(q4eng * e, int n, int32_t next) { q4be * b = e->b; if (e->bad || !e->o.mtp || !e->dron) return 1; const int take = e->words > 0; if (take ? n < 1 || n > e->words : !e->ln || e->lfed) return 1; if (!take) n = e->ln; const double t0 = now(); const q4e_stat was = e->st; q4buf * i0[6]; if (front(e, n, next, i0)) return 1;
    int32_t * c = (int32_t *) (e->X[MTP]->host + CB);
    atl * am = &e->a[MTP];
    const int dpos = e->lpos + 1;
    const int use_atex = b->has_atex && e->atchain_max_pools && am->ctrl && am->kv && dpos + n <= e->atchain_max_pools * 4 && ((dpos + n <= 65536) ? (b->has_atex & 2) : (b->has_atex & 1));
    q4buf * de_buf = e->mYE, * dw_buf = e->mW;
    if (use_atex) {
        void * r0, * r1;
        if (layer_ex(e, n, 1, &r0, i0, &r1)) return q4i_fail(e, "drafter atex not started", MTP);
        if (take && q4e_accept(e, n)) return 1;
        if (q4i_done(e, &r0) || q4i_done(e, &r1)) return q4i_fail(e, "drafter atex failed", MTP);
        dnex_meta_t * meta = (dnex_meta_t *) (am->ex_wt->host + ATC_EX_META_OFF);
        b->fresh(b, meta, 64);
        int id[16], row[16]; const int m = (int) meta->n_total;
        for (int i = 0; i < m; ++i) id[i] = meta->id[i];
        const int k = q4x_need(e->x, MTP, id, m, row); keep(e, n);
        if (k) { if (q4x_ready(e->x)) return q4i_fail(e, "experts not readable", MTP); for (int i = 0; i < k; ++i) c[i] = q4x_slot(e->x, MTP, id[row[i]]) | row[i] << 16; c[16] = k; c[20] = n; c[26] = 0; b->clean(b, c, 128); e->again[MTP] = 1; void * rx = q4i_send(e, K_EX, MTP, &e->X[MTP], 1, &am->ex_Y, 1, n); if (!rx || q4i_done(e, &rx)) return q4i_fail(e, "missing experts of the drafter failed", MTP); }
        de_buf = am->ex_YE; dw_buf = am->ex_wt;
    } else if (b->has_exwt) {
        if (++e->dnex_seq == DNEX_MARK || !e->dnex_seq) ++e->dnex_seq;
        const uint32_t seq = e->dnex_seq;
        c[16] = 0; c[20] = n; c[26] = (int32_t) seq; e->again[MTP] = 0; b->clean(b, c, 128);
        dnex_meta_t * meta = (dnex_meta_t *) (e->mYWt->host + DNEX_META_OFF); meta->seq = DNEX_MARK; b->clean(b, meta, 64);
        void * r0, * r1, * rx = layer(e, n, &r0, i0, &r1) ? NULL : q4i_send(e, K_EX, MTP, &e->X[MTP], 1, &e->mY, 1, n); if (!rx) return q4i_fail(e, "drafter not started", MTP);
        if (take && q4e_accept(e, n)) return 1;
        if (q4i_done(e, &r0) || q4i_done(e, &r1) || q4i_done(e, &rx)) return q4i_fail(e, "drafter failed", MTP);
        b->fresh(b, meta, 64);
        int id[16], row[16]; const int m = (int) meta->n_total;
        for (int i = 0; i < m; ++i) id[i] = meta->id[i];
        const int k = q4x_need(e->x, MTP, id, m, row); keep(e, n);
        if (k) { if (q4x_ready(e->x)) return q4i_fail(e, "experts not readable", MTP); for (int i = 0; i < k; ++i) c[i] = q4x_slot(e->x, MTP, id[row[i]]) | row[i] << 16; c[16] = k; c[26] = 0; b->clean(b, c, 128); e->again[MTP] = 1; rx = q4i_send(e, K_EX, MTP, &e->X[MTP], 1, &e->mY, 1, n); if (!rx || q4i_done(e, &rx)) return q4i_fail(e, "missing experts of the drafter failed", MTP); }
        de_buf = e->mYE; dw_buf = e->mYWt;
    } else {
        if (e->again[MTP] || c[20] != n || c[26] != 0) { c[16] = 0; c[20] = n; c[26] = 0; e->again[MTP] = 0; b->clean(b, c, 128); } void * r0, * r1, * rx = layer(e, n, &r0, i0, &r1) ? NULL : q4i_send(e, K_EX, MTP, &e->X[MTP], 1, &e->mY, 1, n); if (!rx) return q4i_fail(e, "drafter not started", MTP);
        if (take && q4e_accept(e, n)) return 1; if (q4i_done(e, &r0) || q4i_done(e, &r1)) return q4i_fail(e, "drafter failed", MTP); const float * lg = (const float *) e->Xl[MTP]->host; int id[16], row[16]; b->fresh(b, lg, 2 * NX * 4); const int m = q4_choose(lg, n, id, (float *) e->mW->host); b->clean(b, e->mW->host, 128); const int k = q4x_need(e->x, MTP, id, m, row); keep(e, n); if (q4i_done(e, &rx)) return q4i_fail(e, "experts of the drafter failed", MTP);
        if (k) { if (q4x_ready(e->x)) return q4i_fail(e, "experts not readable", MTP); for (int i = 0; i < k; ++i) c[i] = q4x_slot(e->x, MTP, id[row[i]]) | row[i] << 16; c[16] = k; c[26] = 0; b->clean(b, c, 128); e->again[MTP] = 1; rx = q4i_send(e, K_EX, MTP, &e->X[MTP], 1, &e->mY, 1, n); if (!rx || q4i_done(e, &rx)) return q4i_fail(e, "missing experts of the drafter failed", MTP); }
    }
    e->dpick_valid = 0;
    q4buf * i2[5] = { e->mR[1], e->mB, de_buf, dw_buf, e->mS }; void * r2 = q4i_send(e, K_HM, MTP + 1, i2, 5, &e->mh, 1, n), * r3 = r2 ? q4i_send(e, K_HO, MTP + 1, &e->mh, 1, &e->my, 1, n) : NULL;
    if (!r3 || q4i_done(e, &r2) || q4i_done(e, &r3)) return q4i_fail(e, "head of the drafter failed", MTP);
    if (e->pick_rows) {
        if (q4i_pick_run(e, e->mhy, e->mpick_out, MTP + 1, n)) return q4i_fail(e, "pick of the drafter failed", MTP);
        e->dpick_valid = 1;
    } else {
        b->fresh(b, e->mh->host, ROWB); b->fresh(b, e->my->host, 2 * VOC * 2);
    }
    const double acc = e->st.accept_ms; const long d = was.drafts + 1; e->st = was; e->st.accept_ms = acc; e->st.drafts = d; e->st.draft_ms += now() - t0; return 0; }      /* its calls and waits are not mixed with those of the passes */
int q4e_drow(const q4eng * e) { return e->ln - 1; } const float * q4e_dh(q4eng * e, int t) { return (const float *) e->mh->host + t * D; } const uint16_t * q4e_dfilter(q4eng * e, int t) { return (const uint16_t *) e->my->host + (size_t) t * VOC; }
/* ---- snapshots: the words that are not fed yet (its cells are in q4ctx) */
size_t q4d_bytes(void) { return 4 + 2 * DR * 4; }
char * q4d_save(q4eng * e, char * p) { memset(p, 0, q4d_bytes()); int32_t k = e->dron && !e->lfed ? e->ln : 0; if (k) q4d_hold(e); memcpy(p, &k, 4); memcpy(p + 4, e->last, (size_t) k * DR * 4); return p + q4d_bytes(); }
const char * q4d_load(q4eng * e, const char * p, int n) { int32_t k; memcpy(&k, p, 4); memcpy(e->last, p + 4, 2 * DR * 4); e->ln = k; e->lpos = n - k; e->lfed = !k; e->llive = 0; return p + q4d_bytes(); }
