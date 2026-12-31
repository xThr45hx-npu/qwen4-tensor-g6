/* q4eng_i.h: inside of the engine, for q4eng.c, q4draft.c and q4prompt.c */
#pragma once
#include "q4eng.h"
#include "q4ctx.h"
enum { HR = 19, HRB = 8192 * 4, PR = 25, SV = 16 * 128 * 256 };      /* rows of a history ring: the first 3 (9) are written by the CPU only, the others by the programs only (PROGRAMS.md, trap 2) */
typedef struct { q4buf * S[2], * Do[2], * Uo[2], * k[2], * vD[2][2], * vU[2][2], * H, * win[HR], * ctrl; int cur, set, ver, fresh, nopend, t; } dnl;      /* fresh: start of a text; nopend: S[cur] already holds every accepted word (after a prompt) */
typedef struct { q4buf * ks, * vs, * kn, * vn, * ik, * ks2, * vs2, * ctrl, * kv, * ex_wt, * ex_Y, * ex_YE; } atl;      /* the cache itself: q4ctx */
#define CX(l) ((l) == MTP ? 10 : (l) / 4)      /* attention layer -> its number in q4ctx */
typedef struct { q4buf * in[6], * iq; } sbuf;      /* between the two attention programs: r0 w1 qh gz kn vn; index queries */
struct q4eng { q4e_opts o; q4be * b; q4x * x; q4buf * X[NL + 1], * Xr[NL + 1], * Xl[NL + 1], * R[4], * B[4], * Hs[4], * Wt[4], * Y[4], * YE[4], * YWt[4], * zR, * zB, * zE, * zW, * zH, * zS, * one, * zU, * zK, * mask, * cs, * emb, * P, * pw[PR], * h, * y, * inj, * feed; dnl d[NL]; atl a[NL + 1]; int pt, pos, words, bad; int32_t tok[Q4_MAXPOS + 8]; q4ctx * cx; sbuf sb; q4buf * lmask, * lom, * xo[5]; /* xo: outputs of an extra call */ char again[NL + 1]; q4e_stat st; struct q4pr * pr; q4buf * lres, * lb, * lE, * lw, * lsh; /* what the last layer left behind */ q4buf * me, * mR[2], * mB, * mS, * mW, * mY, * mYE, * mYWt, * mcs, * mh, * my, * mI;
    q4buf * hy, * mhy, * pick_rows, * pick_out, * mpick_out;
    int armed[2], drawn[2]; /* the final draw: settings are there for the next pick, the last pick has drawn (0 = main, 1 = drafter) */
    struct q4fl * fl; /* block drafter: prompts fill its memory */
    int head_fd; size_t head_q_off; uint16_t * head_s; /* packed rows of the output matrix are read from head.bin, 64 to 128 per call */
    uint8_t * hc_data, * hc_lru; int32_t * hc_tag; uint32_t hc_nsets, hc_mask; int hc_mb; /* the ones used most stay here */
    long pick_calls, pick_rows_total, pick_hits, pick_misses;
    double pick_gather_ms, pick_npu1_ms, pick_npu2_ms;
    q4buf * kvadd_in, * kvadd_out;
    int kvadd_pos[11];
    q4buf * prep_in, * prep_out;
    int pick_valid, dpick_valid; uint32_t pick_h_off, pick_y_off;      /* 0 = the usual places in hy; the 8-word pass has 8 rows */
    int early;                 /* see q4e_early */
    int atchain_max_pools;     /* >0 when K_ATCHAIN is active (16384 or 32768) */
    uint32_t dnex_seq;         /* monotonic sequence tag for K_DNEX early-look */
    int dnex_early;            /* 0=wait done(&r), 1=usleep+poll meta->seq, 2=spin poll, 3=short naps (default) */
    /* K_DNEX3 multi-layer DeltaNet + Experts (zero duplicate state/weight memory) */
    q4buf * dn3_state, * dn3_work, * dn3_meta, * dn3_ctrl[10], * dn3_dum_in, * dn3_dum_out[11];
    q4buf * dn3_wR[2], * dn3_wB[2], * dn3_wHs[2], * dn3_wWt[2], * dn3_wY[2], * dn3_wYE[2];
    uint32_t dn3_zS_off, dn3_one_off, dn3_zU_off, dn3_zK_off;
    uint32_t dn3_off_S[NL][2], dn3_off_Do[NL][2], dn3_off_Uo[NL][2], dn3_off_k[NL][2], dn3_off_H[NL];
    long dn3_groups, dn3_calls, dn3_early, dn3_allhit;
    /* the drafter's side (q4draft.c) */ int dron;                 /* 0: it rests, its cache gets no new words */
    int lpos, ln, lfed, llive; float * last; };      /* the last pass: position of its first word, how many of its words count, 1 = these are in the drafter's cache, 1 = its output buffers still hold them (0: `last` does, [2][8192]) */
void q4e_cells(q4eng * e, int l, int first, int n, const float * kn, const float * vn, const float * ik);      /* n words into the cache of attention layer l */
int q4i_kvadd(q4eng * e, const int * layers, int nl, int first, int n);                                       /* NPU sp_q4kvadd for nl AT layers at once */
void q4i_fill_rope_tab(float * tab);
/* second attention program for the 1 or 2 words of the last q4c_choose: brings the pools in, runs it; if they do not fit at once, every word gets its own call. *r = the call that is still running, or NULL when all is done. 0 = ok */
int q4i_post(q4eng * e, int l, int n, const sbuf * s, q4buf ** out, void ** r);
/* attention layer l beyond 2,051 words, writing: both programs with the choice in between. in = res b E w sh, out = lg xr res b sh; first = position of the first word */
int q4i_at(q4eng * e, int l, q4buf ** in, q4buf * cs, int first, int n, q4buf ** out, void ** r);
int q4i_at_ex(q4eng * e, int l, q4buf ** in, q4buf * cs, int first, int n, int run_ex, q4buf ** out, void ** r);
void * q4i_send(q4eng * e, int kind, int l, q4buf ** in, int ni, q4buf ** out, int no, int words); int q4i_done(q4eng * e, void ** r); int q4i_fail(q4eng * e, const char * what, int l);
void q4d_reset(q4eng * e); int q4d_open(q4eng * e, char * err, size_t errn);
int q4d_fill(q4eng * e, int32_t next);                            /* the words of the last pass go into the drafter's cache, no guess is made; next = the word behind them. Does nothing when there is nothing to do */
void q4d_hold(q4eng * e);                                         /* copies what the last pass left behind for the drafter out of the buffers, which will be used again */
void q4d_gap(q4eng * e, int to);                                 /* words that the drafter has not read: holes in its cache up to position to - 1 */
size_t q4d_bytes(void); char * q4d_save(q4eng * e, char * p); const char * q4d_load(q4eng * e, const char * p, int words);
int q4i_pick_run(q4eng * e, q4buf * hy, q4buf * pout, int layer, int words);      /* sp_q4pick, both modes */
