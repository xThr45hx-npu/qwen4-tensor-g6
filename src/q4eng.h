/* q4eng: one text through the 40 layers of Qwen4-35B-A3B, 1 or 2 words per pass. Order of the calls, pointers and undo: ../qwen4_ref/PROGRAMS.md. The same code drives the software programs (q4sw) and the NPU (q4npu). */
#pragma once
#include "q4be.h"
#include "q4x.h"
typedef struct q4eng q4eng;
typedef struct { int first, last;                                        /* layers to run (0 .. 39; tests run fewer); the head runs if last == 39 and head = 1 */
    int head, mtp; /* mtp: the drafter too */ int (*embed)(void * ctx, int tok, float * row);            /* 2,048 values */ int (*ngram)(void * ctx, const int32_t * row16, float * out);      /* 16 rows of 128 values; both: 0 = ok */ void * ctx;
    void (*ahead)(void * ctx, const int32_t * row16, int words);         /* may be NULL: these rows will be asked for soon, in this order */
    void (*see)(void * ctx, int layer, int words, const float * lg, const float * xr, const float * res, const float * b, const float * sh, const float * E, const float * w, const int * id, int n);      /* test: after every layer (waits for its experts) */
    const float * (*feed)(void * ctx, int layer, int word);
    const char * weights; int blocks /* prompts in blocks of words (q4prompt.h) will be used */, threads; /* folder of the export (L03.bin ..): norms of the index keys and queries; threads for the choice of the pools in long prompts */ void (*seep)(void * ctx, int layer, int pos, int n, int where); } q4e_opts;  /* test: every layer gets this residual [8192] instead of the output of the one before */
q4eng * q4e_open(const q4e_opts * o, q4be * b, q4x * x, char * err, size_t errn);
void q4e_reset(q4eng * e);                                               /* new text */
int q4e_pass(q4eng * e, const int32_t * tok, int words);                 /* 1 or 2 words after the accepted ones; 0 = ok. After an error only q4e_reset helps */
int q4e_accept(q4eng * e, int n);                                        /* how many of them count (1 .. words): moves the pointers, writes keys and values into the cache */
int q4e_draft(q4eng * e, int n, int32_t next);                           /* after q4e_pass: n of its words count (this does q4e_accept too, while the drafter runs; after a q4e_accept by hand n is not looked at), next = the word chosen behind them, not read yet. The guess for the word after `next` comes out of q4e_dh / q4e_dfilter */
int q4e_drow(const q4eng * e);                                           /* row of the guess in these outputs */
void q4e_drafter(q4eng * e, int on);                                     /* off: it costs nothing, later passes leave gaps in its cache (it only guesses worse then) */
int q4e_has_drafter(const q4eng * e);
const float * q4e_dh(q4eng * e, int word); const uint16_t * q4e_dfilter(q4eng * e, int word);
int q4e_pos(const q4eng * e); const int32_t * q4e_tokens(const q4eng * e);
const float * q4e_h(q4eng * e, int word); const uint16_t * q4e_filter(q4eng * e, int word);      /* output of the head program: rotated input of the output matrix, bf16 scores of the 2-bit matrix */
#include "q4draw.h"
q4draw_in * q4e_draw_in(q4eng * e, int who); const q4draw_out * q4e_drawn(const q4eng * e, int who); const q4draw_out * q4e_draw_again(q4eng * e, int who);      /* the final draw on the NPU, see q4eng.c */
const void * q4e_cand(const q4eng * e, int word); const void * q4e_dcand(const q4eng * e, int word); /* NPU sp_q4pick top-64 q4cand[64], or NULL if software */
typedef struct q4snap q4snap;                                             /* everything a text has left behind: 30 states with histories (17 MB on the NPU), keys and values (5.3 KB per word) */
const void * q4e_snapdata(const q4snap * s);                              /* tests */
q4snap * q4e_save(q4eng * e, q4snap * old); void q4e_snapfree(q4snap * s); int q4e_snappos(const q4snap * s); size_t q4e_snapfixed(const q4eng * e); /* states of a snapshot: the same size for every text */ size_t q4e_snapown(const q4eng * e, const q4snap * s);      /* save: between passes; old = its memory is used again, or NULL */
int q4e_snapwrite(const q4snap * s, const char * path); q4snap * q4e_snapread(const q4eng * e, const char * path);      /* a snapshot as a file (the words themselves are not in it); written beside and renamed at the end. 0 = ok, NULL = not usable by this engine */
void q4e_early(q4eng * e, int on);                                        /* beyond 2,051 words: watch for the index queries instead of sleeping until the driver reports the end of the program. late in the statistics: how often that took more than 20 ms */
struct q4ctx * q4e_ctx(q4eng * e);
size_t q4e_snapsum(const q4eng * e, q4snap * const * v, int n);           /* memory of the words that only these snapshots hold */
void q4e_settokens(q4eng * e, const int32_t * t, int n);                 /* after a load: the words of the snapshot (the n-gram rows look back at them) */
int q4e_load(q4eng * e, const q4snap * s, int same);                     /* same: so many words at the beginning are the same in the engine and in the snapshot: their keys and values are not written again */
typedef struct { long passes, calls, second; double ms, work_ms, send_ms, wait_ms, load_ms, rows_ms, accept_ms, draft_ms, rope_ms, route_ms, hist_ms; long drafts, fills, late; } q4e_stat;      /* sums: whole passes; work of the programs; of the passes: handing over, waiting for programs, for missing experts, for rows; accept_ms comes on top (while a draft runs it is inside draft_ms), so does draft_ms */
 void q4e_stats(q4eng * e, q4e_stat * s, int reset);
void q4_ngram_rows(const int32_t * tok, int p, int32_t * row);           /* 16 rows of the 160,003,584 x 128 table for the word at p */
void q4_quant_cell(const float * x, int8_t * q, float * s);              /* 256 values -> 4-bit codes and scale (dn/lay.py quant_cell) */
#define Q4_MAXPOS 131072                                                /* room of q4ctx (= Q4C_MAX); what a chat may use is set by the server (--ctx); from 2,052 words on every word reads the best 512 pools (q4ctx.h) */
