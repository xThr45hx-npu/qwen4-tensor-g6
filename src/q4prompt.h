/* q4prompt: reads many words at once, layer by layer, 16 words per call of the layer programs, experts in blocks of 16 rows (PROGRAMS.md section 5b). The state afterwards is that of reading word by word */
#pragma once
#include "q4eng.h"
int q4p_open(q4eng * e, int most, char * err, size_t errn);              /* most: words per block (a multiple of 16, at most 1024): about 115 MB of buffers for 1024 */
int q4p_eight(q4eng * e, int l, int n, q4buf * const * in, q4buf * kn, q4buf * vn, float * ikr, q4buf ** out, void ** r, int * nr, double * work_ms); enum { Q4P_EIGHT = 9 }; extern double q4p_eight_t[6]; extern long q4p_eight_n[3];      /* attention for words that are being written, beyond the first 2,051: see q4w8.c */
int q4p_most(const q4eng * e);                                           /* 0 = not opened */
int q4p_read(q4eng * e, const int32_t * tok, int n, int32_t next);       /* n accepted words more, 1 .. most; next = the word behind them (-1: not known), only the drafter wants to know it. No scores come out: read the last word of a prompt with q4e_pass. 0 = ok */
typedef struct { double front_ms /* word table, n-gram rows and what is moved around them: work of the NPU */, store_ms /* 4-bit storing: work of the NPU */, route_ms /* choice of the experts on the NPU */, move_ms /* rows, pools, masks: work of the NPU */, pick_ms /* choice of the pools on the NPU, whole time */, layer_ms, expert_ms, ngram_ms, wait_ms, gather_ms, add_ms, work_ms, draft_ms, post_ms; long blocks, loads, words, posts; } q4p_stat; void q4p_stats(q4eng * e, q4p_stat * s, int reset);
/* tests (o.seep, called before (where = 0) and after (1) the program of a layer in q4p_read): the buffers of the block. res [n][8192], b per 16 words at 4,096 B [16][4], y and sh [n][2048]; out: lg [n][256], xr [n][2048] and res, b, sh behind the layer */
typedef struct { const float * res, * y, * sh, * ores, * osh, * lg, * xr; const char * b, * ob; } q4p_view; void q4p_look(q4eng * e, q4p_view * v);
