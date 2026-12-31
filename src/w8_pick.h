/* w8_pick.h : choice of the words for up to 8 rows (sp_q4pick does 2). in0: +0 w8p_ctrl, h f32 [8][2048] at h_off, y bf16 [8][voc] at y_off; in1: rows of the candidates, gathered by the host (W8P_*); out: w8p_out.
 * W8P_TOP:    the best `cand` words of every row by the 2-bit output matrix; all different ones in uniq_id, rising
 * W8P_SCORE:  scored again with the 4-bit rows: best word and its score per row, and the best 16 in order
 * W8P_SELECT: SCORE, then the drafter's choice: from word `anchor` on, row after row, the best of the 16 by score + sum(pred[word before] * hp[row] * succ[candidate]) */
#pragma once
#include <stdint.h>
enum { W8P_ROWS = 8, W8P_CAND = 64, W8P_UNIQ = W8P_ROWS * W8P_CAND + 1, W8P_TOP = 1, W8P_SCORE = 2, W8P_SELECT = 3, W8P_BEST = 16, W8P_RANK = 256, W8P_POOL = 8192 };
#define W8P_Q    0x00000u                    /* in1: 4-bit rows [uniq][1024] */
#define W8P_S    0x81000u                    /* their scales f16 [uniq] */
#define W8P_PRED 0x82000u                    /* int8 [uniq][256], scales f32 [uniq] behind it at +0x21000 */
#define W8P_SUCC 0xA4000u                    /* the same for the successors */
#define W8P_HP   0xC6000u                    /* f32 [8][256] */
#define W8P_BOOK_S 0x21000u
#define W8P_IN1  0xC8000u
typedef struct { uint32_t rows, first /* first row */, cand, mode; uint32_t h_off, y_off, voc, seq; uint32_t n_uniq; int32_t anchor /* index into uniq */; uint32_t pad[6]; int32_t ids[W8P_ROWS][W8P_CAND]; uint16_t at[W8P_ROWS][W8P_CAND]; } w8p_ctrl;      /* ids, at: what W8P_TOP returned */
typedef struct { int32_t best[W8P_ROWS]; float score[W8P_ROWS]; int32_t pick[W8P_ROWS]; uint32_t n_uniq, seq; uint64_t cycles; uint32_t pad[4]; struct { int32_t id; float l; } c[W8P_ROWS][W8P_CAND]; /* all candidates, best first (W8P_SELECT: the best 16) */ int32_t uniq_id[W8P_UNIQ + 7]; int32_t ids[W8P_ROWS][W8P_CAND]; uint16_t at[W8P_ROWS][W8P_CAND]; float scr[2048 + 512]; int16_t mx[1024], cv[W8P_POOL + 256]; int32_t ci[W8P_POOL + 256]; } w8p_out;
_Static_assert(sizeof(w8p_ctrl) <= 4096, "ctrl");
