// q4draw.h: the final draw of Qwen4 inside sp_q4pick (kernels/pick/ops_q4pick.c). Struct shared by the NPU program and the host.
#pragma once
#include <stdint.h>
enum { Q4DRAW_OFF = 0x300, Q4DRAW_OUT = 0xB00, Q4DRAW_REC = 512, Q4DRAW_MAGIC = 0x57415244 };        // place in input 0 / in the output; so many of the last words can count for the repeat penalty
typedef struct { int32_t n, roll; int32_t id[64]; float p[64]; } q4draw_dist;                          // what the settings leave of the 64 candidates, chances add up to 1; roll = 0: nothing to draw
// rows: 0 = off, else so many rows are drawn. Row 0 may close a guess of the drafter (guess >= 0, g = what it was drawn from: kept with chance min(1, m / g), otherwise a word from what m has more than g).
// Row 1 = the word behind a guess that was kept: the guess itself counts as one of the last words there.
typedef struct { uint32_t rows, top_k; float temp, top_p, min_p, rep; int32_t guess; uint32_t nrec, skip1 /* row 1 leaves out so many of the oldest */, nban[2]; int32_t ban[2][4]; uint32_t alone /* 1: only one of the rows will be used, the caller does not know yet which: both start from seed */; uint64_t seed; int32_t rec[Q4DRAW_REC]; q4draw_dist g; } q4draw_in;
typedef struct { uint32_t magic, seq; int32_t tok[2]; uint64_t seed[2]; q4draw_dist d[2]; } q4draw_out;   // seed[t]: the random state behind row t; that of the last row used goes into the next call
