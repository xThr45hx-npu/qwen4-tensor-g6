/* w8_abi.h : expert loop for up to 8 words = up to 64 different experts per call. Shared by the engine and the TPU's control core.
 * X (one per layer): +0 x [8,2048] f32 | +0x20000 lg [8,256] f32 | +0x24000 w8_ctl (x and lg have room for the 16 rows of the programs for prompts)      Y: rows [64][8][2048] f32 (4 MB) | +0x400000 w8_out */
#pragma once
#include <stddef.h>
#include <stdint.h>
#define W8_T 8
#define W8_N 64
#define W8_ROW 65536u
#define W8_LG 0x20000u
#define W8_CTL 0x24000u
#define W8_XBYTES 0x25000u
#define W8_OUT 0x400000u
#define W8_YBYTES 0x401000u
typedef struct { int32_t list[W8_N]; /* given list: slot | row << 16 */ int16_t tab[256]; /* expert -> slot, -1 = not in memory */ int32_t n; /* 0 = choose by the scores, > 0 = compute list[0..n) */ int32_t words; uint32_t seq; int32_t stay; /* 1: the program waits for the missing experts itself */ uint64_t h256_off; char pad[40];
  uint32_t go; /* a cache line of its own. CPU: the missing ones are in memory, list[0..go_n) says where; go = seq last */ int32_t go_n; char pad2[56]; } w8_ctl;
typedef struct { float w[W8_T][1][W8_N]; /* the input w of the next layer */ uint32_t n_total, n_miss, n_hit; uint32_t seq; /* written last */ int16_t id[W8_N]; uint8_t miss_row[W8_N]; char pad[16]; uint32_t late; /* written at the end: 1 = the missing ones did not come in time, their rows are not there */ uint32_t waited; /* cycles */ } w8_out;
_Static_assert(offsetof(w8_ctl, go) % 64 == 0 && offsetof(w8_out, late) / 64 > offsetof(w8_out, miss_row) / 64, "lines");
#define W8_WAIT 240000000u /* cycles, about 0.2 s */
