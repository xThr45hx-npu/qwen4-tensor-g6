/* dn_ex_abi.h : Shared ABI between host (q4eng.c) and RV64 cave (dn_ex_middle.c) for sp_dn_ex_live */
#pragma once
#include <stdint.h>

#define DNEX_SLOT_BYTES  843776u
#define DNEX_ROW_BYTES   16384u   /* 2 * 2048 * 4 */
#define DNEX_MARK        0x7FC1A5E3u

/* Input 12 (ctrl, 4096 B g6_buf per DeltaNet layer):
 *   tab[256] is registered directly with q4x_table(x, l, ctrl->tab)!
 *   words (1 or 2) and seq (monotonic pass*64+l tag) are written by CPU before submit. */
typedef struct {
    int16_t  tab[256];      /* +0x000: 512 B — expert -> global slot index (0..total-1) or -1 */
    uint32_t words;         /* +0x200: 1 or 2 */
    uint32_t seq;           /* +0x204: unique non-MARK stamp copied to meta->seq after Stage 1 */
    uint64_t h256_off;      /* +0x208: byte offset of 32 KB h256 inside slots_va (FreeTPU experts) */
    uint32_t pad[892];      /* pad to 4096 B */
} dnex_ctrl_t;

/* Input 13 (wt_meta, backed by e->Wt[n1] 4096 B g6_buf):
 *   +0x000 .. +0x07F : w[2][16] float32 (128 B — exact input 3 of next layer!)
 *   +0x080 .. +0x0FF : dnex_meta_t (written & flushed by RV64 BEFORE Stage 2 runs!) */
typedef struct {
    uint32_t n_total;       /* +0x00: 8..16 unique chosen experts */
    uint32_t n_miss;        /* +0x04: 0..16 experts with tab[e] < 0 */
    uint32_t n_hit;         /* +0x08: n_total - n_miss experts run in Stage 2 */
    uint32_t seq;           /* +0x0C: stamped with ctrl->seq LAST (signals Stage 1 done!) */
    int16_t  id[16];        /* +0x10: chosen expert IDs 0..255 */
    uint8_t  miss_row[16];  /* +0x30: indices q in [0..n_total) that missed */
} dnex_meta_t;              /* 64 B (exactly 1 cache line!) */

#define DNEX_META_OFF  128u
