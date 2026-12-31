/* dnex3_abi.h : Shared host/RV64 ABI for sp_dnex3 (up to 3 consecutive Qwen4 DeltaNet + FreeTPU
 * expert layers in ONE NPU call, with exact early-exit on missing experts + fused RESUME_EX!).
 * Works on BOTH root (direct) AND no-root (tachyon) — bp[2] is NOT used (slots passed via in[6]).
 */
#pragma once
#include <stdint.h>

#define DNEX3_MAX_LAYERS  3u
#define DNEX3_SLOT_BYTES  794624u    /* 194 * 4096 B (O_DIRECT aligned, FreeTPU 2-bit slot) */
#define DNEX3_ROW_BYTES   16384u     /* 2 * 2048 * 4 (one expert output row for M=2) */
#define DNEX3_MARK        0x7FC1A5E3u

/* Execution modes in dnex3_ctrl_t.mode */
#define DNEX3_MODE_FRESH      0u     /* Start at start_layer Stage 1 (sp_dn) -> experts -> continue */
#define DNEX3_MODE_RESUME_EX  1u     /* Finish start_layer missing experts (resume_*) -> continue start_layer+1 */

/* Status codes in dnex3_meta_t.status */
#define DNEX3_STATUS_DONE     0u     /* All layers start_layer..n_layers-1 completed */
#define DNEX3_STATUS_NEED_EX  1u     /* Stopped early at stop_layer: n_miss > 0 experts not in tab[] */

/* Fixed offsets inside work_buf (out[2], size >= DNEX3_WORK_BYTES = 1 MiB) */
#define DNEX3_W_R0_OFF    0x000000u  /* 65536 B : R ping (layer g&1 == 0) */
#define DNEX3_W_R1_OFF    0x010000u  /* 65536 B : R pong (layer g&1 == 1) */
#define DNEX3_W_B0_OFF    0x020000u  /*   256 B : B ping (32 B used) */
#define DNEX3_W_B1_OFF    0x020100u  /*   256 B : B pong (32 B used) */
#define DNEX3_W_HS0_OFF   0x021000u  /* 16384 B : Hs ping */
#define DNEX3_W_HS1_OFF   0x025000u  /* 16384 B : Hs pong */
#define DNEX3_W_WT0_OFF   0x029000u  /*  4096 B : Wt ping (w[2][16] at +0) */
#define DNEX3_W_WT1_OFF   0x02A000u  /*  4096 B : Wt pong (w[2][16] at +0) */
#define DNEX3_W_XL_OFF    0x02B000u  /*  4096 B : Xl (2048 B used) */
#define DNEX3_W_XR_OFF    0x02C000u  /* 16384 B : Xr (survives across early-exit -> RESUME_EX!) */
#define DNEX3_W_Y0_OFF    0x040000u  /* 282624 B : Y ping (16 * 16384 B = 262144 B + pad) */
#define DNEX3_W_Y1_OFF    0x090000u  /* 282624 B : Y pong (16 * 16384 B = 262144 B + pad) */
#define DNEX3_WORK_BYTES  0x100000u  /* 1,048,576 B */

/* Per-layer offsets into bp[1] (p1_grp) and out[5] (grp_state) */
typedef struct {
    uint64_t p1_off;        /* byte offset of layer g's Lxx.p1 inside bp[1] */
    uint32_t win_in[3];     /* byte offsets of win[t-3, t-2, t-1] inside grp_state */
    uint32_t s_in;          /* byte offset of S_in (or zS when fresh) inside grp_state */
    uint32_t vd_in;         /* byte offset of vD_in (or one when fresh/nopend) */
    uint32_t vu_in;         /* byte offset of vU_in (or zU when fresh/nopend) */
    uint32_t k_in;          /* byte offset of k_in (or zK when fresh/nopend) */
    uint32_t win_out;       /* byte offset of win[t] output inside grp_state */
    uint32_t s_out;         /* byte offset of S_out inside grp_state */
    uint32_t do_out;        /* byte offset of Do_out inside grp_state */
    uint32_t uo_out;        /* byte offset of Uo_out inside grp_state */
    uint32_t k_out;         /* byte offset of k_out inside grp_state */
    uint32_t _pad;
} dnex3_layer_t;            /* 64 B */

/* Input 12 (ctrl_buf, 4096 B g6_buf) */
typedef struct {
    uint32_t n_layers;      /* +0x000: 1..3 layers in this block */
    uint32_t start_layer;   /* +0x004: 0..n_layers-1 */
    uint32_t mode;          /* +0x008: DNEX3_MODE_FRESH or DNEX3_MODE_RESUME_EX */
    uint32_t words;         /* +0x00C: 1 or 2 */
    uint32_t seq;           /* +0x010: unique non-MARK stamp written last to meta->seq */
    uint32_t resume_n;      /* +0x014: number of newly-loaded experts to run in RESUME_EX (0..16) */
    uint64_t h256_off;      /* +0x018: byte offset of 32 KB h256.bin inside slots_va (in[6]) */
    uint16_t resume_slot[16]; /* +0x020: global slot indices for RESUME_EX */
    uint8_t  resume_row[16];  /* +0x040: output rows q in [0..15] for RESUME_EX */
    dnex3_layer_t layer[DNEX3_MAX_LAYERS]; /* +0x050: 3 * 64 B = 192 B (ends at +0x110) */
    int16_t  tab[DNEX3_MAX_LAYERS][256];   /* +0x110: 3 * 512 B = 1536 B (ends at +0x710) */
    uint8_t  _pad[4096 - 0x710];
} dnex3_ctrl_t;             /* 4096 B exact */

/* Output 0 (meta_buf, 4096 B g6_buf, metadata at +0x000) */
typedef struct {
    uint32_t status;        /* +0x00: DNEX3_STATUS_DONE or DNEX3_STATUS_NEED_EX */
    uint32_t stop_layer;    /* +0x04: layer index that stopped (NEED_EX) or last completed (DONE) */
    uint32_t last_slot;     /* +0x08: ping-pong slot (0 or 1) in work_buf holding stop_layer outputs */
    uint32_t n_layers_ran;  /* +0x0C: number of Stage-1 layers executed in this call */
    uint32_t n_total;       /* +0x10: stop_layer unique chosen experts (8..16) */
    uint32_t n_miss;        /* +0x14: stop_layer missing experts (0..16) */
    uint32_t n_hit;         /* +0x18: stop_layer cached experts run in this call */
    uint32_t seq;           /* +0x1C: stamped with ctrl->seq LAST (signals ready for host!) */
    int16_t  id[16];        /* +0x20: stop_layer chosen expert IDs 0..255 */
    uint8_t  miss_row[16];  /* +0x40: indices q in [0..n_total) that missed */
    uint32_t layer_hits[4]; /* +0x50: cached experts executed per layer g (diagnostics) */
    uint32_t layer_ntot[4]; /* +0x60: chosen experts count per layer g that ran Stage 1 (for exact LRU!) */
    int16_t  layer_id[3][16]; /* +0x70: chosen expert IDs per layer g (for exact LRU!) */
} dnex3_meta_t;             /* 208 B (flush 256 B) */
