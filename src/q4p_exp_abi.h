/* q4p_exp_abi.h : Shared ABI for Qwen4 prefill expert NPU programs (1,024 words x 256 2-bit experts, top-8):
 *   1. sp_q4p_route  : top-8 + softmax + NaN check + expert-major M=16 block bucketing (RV64GCV)
 *   2. sp_q4p_exp16g : zero-copy gather M=16 Qwen4 2-bit expert loop (10-chunk FreeTPU, reads p->xr directly!)
 *   3. sp_q4p_add    : order-independent saturating int32 (YS=2^22) weighted accumulation + f32 finalize (RV64GCV)
 */
#pragma once
#include <stdint.h>

enum {
    Q4P_D          = 2048,
    Q4P_NX         = 256,
    Q4P_NU         = 8,
    Q4P_M          = 16,
    Q4P_MAX_WORDS  = 1024,
    Q4P_MAX_BLKS   = 768,      /* <= 1024*8/16 + 256 = 768 */
    Q4P_BATCH_MAX  = 16,       /* blocks per sp_q4p_exp16g / sp_q4p_add call */
    Q4P_SLOT_BYTES = 794624,   /* Qwen4 2-bit FreeTPU expert slot (experts_ft.q4x) */
    Q4P_BLK_YBYTES = 131072,   /* 16 * 2048 * 4 */
    Q4P_HDR_OFF    = 0x200000, /* batch header at +2 MB inside Y_batch (2 MB + 4 KB per ring slot) */
};

#define Q4PR_MAGIC  0x54525051u  /* "QPRT" */
#define Q4PA_MAGIC  0x44415051u  /* "QPAD" */
#define Q4P_YS      4194304.0f   /* 2^22, exact match with q4prompt.c adder() */

/* ---- 1. sp_q4p_route ----
 *   in0: q4p_route_ctrl (padded to >= 8192 B)
 *   in1: lg[n_words][256] f32 (p->lg directly, zero copy!)
 *   out: q4p_plan (+ scratch right after struct for tok_id[1024][8] & tok_wt[1024][8])
 */
typedef struct {
    uint32_t n_words;     /* 1 .. 1024 */
    uint32_t done;
    uint32_t pad[14];
} q4p_route_ctrl;

typedef struct {
    uint32_t magic;
    uint32_t bad;         /* non-zero if any NaN/Inf found in lg */
    uint32_t n_words;
    uint32_t n_experts;   /* unique active experts (<= 256) */
    uint32_t n_blocks;    /* total M=16 blocks (<= 768) */
    uint32_t pad0;
    uint64_t cycles;
    uint16_t ord[Q4P_NX];          /* unique active expert IDs in first-seen order */
    uint16_t exp_cnt[Q4P_NX];      /* total words routed to expert e */
    uint16_t exp_blk0[Q4P_NX];     /* first block index for expert e */
    uint16_t exp_nblk[Q4P_NX];     /* number of contiguous M=16 blocks for expert e */
    uint16_t exp_last_w[Q4P_NX];   /* last word index routed to expert e (for q4x_age) */
    uint16_t blk_exp[Q4P_MAX_BLKS];
    uint8_t  blk_cnt[Q4P_MAX_BLKS];
    uint16_t blk_rows[Q4P_MAX_BLKS][Q4P_M];
    float    blk_wt[Q4P_MAX_BLKS][Q4P_M];
} q4p_plan;

/* Scratch inside route output buffer (after q4p_plan, aligned to 4 KB): */
#define Q4PR_SCR_OFF    0x20000u   /* 128 KB (sizeof(q4p_plan) ~ 80 KB) */
#define Q4PR_OUT_BYTES  0x30000u   /* 192 KB total */

/* ---- 2. sp_q4p_exp16g (zero-copy gather M=16 Qwen4 2-bit experts) ----
 *   p1:   b->slots (global slot pool, stride = 794,624 B, plus 32 KB h256 at +h256_off)
 *   in0:  p->xr    ([1024, 2048] f32 = 8 MB, read directly via 16x 0xa40 DMAs!)
 *   out0: Y_batch  ([16, 16, 2048] f32 = 2 MB, followed by q4p_batch_hdr at +0x200000!)
 */
typedef struct {
    uint16_t slot_or_exp;          /* mode 0: global slot index; mode 1: expert ID 0..255 */
    uint8_t  cnt;                  /* valid rows 1..16 */
    uint8_t  pad;
    uint16_t rows[Q4P_M];          /* word indices 0..1023 into p->xr */
} q4p_blk_desc;

typedef struct {
    uint32_t mode;                 /* 0 = explicit slot list; 1 = filter by tab[256] (loaded slots) */
    uint32_t n_blk;                /* 1 .. 16 */
    uint64_t h256_off;             /* byte offset of 32 KB h256 inside b->slots */
    int16_t  tab[Q4P_NX];          /* mode 1 only: expert -> slot index, or -1 if missing */
    uint32_t ran_n;                /* output (mode 1): number of blocks actually run */
    uint32_t ran_mask;             /* output (mode 1): bitmask of blk[0..n_blk-1] that ran */
    uint32_t done;
    uint32_t pad;
    q4p_blk_desc blk[Q4P_BATCH_MAX];
} q4p_batch_hdr;

#define Q4P_YBATCH_BYTES (Q4P_HDR_OFF + 4096u)  /* 2,101,248 B */

/* ---- 3. sp_q4p_add (order-independent fixed-point int32 weighted accumulation + f32 finalize) ----
 *   in0: q4p_add_ctrl (padded to >= 8192 B)
 *   in1: Y_batch      ([n_blk][16][2048] f32 = output of sp_q4p_exp16g)
 *   out: p->y         ([1024][2048] int32 during accumulation, f32 after Q4PA_FINALIZE)
 */
enum {
    Q4PA_ZERO     = 1u << 0,       /* zero p->y[0..n_words*2048) before accumulating */
    Q4PA_FINALIZE = 1u << 1,       /* convert p->y[0..n_words*2048) int32 -> f32 * (1/YS) after accumulating */
};

typedef struct {
    uint8_t  cnt;                  /* valid rows 1..16 */
    uint8_t  pad[3];
    uint16_t rows[Q4P_M];          /* word indices 0..1023 into p->y */
    float    wt[Q4P_M];            /* softmax weights */
} q4p_add_blk;

typedef struct {
    uint32_t flags;                /* Q4PA_ZERO | Q4PA_FINALIZE */
    uint32_t n_words;              /* 1 .. 1024 */
    uint32_t n_blk;                /* 0 .. 16 (may be 0 for pure ZERO or FINALIZE) */
    uint32_t magic;                /* written Q4PA_MAGIC on exit */
    uint64_t cycles;               /* written on exit */
    uint32_t done;
    uint32_t pad;
    q4p_add_blk blk[Q4P_BATCH_MAX];
} q4p_add_ctrl;
