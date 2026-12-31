/* at_chain_abi.h : Shared ABI between ARM64 engine and G6 RV64GCV single-submit attention cave. */
#pragma once
#include <stdint.h>

enum {
    ATC_MAX_POOLS   = 32768,
    ATC_LIVE_POOLS  = 1024,
    ATC_CELLS       = 4096,
    ATC_BEST        = 512,
    ATC_PB          = 2048,
    /* Unified per-layer p1 offsets (bytes): */
    ATC_KB0         = 13652032,
    ATC_KB1         = 14176320,
    ATC_VB0         = 14700608,
    ATC_VB1         = 15224896,
    ATC_SPLIT_BYTES = 31039488,
    ATC_BIGB        = (8 << 20),
    ATC_QN_OFF      = 31039488 + (8 << 20),             /* 39,428,096 : 256 B fp16 q_norm (4 KB aligned) */
    ATC_WK0_OFF     = 31039488 + (8 << 20) + 4096,      /* 39,432,192 : 2,228,224 B WK0 */
    ATC_WK1_OFF     = 31039488 + (8 << 20) + 4096 + 2228224, /* 41,660,416 : 2,228,224 B WK1 */
    ATC_P1_TOTAL    = 31039488 + (8 << 20) + 4096 + 2 * 2228224, /* 43,888,640 B */
    /* Stage 1 -> RV64 pack offsets inside s1 (267,280 B): */
    ATC_S1_SCORES   = 0x00000,   /* float[2][32768] = 262,144 B */
    ATC_S1_QROT     = 0x40000,   /* float[8][128]   =   4,096 B */
    ATC_S1_IKR      = 0x41000,   /* float[2][128]   =   1,024 B */
    /* RV64 -> Stage 2 live_meta offsets written IN-PLACE into s1 (98,336 B): */
    ATC_LM_KS       = 0,         /* float[2][4096] = 32,768 B */
    ATC_LM_VS       = 32768,     /* float[2][4096] = 32,768 B */
    ATC_LM_MASK     = 65536,     /* float[2][4096] = 32,768 B */
    ATC_LM_OM       = 98304,     /* float[2][2]    =     16 B */
    ATC_LM_GATE     = 98320,     /* float[1] = 1.0f           */
};

/* Per-layer control + persistent LRU plan + scratch buffer (passed as in[6] g6_buf).
 * Keep ARM-written header in the first 320 bytes (cache-line aligned) so ARM flushes only 320 B/call. */
typedef struct __attribute__((aligned(64))) {
    /* --- ARM writes before g6_submit (bytes 0..319) --- */
    int32_t  first;           /* position of token 0 in this pass */
    int32_t  n;               /* 1 or 2 tokens */
    int32_t  has_holes;       /* 1 if layer has holes (drafter L40) */
    int32_t  max_pools;       /* capacity of kv_buf (16384 or 32768) */
    int32_t  nbest;           /* 512 */
    int32_t  nplaces;         /* 1024 */
    int32_t  words_in_store;  /* c->words[l] (usually == first) */
    int32_t  flags;           /* bit 0: bypass pick/copy (use ks_cur/vs_cur/dbg_mask for unit test) */
    float    temp_cos[32];    /* cos(temp_pool*4 * inv[i]) when (first%4)+n >= 4 */
    float    temp_sin[32];    /* sin(temp_pool*4 * inv[i]) when (first%4)+n >= 4 */

    /* --- RV64 writes diagnostics / stats (bytes 320..) --- */
    int32_t  out_copied;
    int32_t  out_split;
    int32_t  out_ok;
    int32_t  out_nid[2];
    uint16_t out_ids[2][ATC_BEST];

    /* --- Persistent per-layer state (synced on q4e_load / q4e_save) --- */
    uint32_t stamp;
    uint32_t nstamp;
    float    gk[128];
    float    raw_ik[4][128];
    int32_t  pl_pool[ATC_LIVE_POOLS];
    int32_t  pl_fill[ATC_LIVE_POOLS];
    int32_t  pl_own[ATC_LIVE_POOLS];
    uint32_t pl_age[ATC_LIVE_POOLS];
    int16_t  of[ATC_MAX_POOLS];
    uint32_t need[ATC_MAX_POOLS];
    float    ks_cur[2][ATC_CELLS];
    float    vs_cur[2][ATC_CELLS];

    /* --- RV64 scratch arrays (inside g6_buf, zero stack bloat) --- */
    uint16_t hist[2048];
    uint64_t mark_bits[512];
    uint64_t cand[ATC_MAX_POOLS];
    int32_t  todo[ATC_LIVE_POOLS + 4];
    int32_t  br_pl[ATC_LIVE_POOLS];
    int32_t  br_po[ATC_LIVE_POOLS];
    uint16_t want[ATC_LIVE_POOLS];
    int32_t  cnt[1024];
    float    qrot_tmp[8][128];
    float    ikr_tmp[2][128];

    /* --- Chained FreeTPU expert control + outputs (4 KB-aligned tail, zero impact on middle offsets) --- */
    uint8_t  _pad_ex[128];
    struct __attribute__((aligned(4096))) {
        int16_t  tab[256];      /* +0x000: 512 B — registered directly with q4x_table(x, l, ctrl->ex.tab) */
        uint32_t words;         /* +0x200: 1 or 2 */
        uint32_t seq;           /* +0x204: unique non-MARK stamp copied to ex_meta->seq */
        uint32_t enable;        /* +0x208: 1 = run experts after Stage 2, 0 = skip (e.g. q4d_fill) */
        uint32_t pad0;          /* +0x20C */
        uint64_t h256_off;      /* +0x210: byte offset of 32 KB h256 inside b->slots */
        uint8_t  pad[4096 - 0x218];
    } ex;                       /* at ATC_EX_CTRL_OFF = 0x8D000 */
    uint8_t  ex_wt[4096] __attribute__((aligned(4096)));    /* at ATC_EX_WT_OFF = 0x8E000: +0 Wt[2][16], +128 dnex_meta_t */
    uint8_t  ex_Y[282624] __attribute__((aligned(4096)));   /* at ATC_EX_Y_OFF  = 0x8F000: YBYTES (16*16384 + tail) */
} at_chain_ctrl;

#define ATC_EX_CTRL_OFF  0x8D000u
#define ATC_EX_WT_OFF    0x8E000u
#define ATC_EX_Y_OFF     0x8F000u
#define ATC_FTEX_SLOT_BYTES 794624u
#define ATC_EX_ROW_BYTES    16384u
#define ATC_EX_META_OFF     128u
#define ATC_EX_MARK         0x7FC1A5E3u

/* kv_buf layout helpers (in[7], per layer):
 *   codes  : [max_pools][2048] uint8
 *   scales : [max_pools][16]   float  (4 words x [k0, v0, k1, v1])
 *   holes  : [max_pools * 4]   uint8 */
static inline size_t atc_kv_codes_off(int max_pools)  { (void)max_pools; return 0; }
static inline size_t atc_kv_scales_off(int max_pools) { return (size_t)max_pools * ATC_PB; }
static inline size_t atc_kv_holes_off(int max_pools)  { return (size_t)max_pools * (ATC_PB + 64); }
static inline size_t atc_kv_total_bytes(int max_pools){ return ((size_t)max_pools * (ATC_PB + 64 + 4) + 4095u) & ~4095ul; }
