/* q4npu_ops.h : Shared ABI for Qwen4 standalone RV64GCV control-core programs (sp_q4pick, sp_q4kvadd, sp_q4prep). */
#pragma once
#include "q4paths.h"
#include <stdint.h>

enum {
    Q4OP_D       = 2048,
    Q4OP_VOC     = 248320,
    Q4OP_CAND    = 64,
    Q4OP_ROPE_HI = 512,   /* 512 * 512 = 262,144 positions (128k + 256k ready!) */
    Q4OP_ROPE_LO = 512,
    Q4OP_ROPE_B  = (Q4OP_ROPE_HI + Q4OP_ROPE_LO) * 128 * 4, /* 524,288 B */
};

/* ---- 1. sp_q4pick : top-64 bf16 filter + 64x2048 u4 exact rescore + sort ----
 *   Mode 1 (Q4PICK_MODE_TOPK):  top-64 bf16 filter + dedup/sort uniq_id[n_uniq] (64..128); in1 untouched
 *   Mode 2 (Q4PICK_MODE_SCORE): in1 = 192 KB pick_rows ([+0] u4[n_uniq][1024], [+0x20000] f16[n_uniq])
 *   in0 (e->hy / e->mhy): [0..4095] q4pick_ctrl, [+0x1000] h[2][2048] f32, [+0x5000] y[2][VOC] bf16
 *   out (e->pick_out):    [0..4095] q4pick_out, [+0x1000..0x2FFF] RV64 scratch (xe[1024], xo[1024])
 */
enum {
    Q4PICK_MODE_TOPK  = 1,
    Q4PICK_MODE_SCORE = 2,
    Q4PICK_MODE_DRAW  = 3,
    Q4PICK_MAX_UNIQ   = 128,
};
#define Q4PICK_H_OFF      0x1000u
#define Q4PICK_Y_OFF      0x5000u
#define Q4PICK_HY_BYTES   (Q4PICK_Y_OFF + 2u * Q4OP_VOC * 2u)
#define Q4PICK_ROWS_S_OFF (Q4PICK_MAX_UNIQ * 1024u)   /* 0x20000 (128 KB) */
#define Q4PICK_ROWS_BYTES 0x30000u                     /* 192 KB DMA-BUF */
#define Q4PICK_SCR_OFF    0x1000u
#define Q4PICK_OUT_BYTES  0x4000u
#define Q4PICK_MAGIC      0x4B434950u  /* "PICK" */

typedef struct {
    uint32_t words;                      /* 1 or 2 */
    uint32_t h_off;                      /* Q4PICK_H_OFF */
    uint32_t y_off;                      /* Q4PICK_Y_OFF */
    uint32_t voc;                        /* Q4OP_VOC */
    uint64_t q_off;                      /* 0 */
    uint64_t s_off;                      /* FULL: VOC*1024; SCORE: Q4PICK_ROWS_S_OFF */
    uint32_t done;
    uint32_t mode;                       /* Q4PICK_MODE_* (0=FULL, 1=TOPK, 2=SCORE) */
    uint32_t n_uniq;                     /* SCORE: 64..128 unique rows in in1 */
    uint32_t pad0;
    int32_t  ids[2][Q4OP_CAND];          /* SCORE: candidate vocab IDs from TOPK */
    uint8_t  uniq_idx[2][Q4OP_CAND];     /* SCORE: index into in1 [0..n_uniq-1] */
} q4pick_ctrl;

typedef struct {
    struct { int32_t id; float l; } c[2][Q4OP_CAND];
    uint32_t magic;
    uint32_t words;
    uint64_t cycles;
    uint32_t mode;
    uint32_t n_uniq;
    int32_t  ids[2][Q4OP_CAND];
    int32_t  uniq_id[Q4PICK_MAX_UNIQ];
    uint8_t  uniq_idx[2][Q4OP_CAND];
} q4pick_out;

/* ---- 2. sp_q4kvadd : 6-ratio MSE 4-bit KV quant + pool pack + pooled() index key ----
 *   in0 (kvadd_in):  ctrl + rope_tab + gk[11][128] + raw_ik[11][4][128] + cur_pool[11][2048] + cur_sc[11][16] + kvn[11]
 *   in1:             dummy (same as in0 or order dep)
 *   out (kvadd_out): per-layer ready pool bytes + scales + optional pooled key_q/key_s
 */
#define Q4KVA_TAB_OFF   0x01000u
#define Q4KVA_GK_OFF    (Q4KVA_TAB_OFF + Q4OP_ROPE_B)                /* 0x81000: 11*128*4 = 5632 B */
#define Q4KVA_RAW_OFF   (Q4KVA_GK_OFF  + 0x02000u)                   /* 0x83000: 11*4*128*4 = 22528 B */
#define Q4KVA_POOL_OFF  (Q4KVA_RAW_OFF + 0x06000u)                   /* 0x89000: 11*2048 = 22528 B */
#define Q4KVA_SC_OFF    (Q4KVA_POOL_OFF + 0x06000u)                  /* 0x8F000: 11*16*4 = 704 B */
#define Q4KVA_KVN_OFF   (Q4KVA_SC_OFF  + 0x01000u)                   /* 0x90000: 11 * 12288 B (4KB aligned views!) */
#define Q4KVA_LAY_STRIDE 12288u                                      /* +0 kn(4096), +4096 vn(4096), +8192 ik(1024) */
#define Q4KVA_IN_BYTES  (Q4KVA_KVN_OFF + 11u * Q4KVA_LAY_STRIDE)
#define Q4KVA_MAGIC     0x41564B51u                                  /* "QKVA" */

typedef struct {
    uint32_t nl;          /* 10 for main accept, 1 for drafter keep */
    uint32_t first;       /* starting position */
    uint32_t n;           /* 1 or 2 words */
    uint32_t has_kn;      /* 1 = real KV, 0 = hole(s) */
    uint32_t lay_idx[11]; /* context layer indices 0..10 */
    uint32_t done;
    uint32_t pad[2];
} q4kvadd_ctrl;

typedef struct {
    uint32_t n_pools;           /* 1 or 2 pools touched (2 if first%4==3 && n==2) */
    uint32_t pool_id[2];        /* pool index = p/4 */
    uint32_t has_key;           /* 1 if r==3 was hit */
    uint32_t key_pool;          /* pool index for key_q/key_s */
    uint8_t  pool[2][2048];     /* ready-to-memcpy 2048 B packed 4-bit KV pool */
    float    sc[2][16];         /* ready-to-memcpy 16 scales */
    int8_t   key_q[128];        /* pooled() int8 index key */
    float    key_s;             /* pooled() scale */
    uint8_t  hole[2];           /* hole flag for t=0, t=1 */
    uint8_t  pad[2];
} q4kvadd_lay_out;

typedef struct {
    q4kvadd_lay_out lay[11];
    uint32_t magic;
    uint32_t nl;
    uint64_t cycles;
} q4kvadd_out;

/* ---- 3. sp_q4prep : embed i8*f16 (+4-stream) + double-double RoPE + 4-bit n-gram unpack & 128-pt Hadamard ----
 *   in0 (prep_in):  ctrl + rope_tab + emb_raw[2][2056] + ng_raw[2][16][132]
 *   in1 (mask_buf): optional e->mask (when Q4P_MASK set)
 *   out (prep_out): [+0x00000] e->emb(65536), [+0x10000] e->cs(4096), [+0x11000] e->inj(16384),
 *                   [+0x15000] e->me(16384),  [+0x19000] e->mcs(4096)
 */
enum {
    Q4P_EMBED = 1u << 0,
    Q4P_ROPE  = 1u << 1,
    Q4P_NGRAM = 1u << 2,
    Q4P_MASK  = 1u << 3,
};
#define Q4PREP_TAB_OFF   0x01000u
#define Q4PREP_EMB_RAW   (Q4PREP_TAB_OFF + Q4OP_ROPE_B) /* 0x81000: 2 * 2056 B */
#define Q4PREP_NG_RAW    (Q4PREP_EMB_RAW + 0x02000u)    /* 0x83000: 2 * 16 * 132 B = 4224 B */
#define Q4PREP_IN_BYTES  (Q4PREP_NG_RAW  + 0x02000u)    /* 0x85000 (~544 KB) */

#define Q4PREP_OUT_EMB   0x00000u   /* 65536 B */
#define Q4PREP_OUT_CS    0x10000u   /*  4096 B (512 B used) */
#define Q4PREP_OUT_INJ   0x11000u   /* 16384 B */
#define Q4PREP_OUT_ME    0x15000u   /* 16384 B */
#define Q4PREP_OUT_MCS   0x19000u   /*  4096 B (512 B used) */
#define Q4PREP_OUT_BYTES 0x1A000u   /* 106,496 B */
#define Q4PREP_MAGIC     0x50455250u /* "PREP" */

typedef struct {
    uint32_t mode;          /* bitmask Q4P_* */
    uint32_t words;         /* 1 or 2 */
    uint32_t pos[2];        /* positions for RoPE */
    uint32_t emb_streams;   /* 4 for main e->emb, 1 for drafter e->me */
    uint32_t out_emb_off;
    uint32_t out_cs_off;
    uint32_t out_inj_off;
    uint32_t ng_bits;       /* 2, 4, or 8 */
    uint32_t ng_flags;      /* bit 0: +0.5 zero-point, bit 1: 128-pt Hadamard */
    uint32_t ng_rec_stride; /* 132 */
    uint32_t mask_from;     /* for Q4P_MASK */
    uint32_t mask_count;    /* for Q4P_MASK */
    uint32_t done;
    uint32_t pad[3];
} q4prep_ctrl;
