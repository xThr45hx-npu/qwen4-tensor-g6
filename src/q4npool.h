/* q4npool.h : G6 NPU INT8xINT8 MXU pool-selection engine for Qwen4-35B-A3B up to 128k (32,768 pools).
 * Keeps int8 index keys as live hardware-packed MXU weights (16,384 pools/chunk, 1 chunk <= 64k, 2 chunks <= 128k).
 *   - Decode  (T <= 2):  sp_pscore2_16k_qi8_loop  (g6_pack_i8 C=64,  2,228,224 B/chunk, ~67 us/chunk MXU @ 31.7 GB/s)
 *   - Prefill (T <= 16): sp_pscore16_16k_qi8_loop (32-row block,     2,162,688 B/chunk, ~133 us/chunk MXU for 16 tokens)
 * Supports:
 *   mode = 1 : 100% On-NPU (INT8xINT8 MXU scoring + sampled 64-bit RV64 control-core top-512 in ONE g6_submit)
 *   mode = 2 : Hybrid      (INT8xINT8 MXU scoring on NPU + NEON sampled top-512 on ARM)
 *   mode = 0 : Raw scores  (INT8xINT8 MXU scoring only, for diagnostics)
 * Zero edits to qwen4_engine3; drop-in C interface matching POOLS.md. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "npu_g6.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    Q4NP_MAX_POOLS    = 32768,   /* 131,072 tokens / 4 */
    Q4NP_CHUNK        = 16384,   /* pools per NPU p1 chunk (1 chunk = 64k tok, 2 chunks = 128k tok) */
    Q4NP_MAX_CHUNKS   = 2,
    Q4NP_P1_STRIDE_2  = 2228224, /* sp_pscore2_16k_qi8  (U=32, C=64)  */
    Q4NP_P1_STRIDE_16 = 2162688, /* sp_pscore16_16k_qi8 (512 x 4224 B) */
    Q4NP_ID           = 128,
    Q4NP_IH           = 4,
    Q4NP_BEST         = 512,
    Q4NP_SCORE_OFF    = 0x50000, /* 320 KB offset in output buf for raw MXU chunk scores */
};

typedef struct q4npool q4npool;

typedef struct {
    g6_dev *dev;                /* open G6 NPU device */
    const char *prog_dir;       /* directory containing sp_pscore2_16k_qi8_loop & sp_pscore16_16k_qi8_loop */
    int layers;                 /* number of attention layers (1..11) */
    int max_pools;              /* max pools per layer (up to 32768) */
    int enable_prefill;         /* 1 = also bind sp_pscore16_16k_qi8_loop (4.12 MB/layer), 0 = decode-only */
    const float *const *knorm;  /* [layers][128] indexer.k_norm */
    const float *const *qnorm;  /* [layers][128] indexer.q_norm */
} q4npool_opts;

q4npool *q4npool_open(const q4npool_opts *o, char *err, size_t errn);
void     q4npool_close(q4npool *np);
void     q4npool_reset(q4npool *np, int layer); /* layer < 0 resets all layers */

/* Write one finished pool's key directly into live NPU weight buffer(s) (zero rebind). */
void q4npool_put_raw(q4npool *np, int layer, int pool_id, const float raw4[4][Q4NP_ID]);
void q4npool_put_key(q4npool *np, int layer, int pool_id, const int8_t q_i8[Q4NP_ID], float scale);
void q4npool_put_key_bulk(q4npool *np, int layer, int pool_id, const int8_t q_i8[Q4NP_ID], float scale);
/* Flush whole layer weight buffer after bulk population (e.g. initial prompt fill). */
void q4npool_flush_layer(q4npool *np, int layer);

/* Prepare normalized + RoPE'd float32 queries [n][4][128] into the NPU input buffer. */
void q4npool_prep_queries(const q4npool *np, int layer, int first_pos, int n, const float *iq_raw, float *q_out);

/* Run NPU pool scoring + top-K selection (T <= 2 uses pscore2_16k_qi8_loop; 3..16 uses pscore16_16k_qi8_loop).
 * mode: 1 = 100% on-NPU (MXU + RV64 top-K); 2 = hybrid (NPU MXU + ARM NEON top-K); 0 = MXU raw scores only.
 * If t_ms != NULL, fills [wall_ms, fw_ms, tpu_work_ms, cpu_prep_post_ms]. */
int q4npool_choose(q4npool *np, int layer, int first_pos, int n, const float *iq_raw,
                   const int *np_per_tok, int k_best, int mode,
                   uint16_t *ids_out, int *n_out, double t_ms[4]);

const float *q4npool_last_scores(const q4npool *np, int use16, int *score_stride_floats);

#ifdef __cplusplus
}
#endif
