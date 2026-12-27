/* q4_ft_pack.h : Pure-C FreeTPU expert weight & h256 Sylvester packer for Tensor G6 Qwen4.
 * Converts a Google-compiler experts_tr.q4x slot (843,776 B) -> FreeTPU slot (794,624 B = 194*4096 B),
 * and generates the 32,768 B resident-narrow h256 Sylvester int4 table.
 * Zero Python, zero C++, zero external dependencies.
 * Weight-packing order follows FreeTPU (Apache-2.0): pass > core > tile > wide row > cell > input pair.
 */
#pragma once
#include <stdint.h>
#include <string.h>

enum {
    Q4_ORIG_SLOT  = 843776u,
    Q4_FT_PAYLOAD = 792576u,
    Q4_FT_SLOT    = 794624u,   /* 194 * 4096 B (O_DIRECT page-aligned) */
    Q4_H256_BYTES = 32768u
};

/* Generate 32,768 B resident-narrow 256x256 Sylvester int4 table ([tile 16][pass 8][core 2][128 B]) */
static inline void q4_ft_make_h256(uint8_t *out32k) {
    /* Plan: K=256, N=256, bits=4, cores=2, cells=8, blocks=1, rows=16, zero=8, chunk=128 B */
    memset(out32k, 0, Q4_H256_BYTES);
    for (uint32_t n = 0; n < 256; ++n) {
        const uint32_t tile = n >> 4;          /* n / 16 */
        const uint32_t core = (n >> 3) & 1u;   /* (n % 16) / 8 */
        const uint32_t cell = n & 7u;          /* n % 8 */
        for (uint32_t k = 0; k < 256; ++k) {
            const uint32_t pass = k >> 5;      /* k / 32 */
            const uint32_t wr   = (k >> 1) & 15u;
            const uint32_t pair = k & 1u;
            const int q = __builtin_parity(n & k) ? -1 : 1;
            const uint8_t code = (uint8_t)(q + 8);
            const size_t chunk_off = (((size_t)tile * 8u + pass) * 2u + core) * 128u;
            const size_t idx_in_chunk = ((size_t)wr * 8u + cell) * 2u + pair;
            out32k[chunk_off + (idx_in_chunk >> 1)] |= (uint8_t)(code << ((idx_in_chunk & 1u) * 4u));
        }
    }
}

/* Unpack Google sp_exm2 int2 matrix (N x K) into row-major codes in [0..3] (already +2 biased!) */
static inline void q4_unpack_orig_mat2_u8(const uint8_t *src, uint8_t *dst, int N, int K) {
    const int n = N / 16;
    const uint8_t *p = src;
    for (int g = 0; g < n / 32; ++g)
        for (int k = 0; k < K / 32; ++k)
            for (int t = 0; t < 16; ++t)
                for (int cp = 0; cp < 16; ++cp)
                    for (int r = 0; r < 32; r += 2) {
                        const uint8_t b = *p++;
                        const int row0 = t * n + g * 32 + r;
                        const int col0 = k * 32 + cp * 2;
                        uint8_t *d0 = dst + (size_t)row0 * (size_t)K + col0;
                        uint8_t *d1 = d0 + K;
                        d0[0] = (uint8_t)((b >> 0) & 3u);
                        d0[1] = (uint8_t)((b >> 2) & 3u);
                        d1[0] = (uint8_t)((b >> 4) & 3u);
                        d1[1] = (uint8_t)((b >> 6) & 3u);
                    }
}

/* Pack 1024x2048 interleaved gate+up int2 codes (codes in [0..3]) into 524,288 B FreeTPU layout.
 * Plan p_gu: K=2048, N=1024, cores=4, cells=16, blocks=1, rows=16, bits=2.
 * Row mapping: tile t owns 64 rows -> dst_row = t*64 + {0..31: gate[t*32+k], 32..63: up[512+t*32+k]}.
 */
static inline void q4_pack_ft_gu(const uint8_t *gu_codes, uint8_t *out512k) {
    /* Iterate directly over output byte order for cache-friendly writes!
     * Byte index: ((((pass * 4 + core) * 16 + tile) * 16 + wr) * 16 + cell) * 2 + pair -> 4 values/byte!
     * Notice cells = 16 -> two consecutive cells (cell0=2*c, cell1=2*c+1) x 2 pairs = 4 int2 values = 1 byte!
     */
    uint8_t *p = out512k;
    for (uint32_t pass = 0; pass < 64u; ++pass) {
        const uint32_t k0 = pass * 32u;
        for (uint32_t core = 0; core < 4u; ++core) {
            const uint32_t is_up = core >> 1;            /* cores 0,1 = gate; cores 2,3 = up */
            const uint32_t c_sub = (core & 1u) * 16u;    /* 0 or 16 */
            for (uint32_t tile = 0; tile < 16u; ++tile) {
                const uint32_t base_row = is_up * 512u + tile * 32u + c_sub;
                for (uint32_t wr = 0; wr < 16u; ++wr) {
                    const uint32_t col = k0 + wr * 2u;
                    for (uint32_t c2 = 0; c2 < 8u; ++c2) {
                        const uint8_t *r0 = gu_codes + (size_t)(base_row + 2u * c2) * 2048u + col;
                        const uint8_t *r1 = r0 + 2048u;
                        *p++ = (uint8_t)(r0[0] | (r0[1] << 2) | (r1[0] << 4) | (r1[1] << 6));
                    }
                }
            }
        }
    }
}

/* Pack 2048x512 column-permuted down int2 codes (codes in [0..3]) into 262,144 B FreeTPU layout.
 * Plan p_dn: K=512, N=2048, cores=4, cells=32, blocks=1, rows=16, bits=2.
 * Column permutation: perm_col = t*32 + j -> orig_col = t*16 + j;
 *                     perm_col = t*32 + 16 + j -> orig_col = 256 + t*16 + j.
 * Notice pass = 0..15 corresponds directly to tile_k = pass!
 *   wr = 0..7  -> perm_col = pass*32 + wr*2      -> orig_col = pass*16 + wr*2
 *   wr = 8..15 -> perm_col = pass*32 + 16 + (wr-8)*2 -> orig_col = 256 + pass*16 + (wr-8)*2
 */
static inline void q4_pack_ft_dn(const uint8_t *dn_codes, uint8_t *out256k) {
    uint8_t *p = out256k;
    for (uint32_t pass = 0; pass < 16u; ++pass) {
        for (uint32_t core = 0; core < 4u; ++core) {
            for (uint32_t tile = 0; tile < 16u; ++tile) {
                const uint32_t base_row = tile * 128u + core * 32u;
                for (uint32_t wr = 0; wr < 16u; ++wr) {
                    const uint32_t col = (wr < 8u)
                        ? (pass * 16u + wr * 2u)
                        : (256u + pass * 16u + (wr - 8u) * 2u);
                    for (uint32_t c2 = 0; c2 < 16u; ++c2) {
                        const uint8_t *r0 = dn_codes + (size_t)(base_row + 2u * c2) * 512u + col;
                        const uint8_t *r1 = r0 + 512u;
                        *p++ = (uint8_t)(r0[0] | (r0[1] << 2) | (r1[0] << 4) | (r1[1] << 6));
                    }
                }
            }
        }
    }
}

/* Convert one Q4_ORIG_SLOT (843,776 B) -> Q4_FT_SLOT (794,624 B).
 * scratch must be at least (1024*2048) = 2,097,152 B (reused across slots by caller).
 * places[3072]: byte offsets of f32 scales inside orig_slot (0..1023 gate+up, 1024..3071 down).
 * If opt_fp16_scales != NULL, uses 3072 fp16 scales directly (Q4SCALE format) instead of orig_slot scales.
 */
static inline void q4_ft_pack_slot(const uint8_t *orig_slot, const uint32_t *places,
                                   const __fp16 *opt_fp16_scales, uint8_t *ft_slot, uint8_t *scratch2m) {
    /* 1. gate_up int2 -> [0 .. 524288) */
    q4_unpack_orig_mat2_u8(orig_slot + 0, scratch2m, 1024, 2048);
    q4_pack_ft_gu(scratch2m, ft_slot + 0);

    /* 2. gate_up fp16 scales (interleaved per tile) -> [524288 .. 526336) */
    __fp16 *gs_out = (__fp16 *)(ft_slot + 524288u);
    if (opt_fp16_scales) {
        for (uint32_t t = 0; t < 16u; ++t) {
            memcpy(gs_out + t * 64u,       opt_fp16_scales + t * 32u,        32u * sizeof(__fp16));
            memcpy(gs_out + t * 64u + 32u, opt_fp16_scales + 512u + t * 32u, 32u * sizeof(__fp16));
        }
    } else {
        for (uint32_t t = 0; t < 16u; ++t) {
            for (uint32_t k = 0; k < 32u; ++k) {
                float fg, fu;
                memcpy(&fg, orig_slot + places[t * 32u + k], 4);
                memcpy(&fu, orig_slot + places[512u + t * 32u + k], 4);
                gs_out[t * 64u + k]       = (__fp16)fg;
                gs_out[t * 64u + 32u + k] = (__fp16)fu;
            }
        }
    }

    /* 3. down int2 -> [526336 .. 788480) */
    q4_unpack_orig_mat2_u8(orig_slot + 557056u, scratch2m, 2048, 512);
    q4_pack_ft_dn(scratch2m, ft_slot + 526336u);

    /* 4. down fp16 scales -> [788480 .. 792576) */
    __fp16 *ds_out = (__fp16 *)(ft_slot + 788480u);
    if (opt_fp16_scales) {
        memcpy(ds_out, opt_fp16_scales + 1024u, 2048u * sizeof(__fp16));
    } else {
        for (uint32_t i = 0; i < 2048u; ++i) {
            float fd;
            memcpy(&fd, orig_slot + places[1024u + i], 4);
            ds_out[i] = (__fp16)fd;
        }
    }

    /* 5. Zero-pad tail [792576 .. 794624) (2,048 B to 4 KB O_DIRECT page boundary) */
    memset(ft_slot + Q4_FT_PAYLOAD, 0, Q4_FT_SLOT - Q4_FT_PAYLOAD);
}
