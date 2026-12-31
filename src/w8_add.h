/* w8_add.h : stores up to 8 new words in the attention caches of 10 layers (4 bits, pools of 4 words, index keys). Input buffer: the same places as sp_q4kvadd up to Q4KVA_KVN_OFF, then room for 8 words per layer */
#pragma once
#include <stdint.h>
#ifdef W8A_FLASH                              /* the ring of the DFlash2 drafter: up to 16 words, 5 layers, no index keys; k [5][16][2][256], then v */
#define W8A_T 16u
#define W8A_NL 5u
#define W8A_PARTS 5u
#define W8A_NAME w8f_out
#else
#define W8A_T 8u
#define W8A_NL 10u
#define W8A_PARTS 3u
#define W8A_NAME w8a_out
#endif
#define W8F_K 0u                             /* drafter: offsets behind Q4KVA_KVN_OFF */
#define W8F_V 163840u
#define W8F_IN_BYTES (Q4KVA_KVN_OFF + 2u * 163840u)
#define W8A_V 32768u                          /* per layer: +0 k, +W8A_V v, +W8A_IK ik; room for 16 rows, 8 are read */
#define W8A_IK 65536u
#define W8A_STRIDE 73728u
#define W8A_IN_BYTES (Q4KVA_KVN_OFF + 11u * W8A_STRIDE)
#define W8A_MAGIC 0x41384B51u
typedef struct { q4kvadd_lay_out part[W8A_NL][W8A_PARTS]; /* one record per pool that is touched, in order: at most 3 for 8 words */ uint32_t magic, seq; uint64_t cycles; } W8A_NAME;
