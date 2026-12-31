/* q4be: what the engine needs from the machine that runs the programs. Two of them: q4sw.c (exact math on the CPU, for tests) and q4npu.c (the NPU). The buffers and their layout are those of ../qwen4_ref/PROGRAMS.md in both. */
#pragma once
#include <stddef.h>
#include <stdint.h>
enum { D = 2048, NL = 40, NX = 256, NU = 8, VOC = 248320, CELLS = 4096, CELLS16 = 16384 /* K_APOST16 */, SLOT = 843776, CB = 0x20000, LG = 0x10000, WA = 0x44000, XBYTES = 0x21000, YBYTES = 0x45000, ROWB = 2 * D * 4 };
enum { K_DN, K_AT, K_PLE, K_HD, K_EX, K_DN16, K_AT16, K_EX16, K_MF, K_HM, K_HO, K_APRE, K_APOST, K_APRE16, K_APOST16, K_APOST16S, K_ATCHAIN, K_ATCHAIN64, K_DNEX, K_PICK, K_KVADD, K_PREP, K_DNEX3, K_8DN, K_8AT, K_8PLE, K_8HM, K_8HO, K_8EX, K_8ADD, K_8Y, K_8PICK, K_N };      /* K_8..: 8 words per pass (q4w8.h) */
enum { PT = 16, XROW0 = 4096, XB16 = PT * D * 4, EXP16 = 16 };                /* words per piece; loop for prompts: where its rows start, bytes of one block of rows, blocks per call that we use */
enum { MTP = 40 };                                                           /* the drafter's own layer: attention, with 256 experts of its own */
#define IS_AT(l) ((l) % 4 == 3 || (l) == MTP)
typedef struct { char * host; size_t size; void * h; } q4buf;
typedef struct q4be q4be;
struct q4be {
    const char * name; int sbytes;                                              /* bytes of one value of the DeltaNet state: 2 on the NPU (fp16), 4 in software (f32); the engine only allocates, clears and swaps it */
    q4buf * (*alloc)(q4be *, size_t); q4buf * (*view)(q4be *, q4buf *, size_t off, size_t n); void (*release)(q4be *, q4buf *);
    void (*clean)(q4be *, const void * p, size_t n);                            /* the CPU has written, a program will read */
    void (*fresh)(q4be *, const void * p, size_t n);                            /* a program has written, the CPU will read */
    void * (*submit)(q4be *, int kind, int layer, q4buf ** in, int ni, q4buf ** out, int no, int words);      /* keeps the order; NULL = error. words: how many rows count (a hint, software skips the others and fills them with a large finite number) */
    int (*wait)(q4be *, void * req, double * ms);                               /* 0 = ok; ms += time of the work itself */
    void (*places)(q4be *, int layer, int big, const int * place, const uint8_t * const * pool, int n);      /* pools of 4 words into the live block (big: the one for prompts, 16,384 cells) of an attention layer (q4ctx.h) */
    q4buf * slots; size_t expert;                                               /* memory of the experts: slot s at s * SLOT; expert = bytes that count in a slot */
    void * ctx;
    int early;                                                                  /* 1: a program writes its results while the caller runs, so they can be seen before the driver reports the end */
    void * npu_dev;                                                             /* g6_dev * when running on the G6 NPU, else NULL */
    int has_atchain;                                                            /* bit 0: 128k K_ATCHAIN bound; bit 1: 64k K_ATCHAIN64 (skip-WK1) bound */
    void * (*p1_host)(q4be *, int layer);                                       /* host VA of layer's unified p1 buffer (ATC_P1_TOTAL bytes for attention layers) */
    void * (*w_buf)(q4be *, int layer);                                         /* g6_buf * of all weights of a layer */
    void * (*wk_buf)(q4be *, int layer);                                        /* g6_buf * of layer's index keys for writing (2 x 2,228,224 B inside its weights), else NULL */
    int has_dnex;                                                               /* 1: K_DNEX (single-submit DeltaNet + Experts) bound */
    uint64_t h256_off;                                                          /* >0: byte offset of 32 KB Sylvester h256 inside slots (FreeTPU experts, expert=794624) */
    int has_atex;                                                               /* bit 0: 128k AT+EX bound; bit 1: 64k AT+EX bound */
    int has_exwt;                                                               /* 1: sp_ft_exm2_wt bound (writes Wt+meta to Y+0x40000) */
    int has_pick, has_kvadd, has_prep;                                          /* standalone RV64GCV control-core ops */
    size_t op_min_in0, op_min_in1, op_min_out;                                  /* template port minimum sizes (for Tachyon) */
    int has_dnex3;                                                              /* 1: K_DNEX3 (multi-layer DN+EX) bound to shared zero-copy wgrp[] */
    size_t dn3_stride;                                                          /* aligned per-layer p1 stride inside wgrp[b] */
    int has_w8;                                                                 /* 1: the programs for 8 words are bound (QWEN_W8 = their folder) */
    int direct;                                                                 /* 1: the storage writes missing experts straight into b->slots (O_DIRECT), 0: through the CPU */
};
/* the choice of the experts: ONE rule for the loop on the NPU, the software and the engine (PROGRAMS.md section 5) */
void q4_top8(const float * lg, int * ix);
int q4_choose(const float * lg, int words, int * id, float * w);                /* list of the different experts (word 0 first), w[2][16] = weight of list entry j for word t */
