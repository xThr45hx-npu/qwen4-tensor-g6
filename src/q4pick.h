/* q4pick: the choice of the pools for blocks of words (reading long texts), all of it on the NPU: index keys and queries (sp_index), scores (sp_pscore16), the best 512 per word (sp_pools). Programs: Tensor_G6_runtime/kernels/pools. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "npu_g6.h"
typedef struct q4pick q4pick;
typedef struct { g6_dev * dev; const char * dir; int layers, most /* words of a block */; const float * const * gk, * const * gq; } q4pick_opts;
q4pick * q4pick_open(const q4pick_opts * o, char * err, size_t errn);
g6_buf * q4pick_raw(q4pick * p);                              /* where the attention program puts raw queries f32 [most][4][128], then raw keys f32 [most][128] */
/* l: number of the attention layer, 0 .. layers - 1 */
void * q4pick_group(q4pick * p, int l, g6_buf * arena, g6_buf * kv, g6_buf * scales, g6_buf * weights);      /* starts sp_group (group.h) for the next block in the ring at the beginning of arena; a request for g6_wait, NULL = error */
/* keys and values of n words from position first on, in 4 bits into the cache kv (pools of maxp x 2,048 B, then scales, then one byte a word); kn[k], vn[k] = where in arena the 16 words of piece k lie. Not waited for: NULL = error */
void * q4pick_front(q4pick * p, g6_buf * arena, g6_buf * raw, g6_buf * hist);      /* starts sp_front (front.h) for the next block in its ring; NULL = error */
enum { Q4PICK_STORES = 8 };      /* slot 0 .. 7: so many may wait in line, each with its own */
void * q4pick_store(q4pick * p, int slot, int first, int n, g6_buf * arena, const unsigned * kn, const unsigned * vn, g6_buf * kv, int maxp);
int q4pick_positions(q4pick * p, int pos, int n, g6_buf * cs);      /* cos, sin f32 [n][64] of the words from position pos on */
/* the block of n words from position `first` on: its finished pools become keys (16-word weights; wk: also the weights of the 2-word program, or NULL), then every word gets its pools. carry = raw keys [first % 4][128] of the words before it in the same pool. ids [n][512] rising, nid [n] */
int q4pick_run(q4pick * p, int l, int first, int n, int best, const float * carry, g6_buf * wk, uint16_t * ids, int * nid);
void q4pick_look(double * tries, double * cycles);      /* since the last call, per 16 words: second looks, cycles of the picking */
/* only the index keys of the block, out of the raw ones behind the queries in q4pick_raw; l = layers (the drafter's): only wk */
int q4pick_keys(q4pick * p, int l, int first, int n, const float * carry, g6_buf * wk);
void q4pick_get2(const void * wk, int pool, int8_t * q, float * s);      /* a key out of the weights for 2 words */
int q4pick_have(const q4pick * p, int l); void q4pick_keep(q4pick * p, int l, int pools);      /* so many pools of a layer are in its weights; keep: the first `pools` still count */
void q4pick_put(q4pick * p, int l, int pool, const int8_t * q, float s); void q4pick_put_end(q4pick * p, int l, int from, int to);      /* keys that were made elsewhere (while writing, saved states) */
void q4pick_get(q4pick * p, int l, int pool, int8_t * q, float * s);      /* a key as the NPU made it */
