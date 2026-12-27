/* q4ctx: the memory of the attention layers for texts of up to 131,072 words ("word" = token). Beyond 2,051 words the model reads, in every attention layer and for every word, only the best 512 finished pools of 4 words + the 0-3 words of the unfinished one.
 * - Store: keys and values of ALL words (4 bit) in ordinary memory, in pieces of 1,024 words that snapshots share (nothing is copied until a shared piece is written), and one 8-bit index key per pool.
 * - Live block: the 4,096 cells inside the weights of a layer = 1,024 places for pools. Where a pool lies does not matter (its position is in its turned keys). q4c_open chooses the pools of every word, brings the missing ones in (the plan of the places belongs to the text and is kept in snapshots, so the same words give the same bits) and writes one mask per word.
 * One caller at a time; q4c_choose spreads itself over threads. No NPU in here: the caller gives the three functions below. */
#pragma once
#include <stddef.h>
#include <stdint.h>
enum { Q4C_MAX = 131072 /* pool numbers go up to 32,767 = the most that int16_t holds (plan of the places) */, Q4C_POOL = 4, Q4C_LIVE = 1024, Q4C_BEST = 512, Q4C_PB = 2048, Q4C_CELLS = 4096, Q4C_BIG = 4096 /* places of the second live block: 16,384 cells, only for reading blocks of words */ };
extern int q4c_nbest, q4c_old, q4c_small;                    /* pools a word reads (512); so many words can all be read (2,051): up to there the program for all cells is used; up to so many words (4,096) blocks are read with the first live block, everything fits */
void q4c_test(int best, int small, int places, int big);      /* tests: fewer pools (1 .. 512) and fewer places in the two live blocks (more than twice / 16 times the pools), so that short texts reach every way. Before any text */
typedef struct q4ctx q4ctx; typedef struct q4csnap q4csnap;
typedef struct { int layers;                                  /* attention layers, numbered 0 .. layers - 1 here (at most 12) */
    const float * const * knorm, * const * qnorm;             /* [layers][128]: weights of the norm of index keys and queries */
    int threads;                                              /* for long prompts, 1 .. 8 */
    void (*put)(void * be, int layer, int big, const int * place, const uint8_t * const * pool, int n);      /* n pools of 2,048 B (layout below) into places of the live block (big = 0: 1,024 of them, 1: 4,096) of a layer, and make them visible to the NPU. Called from several threads at once, always for other places */
    void (*clean)(void * be, const void * p, size_t n);       /* the CPU has written these bytes, a program will read them */
    void * be; float * (*ks), * (*vs);                        /* ks[layer], vs[layer]: inputs `ks` and `vs` of the programs, [2 heads][4,096] f32 each */
    int big; float * (*ks2), * (*vs2);                        /* big = 1: there is a second live block of 16,384 cells for q4c_group (ks2, vs2: [2][16,384]); 0: q4c_group takes the first one */ } q4c_opts;
/* a pool of 4 words, 2,048 B: for head 0, 1: keys [8 blocks j / 32][16 pairs (j % 32) / 2][4 words], code j in the low, j + 1 in the high half; then for head 0, 1: values [16 blocks j / 16][2 pairs of words][16 = j % 16], first word of the pair low, second high. Codes + 8, empty 0x88 */
q4ctx * q4c_open(const q4c_opts * o, char * err, size_t errn);
void q4c_reset(q4ctx * c);                                    /* new text */
/* words that count: keys and values as the programs give them ([n][2][256] f32, turned), raw index keys [n][128]. All layers get the same words, in the same order. `first` = position of the first one (= words of this layer so far) */
void q4c_add(q4ctx * c, int layer, int first, int n, const float * kn, const float * vn, const float * ikr);
int q4c_words(const q4ctx * c, int layer);
void q4c_plain(q4ctx * c, int layer);                         /* up to 2,051 words: pool p into place p, for the programs that read every cell */
/* the choice for n words from position `first` on (iq [n][512] raw index queries). With ikr != NULL the words are not in the store yet (writing, n <= 2): their index keys are taken from there */
void q4c_choose(q4ctx * c, int layer, int first, int n, const float * iq, const float * ikr);
/* words a .. a + n - 1 of the last choice go into one call that begins with word `row0` of the choice and has T rows: brings their pools in, writes mask [T][4096] and om [T][T] (rows of the other words: harmless). Returns how many of the n words have room (at least 1): the caller runs the program for these and asks again for the rest */
int q4c_live(q4ctx * c, int layer, int row0, int T, int a, int n, float * mask, float * om);
/* long prompts: all words of the block are in the store (q4c_add), q4c_choose(.., ikr = NULL) has chosen for all of them. Then q4c_plan once, and per call q4c_next (picks up to T words whose pools fit into the live block together; w = numbers in the choice, 0 = none left) and q4c_group (brings the pools in, writes mask [T][16,384, without the big block 4,096] and om: every word reads itself out of the call, all others out of the live block). Not for layers with holes */
void q4c_plan(q4ctx * c); int q4c_big(const q4ctx * c);      /* after q4c_plan: which live block (and program) these calls use: 0 = 4,096 cells, 1 = 16,384 */
 int q4c_next(q4ctx * c, int layer, int T, int * w); void q4c_group(q4ctx * c, int layer, int T, const int * w, int n, float * mask, float * om);
void q4c_par(q4ctx * c, int n, int step, void (*fn)(q4ctx *, int, void *), void * arg);      /* its threads, for the caller's own work */
q4csnap * q4c_save(q4ctx * c); void q4c_drop(q4csnap * s); int q4c_load(q4ctx * c, const q4csnap * s, int same);      /* same: so many words at the beginning are the same in both */
int q4c_write(const q4csnap * s, void * file); q4csnap * q4c_read(void * file);      /* FILE *: a snapshot on storage, 5.7 MB per layer and 1,024 words x layers / 10; 0 = ok, NULL = broken */
size_t q4c_sum(const q4ctx * c, const q4csnap * const * v, int n);      /* memory of the pieces that only these snapshots hold, each piece once */
size_t q4c_bytes(const q4ctx * c); size_t q4c_snapbytes(const q4csnap * s);      /* memory of all pieces; of the pieces that only this snapshot holds */
typedef struct { long words, changed, copied, calls, split, cells; double score_ms, copy_ms, add_ms, seat_ms, mask_ms, live_ms, npu_score_tpu_ms, npu_score_fw_ms, npu_prep_ms; } q4c_stat;      /* words that chose (more than 512 pools); pools in the choice of a word that were not in that of the word before; pools copied; calls of q4c_live, of them with too many pools for one call */
void q4c_stats(q4ctx * c, int layer, q4c_stat * s, int reset);      /* layer -1: sum of all */
void q4c_set_npool(q4ctx * c, void * npool, int mode);              /* attach optional G6 NPU pool selector (mode 1 = MXU+RV64, 2 = MXU+NEON) */
void q4c_set_atchain(q4ctx * c, int max_pools, void ** p1_hosts, void ** ctrl_hosts, void ** kv_hosts, void (*fresh)(void * be, const void * p, size_t n));
void q4c_chain_prep(q4ctx * c, int layer, int first, int n);
int  q4c_chain_split(q4ctx * c, int layer);
void q4c_place(uint8_t * p1, int big, const int * place, const uint8_t * const * pool, int n);      /* the live block as it lies in the weight file of `at` (PROGRAMS.md section 6; p1 = start of the file) or the big one (p1 = its start, 8 MB): writes n pools and cleans their cache lines */
const uint16_t * q4c_chosen(const q4ctx * c, int word, int * n);      /* tests: the pools of one word of the last choice, rising */
