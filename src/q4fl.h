/* q4fl: the DFlash2 block drafter (incoai/Qwen4-35B-A3B-DFlash2) on the TPU: up to 7 guesses at once. Programs and weights: qwen4_dflash/tpu (gen.py, ../../w8/flash).
 * Its memory is a ring of the last 2,048 words: keys and values made only from what Qwen4 calculated for words that count (the inputs of its layers 20 24 28 32 36), never from guesses, so nothing has to be taken back. They lie as 4-bit weights inside the drafter's five layers, 4,096 cells = 1,024 places for pools of 4 words */
#pragma once
#include "q4eng.h"
enum { Q4FL_MOST = 7, Q4FL_WINDOW = 2048, Q4FL_CELLS = 4096, Q4FL_MASK = 248077 }; typedef struct q4fl q4fl;
q4fl * q4fl_open(q4eng * e, const char * dir, char * err, size_t errn);
void q4fl_reset(q4fl * f);                                                       /* another text */
void * q4fl_save(const q4fl * f, void * old); size_t q4fl_bytes(const void * s); void q4fl_load(q4fl * f, const void * s, int pos);      /* the ring as part of a snapshot (malloc); s = NULL: nothing known up to pos */
int q4fl_layer(int l);                                                           /* 0 .. 4 if the input of Qwen4's layer l is one of the five, else -1 */
void * q4fl_tap(q4fl * f, int i, q4buf * const * in);                            /* 8-word pass: in = res b E w sh in front of that layer. A request for q4be.wait, NULL = error */
int q4fl_ctx(q4fl * f, int first);                                               /* after the pass: starts the keys and values of its 8 words (positions from first on) */
int q4fl_keep(q4fl * f, int first, int n);                                       /* the first n of them count */
void * q4fl_tap16(q4fl * f, int i, int piece, int most, q4buf * const * in);     /* prompts: in = res b y sh of a piece of 16 words */
int q4fl_read(q4fl * f, int first, int n);                                       /* prompts: the n words of the block are finished */
int q4fl_guess(q4fl * f, int32_t tok, int pos, int want, int32_t * guess);       /* tok = the word at position pos (all before it are in the memory). 0 = ok */
/* gears: how many guesses the next pass should take (7, 3 or 1): the most words per ms, from how often guesses were right lately and what passes of each size really cost */
void q4fl_fresh(q4fl * f);      /* at the start of an answer: the same beginning every time, so the same request takes the same passes */
int q4fl_low(const q4fl * f, double least);      /* 1: over the last guesses (24 at least) fewer than this share were right */
int q4fl_gear(const q4fl * f); void q4fl_seen(q4fl * f, int guesses, int right, double pass_ms);
void q4fl_sleep(q4fl * f, int on); int q4fl_asleep(const q4fl * f);                /* on: prompts do not feed it (requests that do not use it); the words are missing in its memory then */
int q4fl_words(const q4fl * f);                                                  /* position up to which the memory reaches */
int q4fl_rows(q4eng * e, const int32_t * uniq, int n, q4buf * in1);              /* 4-bit rows of the output matrix for w8_pick */
typedef struct { long guesses; double ms, tpu_ms, wait_ms, rows_ms, keep_ms; } q4fl_stat; void q4fl_stats(q4fl * f, q4fl_stat * s, int reset);
