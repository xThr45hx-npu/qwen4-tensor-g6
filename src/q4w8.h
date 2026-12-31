/* q4w8: 8 words in one pass (the word that is certain + 7 guesses), then the right ones are kept. Undo costs nothing: a pass leaves every word's update behind on its own, the next one takes in only those that were right (../../dn/patch8.py). */
#pragma once
#include "q4eng.h"
typedef struct q4w8 q4w8;
typedef struct { long passes, words, experts, missing, stops, again; double pick_ms, slow_ms /* longest wait for a choice */, add_ms /* storing on the TPU */, idle_ms /* the TPU waited for experts inside a call */, ms, wait_ms, load_ms, tpu_ms, commit_ms; } q4w8_stat;
q4w8 * q4w8_open(q4eng * e, char * err, size_t errn);
void q4w8_stay(q4w8 * w, int on);                                /* tests. 1: the expert program waits for missing experts itself, 2: the TPU stores the new words; default 3 */
int q4w8_enter(q4w8 * w);                                       /* from the 2-word form or a prompt to the 8-word form (the update that is still pending goes along) */
int q4w8_leave(q4w8 * w);                                       /* back: one call per linear layer writes the finished state */
int q4w8_fits(q4w8 * w, int words);                            /* 1: a pass may start at a text of so many words */
int q4w8_long(q4w8 * w);                                        /* 1: texts beyond 2,051 words are possible here */
int q4w8_pass(q4w8 * w, const int32_t * tok, int words);        /* words 1 .. 8 behind the accepted ones; 0 = ok */
struct q4fl; void q4w8_flash(q4w8 * w, struct q4fl * fl);         /* the passes feed this drafter */
int q4w8_check(q4w8 * w, int32_t * id, float * score);         /* after a pass: the best word behind each of its words */
const void * q4w8_cands(q4w8 * w, int row);                   /* q4cand [64] of a row after q4w8_check, best first */
void q4w8_abort(q4w8 * w);
int q4w8_accept(q4w8 * w, int n);                               /* the first n of them count (1 .. words) */
const float * q4w8_h(q4w8 * w, int t); const uint16_t * q4w8_filter(q4w8 * w, int t);      /* row t: rotated input of the output matrix, bf16 scores of the 2-bit matrix */
int q4w8_best(q4w8 * w, int t, int n, int32_t * id, float * score);      /* best word after row t .. t + n - 1 (n = 1 or 2) by the 4-bit rows, on the TPU */
void q4w8_stats(q4w8 * w, q4w8_stat * s, int reset);
int q4w8_layers(q4w8 * w, const int32_t * tok);             /* tests */
const void * q4w8_state(q4w8 * w, int l, size_t * n);           /* tests: the committed state of a linear layer, after q4w8_leave */
