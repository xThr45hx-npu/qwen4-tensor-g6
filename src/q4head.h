/* q4head: from the output of the head program to the next word: the best 64 by the 2-bit scores, scored again with the exact 4-bit rows, then sampling */
#pragma once
#include "q4w.h"
enum { Q4_CAND = 64 };
typedef struct { int32_t id; float l; } q4cand;
typedef struct { const uint8_t * q; const uint16_t * s; } q4head;      /* rows of `output` in head.bin (4 bit, 254 MB): mapped, only the rows needed are read */
void q4h_open(q4head * h, const q4wf * f);
void q4h_best(const q4head * h, const float * x, const uint16_t * y, q4cand c[Q4_CAND]);      /* x, y: outputs of the head program for one word; c: best first */
typedef struct { float temp, top_p, min_p, rep; int top_k, rep_n; uint64_t seed; } q4samp;      /* the model's own values: 1.0, 0.95, 0, 1.0, 20 */
int32_t q4h_pick(const q4cand c[Q4_CAND], q4samp * p, const int32_t * recent, int n, const int32_t * ban, int nban);      /* llama.cpp's order: repeat penalty, top_k, top_p, min_p, temperature; temp <= 0: the best one */
/* the same in two steps, for guessing: the distribution the next word is drawn from (what the settings leave of the 64, chances add up to 1), then the draw. q4h_pick = dist + draw */
typedef struct { int n, roll; int32_t id[Q4_CAND]; float l[Q4_CAND]; double p[Q4_CAND]; } q4dist;      /* roll: 0 = nothing to draw (greedy, or only one word left) */
void q4h_dist(const q4cand c[Q4_CAND], const q4samp * p, const int32_t * recent, int n, const int32_t * ban, int nban, q4dist * d);
void q4h_only(q4dist * d, int32_t id);                                                        /* this word for certain */
int32_t q4h_draw(const q4dist * d, q4samp * p); double q4h_unit(q4samp * p);                 /* the next random number, 0 .. 1 */
/* the drafter drew `guess` out of g; m = the model's own distribution for this place. The word that comes out follows m exactly, whatever g is (kept with chance min(1, m / g), otherwise drawn from what m has more than g). It equals `guess` if the guess was kept */
int32_t q4h_verify(const q4dist * m, const q4dist * g, int32_t guess, q4samp * p);
