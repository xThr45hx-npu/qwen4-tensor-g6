/* q4sess: conversations on top of the engine: brings the engine to a list of words and reads again as little as possible. Snapshots (17 MB + 5.3 KB per word) are kept at useful places: end of the frame that all questions share, start of the last answers, and the end of a chat when another one begins. */
#pragma once
#include <stdint.h>
#include "q4eng.h"
typedef struct q4sess q4sess;
extern size_t q4s_limit;                                                  /* bytes that the words of parked chats may take (600 MB): over it the oldest snapshot goes, its text would have to be read again */
q4sess * q4s_open(q4eng * e, int snaps);                                  /* snaps: how many snapshots may be held (7 .. 14): 2 for frames, 2 for the start of the last answer, 2 for the last part of long texts (128 words before the end), the rest for chats that were left */
typedef struct { int kept, read; double ms; const char * how; } q4s_info;
int q4s_prompt(q4sess * s, const int32_t * ids, int n, int mark, int (*stop)(void *, int, int), void * u, q4s_info * i);      /* the engine has read exactly ids[0 .. n) and its head output is that of the last one. mark: a place inside worth a snapshot of its own (end of system text and tools), 0 = none. stop(u, read, all) is asked now and then, not 0 = stop. 0 = ready, -1 = error, -2 = stopped, -3 = does not fit */
/* for passes of many words (q4w8.c), which read the last word of a prompt themselves: on = the next q4s_prompt reads its words in blocks to the end and leaves no scores; next = the word behind them. q4s_took: the engine has read these words on its own */
/* the read beginning of a text on the storage, so that it does not have to be read again after a restart: files in `dir` (at most `most`, the one that was not used for the longest time goes first), valid for `key` only (model files, version). q4s_fixed: the
   next q4s_prompt keeps the state behind the first `at` words there, if at least Q4S_WORTH words had to be read for it. 0 = off */
enum { Q4S_WORTH = 4096 }; int q4s_disk(q4sess * s, const char * dir, uint64_t key, int most); void q4s_fixed(q4sess * s, int at);
void q4s_all(q4sess * s, int on, int32_t next); int q4s_took(q4sess * s, const int32_t * t, int n);
int q4s_word(q4sess * s, int32_t id);                                    /* one more word: 0 or -1 */
/* with the drafter: open a pass with the word chosen last and a guess for the one behind it (words = 2) or without (1); look at the scores; then close it with q4s_take (n of its words are right) or, if one more word is to be read, with q4s_draft, which also makes the guess for the word behind `next`. All: 0 or -1 */
int q4s_open_pass(q4sess * s, const int32_t * t, int words); int q4s_take(q4sess * s, int n); int q4s_draft(q4sess * s, int n, int32_t next);
int q4s_pos(const q4sess * s); void q4s_forget(q4sess * s); double q4s_mb(const q4sess * s);
int q4s_write(q4sess * s, const char * path); int q4s_read(q4sess * s, const char * path);      /* the present text with its state as a file, 7 MB per 1,024 words; 0 = ok */
