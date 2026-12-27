/* qchat: conversation -> token ids of Qwen4, exactly like Qwen's own encoder (hf/encoding_qwen4.py, Apache 2.0): the frame and the texts are tokenized piece by piece, frame with control tokens, texts without.
 * So nothing a user, a tool or a file contains can become a control token. Text only: pictures, videos and sound give an error. */
#pragma once
#include "qjson.h"
#include "qtok.h"
enum { QE_HIGH = 0, QE_XHIGH, QE_LOW, QE_OFF };      /* "Reasoning effort is set to ...": high is the model's default; OFF starts the answer with an empty <think></think> */
typedef struct { const char * text; const char * call; const int32_t * ids; int n; } qc_said;      /* an answer this server has given: its text without white space at the ends, the id of its first tool call or NULL, and its tokens between "<|im_start|>assistant\n" and "<|im_end|>" */
typedef struct { int effort, no_preserve, no_gen; const qc_said * said; int nsaid; } qc_opts;      /* no_preserve: thoughts from before the last question are left out; no_gen: no start of an answer at the end; said: an assistant message that is one of these (same call id, or same text and no other thoughts given) gets exactly those tokens: the engine then finds them in its state, thoughts included even if the client has dropped them */
typedef struct { char * text; size_t n; int special; const int32_t * ids; int nids; } qc_seg;      /* ids: these tokens instead of the text (memory of the caller) */
int qchat_segs(const js * messages, const js * tools, const qc_opts * o, qc_seg ** segs, char * err, size_t errn);      /* pieces, or -1 and a message for the client */
void qchat_free(qc_seg * s, int n);
int qchat_ids(const qtok * t, const qc_seg * s, int n, int32_t ** ids);      /* number of ids (malloc'd) */
int qchat_effort(const js * request, char * err, size_t errn);      /* enable_thinking + reasoning_effort of a request -> QE_*, or -1 (conflict / unknown) */
