/* qtok: tokenizer of Qwen4 (GGUF tokenizer.ggml.model "gpt2", pre "qwen4": byte-level BPE, a whole word found in the vocabulary is one token). Vocabulary and merges come from the head of any Qwen4 GGUF. Same ids as llama.cpp d5805a3 (test/). */
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct qtok qtok;
qtok * qtok_open(const char * gguf, char * err, size_t errn);      /* only the metadata is read: a file that ends after them is enough */
void qtok_free(qtok * t);
enum { QT_PLAIN = 0, QT_SPECIAL = 1 };                             /* PLAIN: everything is text, "<|im_end|>" typed by a user too. SPECIAL: control tokens are recognised */
int qtok_encode(const qtok * t, const char * s, size_t n, int mode, int32_t * ids, int max);      /* number of ids, also if it is more than max. n + 1 suffices for valid UTF-8, 3 n + 1 always */
const char * qtok_piece(const qtok * t, int32_t id, int * n);      /* the bytes of a token (control tokens: their name; unused ids: nothing) */
int qtok_special(const qtok * t, int32_t id);                      /* not a piece of text */
int32_t qtok_find(const qtok * t, const char * name);              /* control token by name, or -1 */
int qtok_n(const qtok * t);
const char * qtok_template(const qtok * t, size_t * n);            /* tokenizer.chat_template of the file, to check that qchat fits it */
