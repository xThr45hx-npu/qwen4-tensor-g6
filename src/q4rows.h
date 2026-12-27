/* q4rows: rows that stay on storage: the embedding (embed.bin of the export) and the n-gram table (160,003,584 rows of 128 values).
 * File of the table: 4,096 bytes head (q4ng_head), then one record per row: the codes (bits x 128 / 8 bytes, first value in the lowest bits), then its scale (fp16, little endian). value = (code - 2^(bits-1) + half) * scale;
 * half = 0.5 if flag 1 is set, else 0. Flag 2: the row was turned by H128 / sqrt(128) (H[i,j] = +1 if popcount(i & j) is even); q4r_ngram turns it back. */
#pragma once
#include <stdint.h>
typedef struct { char magic[8] /* "Q4NGRAM" */; uint32_t version /* 1 */, bits /* 2, 4 or 8 */, flags, dim /* 128 */; uint64_t rows; uint8_t src[32]; } q4ng_head;
typedef struct q4rows q4rows;
q4rows * q4r_open(const char * dir, const char * table, char * err, uint64_t errn);      /* dir: folder of embed.bin / .tsv; table may be NULL (then q4r_ngram fails) */
int q4r_embed(void * r, int tok, float * row);                       /* 2,048 values */
void q4r_ahead(q4rows * r, const int32_t * row16, int words);        /* starts to read the 16 rows of so many words (1 .. 1024, copied); q4r_ngram, asked in the same order, then only waits */
int q4r_ngram(void * r, const int32_t * row16, float * out);         /* 16 x 128 values; 0 = ok */
uint64_t q4r_have(q4rows * r);                                       /* rows that are in the file; less than all only if Q4_PARTIAL=1 (table still growing) */
void q4r_close(q4rows * r); double q4r_wait_ms(q4rows * r, long * calls);
