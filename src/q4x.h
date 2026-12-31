/* q4x: the experts. All 256 of every layer lie ready made in one file, the last used ones of every layer in memory (LRU).
 * File: 64 KB head (q4x_head), then layer * 256 + expert pieces of SLOT bytes = 206 pages each. */
#pragma once
#include "q4be.h"
enum { Q4X_HEAD = 65536, Q4X_LAYERS = 41 };
typedef struct { char magic[8]; uint32_t version, slot, layers, experts, order /* 0 = software, 1 = NPU programs */, pad[3]; struct { uint32_t done, trained; uint8_t src[32]; } l[Q4X_LAYERS]; uint32_t crc[Q4X_LAYERS][NX]; } q4x_head;      /* src: sha256 of the export file the layer was made from; crc: CRC-32C of every piece */
typedef struct { char magic[8]; uint32_t version, layers, base, pad; uint32_t places[3072], places16[1024]; } q4x_shead;      /* "Q4SCALE"; row scales of all experts, trained later than the codes: 64 KB head, then layer x 256 experts x 3,072 fp16 (gate + up 1,024, down 2,048). places: where they stand in a slot as f32, places16: gate + up once more for the prompt loop; base: CRC-32C of the checksum table of the expert file they belong to */
typedef struct q4x q4x;
typedef void (*q4x_src)(void * ctx, int layer, int expert, char * dst);
typedef struct { const char * file; q4x_src src; void * ctx; int layers, slots, readers, check, first; const char * scales; } q4x_opts;      /* file, or src = a function that fills a slot (tests). slots per layer; readers: reads at once; check: compare the checksum of every piece that was read; first: layers below are not needed (tests); scales: other row scales for the same experts (q4x_shead), or NULL */
q4x * q4x_open(const q4x_opts * o, q4be * b, char * err, size_t errn);      /* uses b->slots: layers x slots of them */
void q4x_table(q4x * x, int layer, int16_t * tab);                          /* where the loop of this layer looks up its slots; filled at once, later kept up to date (and cleaned) */
void q4x_table2(q4x * x, int layer, int16_t * tab);                         /* optional second mirror table for chained AT+EX */
int q4x_need(q4x * x, int layer, const int * id, int n, int * row);         /* marks the experts as used and starts to read the missing ones; returns how many, row[] = their places in id[]. The table still says "not here" for them */
int q4x_ready(q4x * x);                                                     /* sleeps until everything is there and enters it into the tables; not 0 = read error */
int q4x_slot(const q4x * x, int layer, int expert);                         /* slot in b->slots or -1 */
/* prompts: a block of words may need more experts of a layer than there are slots, so the caller orders the loads itself. All from one thread; q4x_ready at the end enters everything into the tables */
int q4x_state(const q4x * x, int layer, int expert);                        /* -1 not here, 0 on its way, 1 here */
int q4x_load(q4x * x, int layer, int expert, const char * keep);            /* starts to load it into the slot that was used longest ago among those whose expert has keep[expert] == 0; 0 = started, 1 = no such slot */
int q4x_wait(q4x * x, int layer, int expert);                               /* sleeps until it is here; not 0 = read error */
void q4x_age(q4x * x, int layer, int expert, uint64_t age); uint64_t q4x_clock(q4x * x, uint64_t add);      /* when it was used last; clock: returns the time and moves it on */
void q4x_awake(q4x * x, int on);                                            /* while writing: a 4 KB read every 0.5 ms keeps the storage awake */
void q4x_boost(q4x * x, int on); void q4x_ring(q4x * x, int on); int q4x_has(const q4x * x);      /* Android's read boost for the storage; reading in one call; what is on */
void q4x_forget(q4x * x);                                                   /* empties the memory (tests) */
typedef struct { long used, missed; double wait_ms, read_ms; } q4x_stat; void q4x_stats(q4x * x, q4x_stat * s, int reset);
void q4x_close(q4x * x); uint32_t q4x_crc(const void * p, size_t n);
