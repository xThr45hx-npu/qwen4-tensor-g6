/* q4rows.c: see q4rows.h */
#define _GNU_SOURCE
#include "q4rows.h"
#include "q4be.h"
#include "q4k.h"
#include "q4w.h"
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
enum { THR = 8, BIG = 1024 * 16, RMAX = 130 };
struct q4rows { q4wf e; const int8_t * eq; const uint16_t * es; int fd, rec; q4ng_head h; pthread_mutex_t m; pthread_cond_t work, fin; pthread_t th[THR]; int32_t * want; uint8_t * buf; char ok[BIG / 4]; int taken, done, n, bad, stop, at; double wait; long calls; };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void * reader(void * a) { q4rows * r = a; pthread_mutex_lock(&r->m); for (;;) { while (!r->stop && r->taken == r->n) pthread_cond_wait(&r->work, &r->m); if (r->stop) break; const int i = r->taken, k = r->n - i < 4 ? r->n - i : 4; r->taken += k; pthread_mutex_unlock(&r->m); int b = 0; for (int q = i; q < i + k; ++q) b |= pread(r->fd, r->buf + (size_t) q * RMAX, (size_t) r->rec, 4096 + (off_t) r->want[q] * r->rec) != r->rec; pthread_mutex_lock(&r->m); r->bad |= b; r->done += k; r->ok[i / 4] = 1; pthread_cond_broadcast(&r->fin); } pthread_mutex_unlock(&r->m); return NULL; }
q4rows * q4r_open(const char * dir, const char * table, char * err, uint64_t errn) { q4rows * r = calloc(1, sizeof *r); r->fd = -1; if (q4w_open(&r->e, dir, "embed", err, errn)) { free(r); return NULL; } r->eq = q4w_need(&r->e, "token_embd.q", "i8", (int64_t) VOC * D); r->es = q4w_need(&r->e, "token_embd.s", "f16", VOC); pthread_mutex_init(&r->m, NULL); pthread_cond_init(&r->work, NULL); pthread_cond_init(&r->fin, NULL); if (!table) return r;
    r->fd = open(table, O_RDONLY | O_CLOEXEC); if (r->fd < 0 || pread(r->fd, &r->h, sizeof r->h, 0) != sizeof r->h || memcmp(r->h.magic, "Q4NGRAM", 8) || r->h.version != 1 || r->h.dim != 128 || r->h.rows != 160003584 || (r->h.bits != 2 && r->h.bits != 4 && r->h.bits != 8)) { snprintf(err, errn, "%s: no n-gram table of this version", table); q4r_close(r); return NULL; }
    r->rec = (int) r->h.bits * 16 + 2; if (lseek(r->fd, 0, SEEK_END) != 4096 + (off_t) r->h.rows * r->rec && !getenv("Q4_PARTIAL")) { snprintf(err, errn, "%s: wrong size", table); q4r_close(r); return NULL; } posix_fadvise(r->fd, 0, 0, POSIX_FADV_RANDOM); r->want = malloc(BIG * 4); r->buf = malloc((size_t) BIG * RMAX); for (int i = 0; i < THR; ++i) pthread_create(&r->th[i], NULL, reader, r); return r; }
uint64_t q4r_have(q4rows * r) { if (!r || r->fd < 0) return 0; const uint64_t n = (uint64_t) (lseek(r->fd, 0, SEEK_END) - 4096) / (uint64_t) r->rec; return n < r->h.rows ? n : r->h.rows; }
void q4r_close(q4rows * r) { if (!r) return; if (r->th[0]) { pthread_mutex_lock(&r->m); r->stop = 1; pthread_cond_broadcast(&r->work); pthread_mutex_unlock(&r->m); for (int i = 0; i < THR; ++i) pthread_join(r->th[i], NULL); } if (r->fd >= 0) close(r->fd); q4w_close(&r->e); free(r->want); free(r->buf); free(r); }
static float h2f(uint16_t h) { __fp16 f; memcpy(&f, &h, 2); return (float) f; }
int q4r_embed(void * a, int t, float * o) { const q4rows * r = a; if (t < 0 || t >= VOC) return 1; const int8_t * q = r->eq + (size_t) t * D; const float s = h2f(r->es[t]); for (int i = 0; i < D; ++i) o[i] = q[i] * s; return 0; }
int q4r_embed_raw(void * a, int t, uint8_t * dst2056) { const q4rows * r = a; if (t < 0 || t >= VOC) return 1; memcpy(dst2056, &r->es[t], 2); memcpy(dst2056 + 8, r->eq + (size_t) t * D, D); return 0; }
void q4r_ahead(q4rows * r, const int32_t * w, int words) { if (r->fd < 0 || words < 1 || words > BIG / 16) return; pthread_mutex_lock(&r->m); while (r->done < r->n) pthread_cond_wait(&r->fin, &r->m); memcpy(r->want, w, (size_t) words * 64); memset(r->ok, 0, sizeof r->ok); r->taken = r->done = r->bad = r->at = 0; r->n = 16 * words; pthread_cond_broadcast(&r->work); pthread_mutex_unlock(&r->m); }
int q4r_ngram_raw(void * a, const int32_t * w, uint8_t * dst, int stride, uint32_t * out_bits, uint32_t * out_flags) { q4rows * r = a; if (r->fd < 0) return 1; const double t0 = now(); for (int i = 0; i < 16; ++i) if (w[i] < 0 || (uint64_t) w[i] >= r->h.rows) return 1; if (r->at + 16 > r->n || memcmp(r->want + r->at, w, 64)) q4r_ahead(r, w, 1); const int o0 = r->at; pthread_mutex_lock(&r->m); while (!(r->ok[o0 / 4] && r->ok[o0 / 4 + 1] && r->ok[o0 / 4 + 2] && r->ok[o0 / 4 + 3])) pthread_cond_wait(&r->fin, &r->m); const int bad = r->bad; pthread_mutex_unlock(&r->m); r->at += 16; r->wait += now() - t0; ++r->calls; if (bad) return 1;
    for (int k = 0; k < 16; ++k) memcpy(dst + (size_t) k * (size_t) stride, r->buf + (size_t) (o0 + k) * RMAX, (size_t) r->rec);
    if (out_bits) *out_bits = r->h.bits; if (out_flags) *out_flags = r->h.flags; return 0; }
int q4r_ngram(void * a, const int32_t * w, float * o) { q4rows * r = a; if (r->fd < 0) return 1; const double t0 = now(); for (int i = 0; i < 16; ++i) if (w[i] < 0 || (uint64_t) w[i] >= r->h.rows) return 1; if (r->at + 16 > r->n || memcmp(r->want + r->at, w, 64)) q4r_ahead(r, w, 1); const int o0 = r->at; pthread_mutex_lock(&r->m); while (!(r->ok[o0 / 4] && r->ok[o0 / 4 + 1] && r->ok[o0 / 4 + 2] && r->ok[o0 / 4 + 3])) pthread_cond_wait(&r->fin, &r->m); /* reads finish in any order, so every one of the four pieces has to say so itself */ const int bad = r->bad; pthread_mutex_unlock(&r->m); r->at += 16; r->wait += now() - t0; ++r->calls; if (bad) return 1;
    const int b = (int) r->h.bits; const float z = (float) (r->h.flags & 1) * .5f - (float) (1 << (b - 1)); for (int k = 0; k < 16; ++k) { const uint8_t * q = r->buf + (size_t) (o0 + k) * RMAX; uint16_t h; memcpy(&h, q + 16 * b, 2); const float s = h2f(h); float * y = o + 128 * k; for (int i = 0; i < 128; ++i) y[i] = ((float) (q[i * b / 8] >> (i * b % 8) & ((1 << b) - 1)) + z) * s; if (r->h.flags & 2) q4k_had(y, 128, 128); } return 0; }
double q4r_wait_ms(q4rows * r, long * c) { if (c) *c = r->calls; return r->wait; }

void q4r_into(q4rows * r, uint8_t * buf) { pthread_mutex_lock(&r->m); while (r->done < r->n) pthread_cond_wait(&r->fin, &r->m); r->buf = buf; r->n = r->taken = r->done = r->at = 0; pthread_mutex_unlock(&r->m); }
int q4r_block(q4rows * r, int from, int n, uint32_t * flags) { if (r->fd < 0 || r->h.bits != 4) return 1; const double t0 = now(); pthread_mutex_lock(&r->m); int bad = 16 * (from + n) > r->n; for (int i = from * 4; !bad && i < (from + n) * 4; ++i) while (!r->ok[i]) pthread_cond_wait(&r->fin, &r->m); bad |= r->bad; pthread_mutex_unlock(&r->m); r->wait += now() - t0; ++r->calls; *flags = r->h.flags; return bad; }
