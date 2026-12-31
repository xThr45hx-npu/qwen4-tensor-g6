/* q4x.c: see q4x.h */
#define _GNU_SOURCE
#include "q4x.h"
#include <arm_acle.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <linux/io_uring.h>
#include <unistd.h>
#include <spawn.h>
#include <sys/wait.h>
extern char ** environ;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
uint32_t q4x_crc(const void * p, size_t n) { const uint64_t * q = p; uint32_t c = 0xffffffffu; for (size_t i = 0; i < n / 8; ++i) c = __crc32cd(c, q[i]); return ~c; }
typedef struct { int l, e, slot; } job;
/* missing experts of a layer in one system call (io_uring, no library, no reader thread is woken): every expert in 4 pieces at once, one sleep until all are there. Only with direct loading; prompts keep the readers */
enum { UPARTS = 4, UMOST = 64 };
typedef struct { int fd, n, left; char * sq, * cq; struct io_uring_sqe * e; struct io_uring_params p; job j[UMOST]; } ring;
struct q4x { q4x_opts o; q4be * b; int fd, total, global; q4x_head * h; int16_t * tab[Q4X_LAYERS], * tab2[Q4X_LAYERS]; int16_t (*own)[NX]; int16_t * who_l, * who_e, * prev, * next, head, tail, lcnt[Q4X_LAYERS]; uint64_t * age, clock; job q[1024]; long nq, taken, done, entered; int bad, stop, awake; int8_t * busy; ring * u; int noring, rb; pthread_mutex_t m; pthread_cond_t work, fin, wk; pthread_t th[8], aw; q4x_stat st; double first; const q4x_shead * sh; };      /* own: global slot of (layer, expert) or -1; who_l/who_e: owner of each global slot */
static void enter(q4x * x, int l, int e);
static void lru_reset(q4x * x) { memset(x->own, 255, sizeof *x->own * Q4X_LAYERS); memset(x->lcnt, 0, sizeof x->lcnt); for (int s = 0; s < x->total; ++s) { x->who_l[s] = -1; x->who_e[s] = -1; x->age[s] = 0; x->busy[s] = 0; x->prev[s] = (int16_t) (s - 1); x->next[s] = (int16_t) (s + 1 < x->total ? s + 1 : -1); } x->head = 0; x->tail = (int16_t) (x->total - 1); }
static void lru_touch(q4x * x, int s) { if (x->head == s) return; const int p = x->prev[s], n = x->next[s]; if (p >= 0) x->next[p] = (int16_t) n; if (n >= 0) x->prev[n] = (int16_t) p; else x->tail = (int16_t) p; x->prev[s] = -1; x->next[s] = x->head; if (x->head >= 0) x->prev[x->head] = (int16_t) s; else x->tail = (int16_t) s; x->head = (int16_t) s; }
static int finish(q4x * x, const job * j, char * d, char * tmp, int direct) { const size_t SB = x->b->expert;
    if (x->o.check && q4x_crc(tmp, SB) != x->h->crc[j->l][j->e]) { fprintf(stderr, "expert %d of layer %d: wrong checksum\n", j->e, j->l); return 1; }
    if (x->sh) { const __fp16 * s = (const __fp16 *) ((const char *) x->sh + Q4X_HEAD) + ((size_t) j->l * NX + (size_t) j->e) * 3072;
        if (x->h->order == 2) { __fp16 * gs = (__fp16 *) (tmp + 524288u); for (int t = 0; t < 16; ++t) { memcpy(gs + t * 64, s + t * 32, 64); memcpy(gs + t * 64 + 32, s + 512 + t * 32, 64); } memcpy(tmp + 788480u, s + 1024, 4096); }
        else { for (int i = 0; i < 3072; ++i) { const float f = s[i]; memcpy(tmp + x->sh->places[i], &f, 4); } for (int i = 0; i < 1024; ++i) { const float f = s[i]; memcpy(tmp + x->sh->places16[i], &f, 4); } } }
    if (direct) { if (x->sh) { if (x->h->order == 2) { x->b->clean(x->b, d + 524288, 2048); x->b->clean(x->b, d + 788480, 4096); } else x->b->clean(x->b, d, SB); } return 0; }   /* only the row scales went through the CPU */
    memcpy(d, tmp, SB); x->b->clean(x->b, d, SB); return 0; }
static int fetch(q4x * x, const job * j, char * tmp) { const size_t SB = x->b->expert; char * d = x->b->slots->host + (size_t) j->slot * SB; const int direct = x->b->direct && !x->o.src; if (direct) tmp = d; if (x->o.src) { x->o.src(x->o.ctx, j->l, j->e, d); return 0; }
    const off_t at = Q4X_HEAD + (off_t) (j->l * NX + j->e) * (off_t) SB; size_t k = 0; while (k < SB) { const ssize_t r = pread(x->fd, tmp + k, SB - k, at + (off_t) k); if (r < 0 && errno == EINTR) continue; if (r <= 0) { fprintf(stderr, "expert %d of layer %d: %s\n", j->e, j->l, r ? strerror(errno) : "file too short"); return 1; } k += (size_t) r; }
    return finish(x, j, d, tmp, direct); }
#define RG(b, o) ((_Atomic uint32_t *) (void *) ((b) + (o)))
static ring * ring_open(void) { ring * u = calloc(1, sizeof *u); u->fd = (int) syscall(__NR_io_uring_setup, UMOST * UPARTS, &u->p); if (u->fd < 0) { free(u); return NULL; } fcntl(u->fd, F_SETFD, FD_CLOEXEC); size_t a = u->p.sq_off.array + u->p.sq_entries * 4, b = u->p.cq_off.cqes + u->p.cq_entries * sizeof(struct io_uring_cqe); if (b > a) a = b;
    if (!(u->p.features & IORING_FEAT_SINGLE_MMAP)) { close(u->fd); free(u); return NULL; } u->sq = u->cq = mmap(NULL, a, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_SQ_RING); u->e = mmap(NULL, u->p.sq_entries * sizeof *u->e, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_SQES); if (u->sq == MAP_FAILED || u->e == MAP_FAILED) { close(u->fd); free(u); return NULL; } return u; }
static int ring_send(q4x * x) { ring * u = x->u; const size_t SB = x->b->expert, P = (SB / UPARTS + 4095) & ~(size_t) 4095; uint32_t t = atomic_load(RG(u->sq, u->p.sq_off.tail)), n = 0; const uint32_t m = *(uint32_t *) (void *) (u->sq + u->p.sq_off.ring_mask);
    for (int i = 0; i < u->n; ++i) { const job * j = &u->j[i]; const uint64_t at = Q4X_HEAD + (uint64_t) (j->l * NX + j->e) * SB; char * d = x->b->slots->host + (size_t) j->slot * SB; for (size_t o = 0; o < SB; o += P, ++n) { const uint32_t k = (t + n) & m; struct io_uring_sqe * q = &u->e[k]; memset(q, 0, sizeof *q); q->opcode = IORING_OP_READ; q->fd = x->fd; q->addr = (uint64_t) (uintptr_t) (d + o); q->len = (uint32_t) (o + P > SB ? SB - o : P); q->off = at + o; q->user_data = (uint64_t) i << 32 | q->len; ((uint32_t *) (void *) (u->sq + u->p.sq_off.array))[k] = k; } }
    atomic_store(RG(u->sq, u->p.sq_off.tail), t + n); u->left = (int) n; for (uint32_t k = 0; k < n;) { const long r = syscall(__NR_io_uring_enter, u->fd, n - k, 0, 0, NULL, 0); if (r < 0) { if (errno == EINTR || errno == EAGAIN) continue; perror("io_uring"); return 1; } k += (uint32_t) r; } return 0; }
static int ring_wait(q4x * x) { ring * u = x->u; uint64_t again = 0; int bad = 0; const uint32_t m = *(uint32_t *) (void *) (u->cq + u->p.cq_off.ring_mask);
    while (u->left) { uint32_t h = atomic_load(RG(u->cq, u->p.cq_off.head)), e = atomic_load(RG(u->cq, u->p.cq_off.tail)); if ((int) (e - h) < u->left && syscall(__NR_io_uring_enter, u->fd, 0, u->left, IORING_ENTER_GETEVENTS, NULL, 0) < 0 && errno != EINTR) { perror("io_uring"); return 1; }
        for (e = atomic_load(RG(u->cq, u->p.cq_off.tail)); h != e; ++h, --u->left) { const struct io_uring_cqe * c = (const struct io_uring_cqe *) (void *) (u->cq + u->p.cq_off.cqes) + (h & m); if (c->res != (int) (uint32_t) c->user_data) again |= 1ull << (c->user_data >> 32); } atomic_store(RG(u->cq, u->p.cq_off.head), h); }
    for (int i = 0; i < u->n; ++i) { const job * j = &u->j[i]; char * d = x->b->slots->host + (size_t) j->slot * x->b->expert; bad |= again >> i & 1 ? fetch(x, j, d) : finish(x, j, d, d, 1); x->busy[j->slot] = 0; if (x->own[j->l][j->e] == j->slot) enter(x, j->l, j->e); } u->n = 0; return bad; }
static void * reader(void * a) { q4x * x = a; const size_t SB = x->b->expert; char * t; if (posix_memalign((void **) &t, 4096, SB)) abort(); pthread_mutex_lock(&x->m); for (;;) { while (!x->stop && x->taken == x->nq) pthread_cond_wait(&x->work, &x->m); if (x->stop) break; const job j = x->q[x->taken++ & 1023]; pthread_mutex_unlock(&x->m); const double s = now(); const int r = fetch(x, &j, t); const double e = now() - s; pthread_mutex_lock(&x->m); x->bad |= r; x->st.read_ms += e; __atomic_store_n(&x->busy[j.slot], 0, __ATOMIC_RELEASE); ++x->done; pthread_cond_signal(&x->fin); } pthread_mutex_unlock(&x->m); free(t); return NULL; }
static void * keep(void * a) { q4x * x = a; const size_t SB = x->b->expert; void * t; if (posix_memalign(&t, 4096, 4096)) abort(); uint32_t v = 1; pthread_mutex_lock(&x->m); while (!x->stop) { if (!x->awake) { pthread_cond_wait(&x->wk, &x->m); continue; } pthread_mutex_unlock(&x->m); v ^= v << 13; v ^= v >> 17; v ^= v << 5; if (pread(x->fd, t, 4096, Q4X_HEAD + (off_t) (v % (unsigned) ((x->o.layers - x->o.first) * NX) + (unsigned) (x->o.first * NX)) * (off_t) SB) < 0) { /* the real reads report errors */ } usleep(500); pthread_mutex_lock(&x->m); } pthread_mutex_unlock(&x->m); free(t); return NULL; }
q4x * q4x_open(const q4x_opts * o, q4be * b, char * err, size_t errn) { q4x * x = calloc(1, sizeof *x); x->o = *o; x->b = b; x->fd = -1; pthread_mutex_init(&x->m, NULL); pthread_cond_init(&x->work, NULL); pthread_cond_init(&x->fin, NULL); pthread_cond_init(&x->wk, NULL);
    const size_t SB = b->expert;
    if (o->layers > Q4X_LAYERS || o->slots < 16 || o->slots > 256 || (size_t) o->layers * (size_t) o->slots * SB > b->slots->size) { snprintf(err, errn, "experts: %d layers x %d slots do not fit into %zu bytes", o->layers, o->slots, b->slots->size); free(x); return NULL; }
    if (!o->src) { x->h = malloc(sizeof *x->h); const int f = open(o->file, O_RDONLY | O_CLOEXEC); const ssize_t n = f < 0 ? -1 : pread(f, x->h, sizeof *x->h, 0); if (f >= 0) close(f); if (n != (ssize_t) sizeof *x->h || memcmp(x->h->magic, "Q4EXPRT", 8) || x->h->version != 1 || x->h->slot != SB || x->h->experts != NX || (int) x->h->layers < o->layers) { snprintf(err, errn, "%s: no expert file of this version (slot=%u want=%zu)", o->file, x->h->slot, SB); free(x->h); free(x); return NULL; }
        for (int l = o->first; l < o->layers; ++l) if (!x->h->l[l].done) { snprintf(err, errn, "%s: layer %d is not in it yet", o->file, l); free(x->h); free(x); return NULL; } x->fd = open(o->file, O_RDONLY | O_DIRECT | O_CLOEXEC); if (x->fd < 0) { snprintf(err, errn, "%s: %s", o->file, strerror(errno)); free(x->h); free(x); return NULL; } }
    if (o->scales) { const int f = open(o->scales, O_RDONLY | O_CLOEXEC); struct stat t; const size_t n = Q4X_HEAD + (size_t) Q4X_LAYERS * NX * 6144; const void * m = f >= 0 && !fstat(f, &t) && (size_t) t.st_size == n ? mmap(NULL, n, PROT_READ, MAP_SHARED, f, 0) : MAP_FAILED; if (f >= 0) close(f); x->sh = m == MAP_FAILED ? NULL : m; if (!x->sh || !x->h || memcmp(x->sh->magic, "Q4SCALE", 8) || x->sh->version != 1 || x->sh->layers != Q4X_LAYERS || (x->sh->base != q4x_crc(x->h->crc, sizeof x->h->crc) && !(x->h->order == 2 && x->sh->base == x->h->pad[0]))) { snprintf(err, errn, "%s: no row scales for this expert file", o->scales); return NULL; } }
    x->total = o->layers * o->slots; const char * gl = getenv("QWEN_GLOBAL_LRU"); x->global = !(gl && !strcmp(gl, "0"));
    x->own = malloc(sizeof *x->own * Q4X_LAYERS); x->who_l = malloc((size_t) x->total * sizeof *x->who_l); x->who_e = malloc((size_t) x->total * sizeof *x->who_e); x->prev = malloc((size_t) x->total * sizeof *x->prev); x->next = malloc((size_t) x->total * sizeof *x->next); x->age = malloc((size_t) x->total * sizeof *x->age); x->busy = malloc((size_t) x->total * sizeof *x->busy); lru_reset(x);
    if (x->o.readers < 1) x->o.readers = 1; if (x->o.readers > 8) x->o.readers = 8;
    for (int i = 0; i < x->o.readers; ++i) pthread_create(&x->th[i], NULL, reader, x); if (x->fd >= 0) pthread_create(&x->aw, NULL, keep, x); if (b->direct && !o->src && x->fd >= 0 && geteuid() == 0) { const char * g = getenv("QWEN_URING"); if (!g || *g != '0') x->u = ring_open(); }      /* only as root: Android stops an app that asks for io_uring; then the readers do it as before */ return x; }
static void enter(q4x * x, int l, int e) { if (x->tab[l]) { x->tab[l][e] = x->own[l][e]; x->b->clean(x->b, x->tab[l] + e, 2); } if (x->tab2[l]) { x->tab2[l][e] = x->own[l][e]; x->b->clean(x->b, x->tab2[l] + e, 2); } }
void q4x_table(q4x * x, int l, int16_t * t) { x->tab[l] = t; for (int e = 0; e < NX; ++e) enter(x, l, e); }
void q4x_table2(q4x * x, int l, int16_t * t) { x->tab2[l] = t; for (int e = 0; e < NX; ++e) enter(x, l, e); }
int q4x_slot(const q4x * x, int l, int e) { return x->own[l][e]; }
int q4x_need(q4x * x, int l, const int * id, int n, int * row) { int m = 0; const uint64_t mark = x->clock; for (int i = 0; i < n; ++i) { const int s = x->own[l][id[i]]; if (s >= 0) { x->age[s] = ++x->clock; if (x->global) lru_touch(x, s); } } x->st.used += n; pthread_mutex_lock(&x->m);
    for (int i = 0; i < n; ++i) { if (x->own[l][id[i]] >= 0) continue; int v;
        if (x->global) { v = x->tail; while (v >= 0 && (x->busy[v] || (x->who_l[v] == l && x->age[v] > mark))) v = x->prev[v]; if (v < 0) { fprintf(stderr, "q4x: no free global slot (l=%d)\n", l); abort(); } }
        else { const int base = l * x->o.slots; v = base; for (int s = base + 1; s < base + x->o.slots; ++s) if (x->age[s] < x->age[v]) v = s; }
        if (x->who_l[v] >= 0) { const int ol = x->who_l[v], oe = x->who_e[v]; x->own[ol][oe] = -1; --x->lcnt[ol]; enter(x, ol, oe); }
        x->who_l[v] = (int16_t) l; x->who_e[v] = (int16_t) id[i]; x->own[l][id[i]] = (int16_t) v; ++x->lcnt[l]; x->age[v] = ++x->clock; if (x->global) lru_touch(x, v); __atomic_store_n(&x->busy[v], 1, __ATOMIC_RELEASE); if (x->u && !x->u->left && !x->noring && x->u->n < UMOST) x->u->j[x->u->n++] = (job) { l, id[i], v }; else x->q[x->nq++ & 1023] = (job) { l, id[i], v }; row[m++] = i; }
    if (m) { if (!x->st.missed) x->first = now(); x->st.missed += m; if (x->taken < x->nq) pthread_cond_broadcast(&x->work); } pthread_mutex_unlock(&x->m); if (x->u && x->u->n && !x->u->left && ring_send(x)) x->bad = 1; return m; }
int q4x_ready(q4x * x) { const double s = now(); if (x->u && x->u->n && ring_wait(x)) x->bad = 1; pthread_mutex_lock(&x->m); while (x->done < x->nq) pthread_cond_wait(&x->fin, &x->m); const long n = x->nq; const int bad = x->bad; pthread_mutex_unlock(&x->m); for (; x->entered < n; ++x->entered) { const job j = x->q[x->entered & 1023]; if (x->own[j.l][j.e] == j.slot) enter(x, j.l, j.e); } x->st.wait_ms += now() - s; return bad; }
int q4x_state(const q4x * x, int l, int e) { const int v = x->own[l][e]; return v < 0 ? -1 : !__atomic_load_n(&x->busy[v], __ATOMIC_ACQUIRE); }
uint64_t q4x_clock(q4x * x, uint64_t add) { const uint64_t t = x->clock; x->clock += add; return t; } void q4x_age(q4x * x, int l, int e, uint64_t a) { const int v = x->own[l][e]; if (v >= 0) { x->age[v] = a; if (x->global) lru_touch(x, v); } }
int q4x_load(q4x * x, int l, int e, const char * keep) { int v = -1;
    if (x->global) {
        if (x->lcnt[l] >= x->o.slots) { for (int s = x->tail; s >= 0; s = x->prev[s]) if (x->who_l[s] == l && !__atomic_load_n(&x->busy[s], __ATOMIC_ACQUIRE) && !keep[x->who_e[s]]) { v = s; break; } }
        if (v < 0) { for (int s = x->tail; s >= 0; s = x->prev[s]) { const int ol = x->who_l[s], oe = x->who_e[s]; if (!__atomic_load_n(&x->busy[s], __ATOMIC_ACQUIRE) && !(ol == l && oe >= 0 && keep[oe])) { v = s; break; } } }
    }
    else { const int base = l * x->o.slots; for (int s = base; s < base + x->o.slots; ++s) { const int o = x->who_e[s]; if (o >= 0 && (keep[o] || __atomic_load_n(&x->busy[s], __ATOMIC_ACQUIRE))) continue; if (v < 0 || o < 0 || (x->who_e[v] >= 0 && x->age[s] < x->age[v])) v = s; if (o < 0) break; } }
    if (v < 0) return 1; pthread_mutex_lock(&x->m); while (x->nq - x->entered >= 1023) { /* keep the ring from running over: enter what is done */ while (x->done < x->nq) pthread_cond_wait(&x->fin, &x->m); pthread_mutex_unlock(&x->m); q4x_ready(x); pthread_mutex_lock(&x->m); }
    if (x->who_l[v] >= 0) { const int ol = x->who_l[v], oe = x->who_e[v]; x->own[ol][oe] = -1; --x->lcnt[ol]; enter(x, ol, oe); }
    x->who_l[v] = (int16_t) l; x->who_e[v] = (int16_t) e; x->own[l][e] = (int16_t) v; ++x->lcnt[l]; x->age[v] = x->clock; if (x->global) lru_touch(x, v); __atomic_store_n(&x->busy[v], 1, __ATOMIC_RELEASE); x->q[x->nq++ & 1023] = (job) { l, e, v }; ++x->st.missed; pthread_cond_signal(&x->work); pthread_mutex_unlock(&x->m); return 0; }
int q4x_wait(q4x * x, int l, int e) { const int v = x->own[l][e]; if (v < 0) return 1; if (x->u && x->u->n && ring_wait(x)) x->bad = 1; const double s = now(); pthread_mutex_lock(&x->m); while (x->busy[v]) pthread_cond_wait(&x->fin, &x->m); const int b = x->bad; pthread_mutex_unlock(&x->m); x->st.wait_ms += now() - s; return b; }
void q4x_awake(q4x * x, int on) { static int use = -1; if (use < 0) { const char * g = getenv("QWEN_RBOOST"); use = !g || *g != '0'; } if (use) { q4x_boost(x, on); if (x->rb) on = 0; }      /* with the boost the storage needs no small reads to stay awake */
    pthread_mutex_lock(&x->m); x->awake = on && x->fd >= 0; pthread_cond_signal(&x->wk); pthread_mutex_unlock(&x->m); }
/* Android's own switch for reading AI models from storage (its PowerHAL turns it on for 10 s with AI_MODEL_READ_BOOST): on while writing, the old value back afterwards. Needs root; without it nothing happens.
 * The guard: a small process of its own that waits for our end, however it comes, and puts the old value back */
#define RBOOST "/dev/sys/block/bootdevice/pixel/read_boost"
static int guard(void) { static int up; if (up) return 0; int p[2]; if (pipe2(p, O_CLOEXEC)) return 1; posix_spawn_file_actions_t f; posix_spawnattr_t a; posix_spawn_file_actions_init(&f); posix_spawnattr_init(&a); posix_spawn_file_actions_adddup2(&f, p[0], 0); posix_spawnattr_setflags(&a, POSIX_SPAWN_SETSID);
    char * v[] = { "sh", "-c", "exec 3<&0; { trap '' TERM INT HUP; read x <&3; echo off > " RBOOST "; } > /dev/null 2>&1 &", NULL }; pid_t k; const int e = posix_spawn(&k, "/system/bin/sh", &f, &a, v, environ); close(p[0]); posix_spawn_file_actions_destroy(&f); posix_spawnattr_destroy(&a); if (e) close(p[1]); else { int w; up = 1; waitpid(k, &w, 0); /* the shell is gone at once, what it left behind belongs to init: whoever kills this program with all its children does not reach it */ } return e; }
void q4x_boost(q4x * x, int on) { if (on == x->rb) return; static int told; const char * alt = getenv("QWEN_RBOOST_PATH"); /* tests */ const int f = open(alt ? alt : RBOOST, O_RDWR | O_CLOEXEC); if (f < 0) { if (!told++) fprintf(stderr, "[storage] this phone has no read boost (or no root): goes on without it\n"); return; } if (on) { if (!guard() && write(f, "on", 2) == 2) x->rb = 1; if (!told++) fprintf(stderr, x->rb ? "[storage] read boost on while writing\n" : "[storage] the read boost does not turn on: goes on without it\n"); } else if (write(f, "off", 3) > 0) x->rb = 0;      /* off is the normal state; what stood there before is not asked: it may be left over from a program that was killed */ close(f); }
void q4x_ring(q4x * x, int on) { x->noring = !on; } int q4x_has(const q4x * x) { return (x->u && !x->noring) | x->rb << 1 | x->awake << 2; }      /* tests: 1 = one call, 2 = boost, 4 = storage kept awake */
void q4x_forget(q4x * x) { lru_reset(x); for (int l = 0; l < x->o.layers; ++l) for (int e = 0; e < NX; ++e) enter(x, l, e); }
void q4x_stats(q4x * x, q4x_stat * s, int reset) { pthread_mutex_lock(&x->m); *s = x->st; if (reset) memset(&x->st, 0, sizeof x->st); pthread_mutex_unlock(&x->m); }
void q4x_close(q4x * x) { if (!x) return; pthread_mutex_lock(&x->m); x->stop = 1; pthread_cond_broadcast(&x->work); pthread_cond_broadcast(&x->wk); pthread_mutex_unlock(&x->m); for (int i = 0; i < x->o.readers; ++i) pthread_join(x->th[i], NULL); q4x_boost(x, 0); if (x->u) { close(x->u->fd); free(x->u); } if (x->fd >= 0) { pthread_join(x->aw, NULL); close(x->fd); } free(x->h); free(x->own); free(x->who_l); free(x->who_e); free(x->prev); free(x->next); free(x->age); free(x->busy); free(x); }
