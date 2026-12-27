/* qtok.c: see qtok.h. Follows llama.cpp's llm_tokenizer_bpe_session and unicode_split_qwen35 (llama-vocab.cpp, unicode.cpp, MIT). */
#define _GNU_SOURCE
#include "qtok.h"
#include "quni.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
enum { F_UNDEF = 1, F_NUM = 2, F_LET = 4, F_ACC = 16, F_WS = 0x100, NOPUNCT = F_WS | F_LET | F_ACC | F_NUM, T_NORMAL = 1 };
typedef struct { uint32_t a, b; int32_t rank, id; } mrg;
struct qtok { uint8_t * map; size_t len; int n; const char ** s; uint32_t * sl; const uint8_t * type; int32_t * ht; uint32_t hm; mrg * mt; uint32_t mm; char * pb; uint32_t * po; int32_t * sp; int nsp; char be[256][2]; uint8_t bl[256]; const char * tpl; size_t tpln; uint16_t low[0x3000]; };
static uint32_t hs(const char * p, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t) p[i]) * 1099511628211ull; return (uint32_t) (h ^ (h >> 29)); }
static uint32_t hp(uint32_t a, uint32_t b) { return (uint32_t) ((((uint64_t) a << 32 | b) * 0x9E3779B97F4A7C15ull) >> 32); }
static int32_t find(const qtok * t, const char * p, size_t n) { for (uint32_t h = hs(p, n) & t->hm;; h = (h + 1) & t->hm) { const int32_t i = t->ht[h]; if (i < 0) return -1; if (t->sl[i] == n && !memcmp(t->s[i], p, n)) return i; } }
static const mrg * pair(const qtok * t, int32_t a, int32_t b) { if (a < 0 || b < 0) return NULL; for (uint32_t h = hp((uint32_t) a, (uint32_t) b) & t->mm;; h = (h + 1) & t->mm) { const mrg * m = &t->mt[h]; if (m->rank < 0) return NULL; if (m->a == (uint32_t) a && m->b == (uint32_t) b) return m; } }
static int u8put(uint32_t c, char * o) { if (c < 0x80) { o[0] = (char) c; return 1; } if (c < 0x800) { o[0] = (char) (0xC0 | c >> 6); o[1] = (char) (0x80 | (c & 63)); return 2; } if (c < 0x10000) { o[0] = (char) (0xE0 | c >> 12); o[1] = (char) (0x80 | (c >> 6 & 63)); o[2] = (char) (0x80 | (c & 63)); return 3; } o[0] = (char) (0xF0 | c >> 18); o[1] = (char) (0x80 | (c >> 12 & 63)); o[2] = (char) (0x80 | (c >> 6 & 63)); o[3] = (char) (0x80 | (c & 63)); return 4; }
static uint32_t u8get(const uint8_t * s, size_t n, size_t * adv) { /* as unicode_cpt_from_utf8: anything broken = U+FFFD for one byte */
    const uint32_t c = s[0]; uint32_t r; *adv = 1; if (c < 0x80) return c; if (c < 0xC0) return 0xFFFD;
    #define K(i) (n > (i) && (s[i] & 0xC0) == 0x80)
    if (c < 0xE0) { if (!K(1) || (r = (c & 31) << 6 | (s[1] & 63)) < 0x80) return 0xFFFD; *adv = 2; return r; }
    if (c < 0xF0) { if (!K(1) || !K(2) || (r = (c & 15) << 12 | (s[1] & 63u) << 6 | (s[2] & 63)) < 0x800) return 0xFFFD; *adv = 3; return r; }
    if (c < 0xF8) { if (!K(1) || !K(2) || !K(3) || (r = (c & 7) << 18 | (s[1] & 63u) << 12 | (s[2] & 63u) << 6 | (s[3] & 63)) < 0x10000 || r > 0x10FFFF) return 0xFFFD; *adv = 4; return r; }
    #undef K
    return 0xFFFD; }
static uint16_t flags_slow(uint32_t c) { if (c >= 0x110000) return F_UNDEF; int lo = 0, hi = (int) (sizeof UF_START / sizeof *UF_START) - 1; while (lo < hi) { const int m = (lo + hi + 1) / 2; if (UF_START[m] <= c) lo = m; else hi = m - 1; } uint16_t f = UF_FLAGS[lo]; for (size_t i = 0; i < sizeof UF_WS / sizeof *UF_WS; ++i) if (UF_WS[i] == c) f |= F_WS; return f; }
static uint16_t flags(const qtok * t, uint32_t c) { return c < 0x3000 ? t->low[c] : flags_slow(c); }
static int by_len(const void * x, const void * y) { const uint64_t a = *(const uint64_t *) x, b = *(const uint64_t *) y; return a < b ? 1 : a > b ? -1 : 0; }
void qtok_free(qtok * t) { if (!t) return; if (t->map) munmap(t->map, t->len); free(t->s); free(t->sl); free(t->ht); free(t->mt); free(t->pb); free(t->po); free(t->sp); free(t); }
/* ---- GGUF metadata ---- */
typedef struct { const uint8_t * p, * e; int bad; } cur;
static uint64_t rd(cur * c, int n) { uint64_t v = 0; if (c->e - c->p < n) { c->bad = 1; c->p = c->e; return 0; } memcpy(&v, c->p, (size_t) n); c->p += n; return v; }
static const char * rs(cur * c, size_t * n) { const uint64_t l = rd(c, 8); if (c->bad || l > (uint64_t) (c->e - c->p)) { c->bad = 1; c->p = c->e; *n = 0; return ""; } const char * s = (const char *) c->p; c->p += l; *n = l; return s; }
static const uint8_t TS[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
static void skip(cur * c, uint32_t ty) { size_t n; if (ty == 8) rs(c, &n); else if (ty == 9) { const uint32_t et = (uint32_t) rd(c, 4); const uint64_t k = rd(c, 8); if (et == 8) for (uint64_t i = 0; i < k && !c->bad; ++i) rs(c, &n); else if (et < 13 && TS[et] && k <= (uint64_t) (c->e - c->p) / TS[et]) c->p += k * TS[et]; else c->bad = 1; } else if (ty < 13 && TS[ty]) rd(c, TS[ty]); else c->bad = 1; }
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); qtok_free(t); return NULL; } while (0)
qtok * qtok_open(const char * path, char * err, size_t errn) {
    qtok * t = calloc(1, sizeof *t); const int fd = open(path, O_RDONLY | O_CLOEXEC); struct stat st; if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); FAIL("cannot open %s", path); } t->len = (size_t) st.st_size; t->map = mmap(NULL, t->len, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); if (t->map == MAP_FAILED) { t->map = NULL; FAIL("cannot map %s", path); }
    cur c = { t->map, t->map + t->len, 0 }; if (rd(&c, 4) != 0x46554747 || rd(&c, 4) != 3) FAIL("%s is no GGUF version 3", path); rd(&c, 8); const uint64_t nk = rd(&c, 8); cur ct = { 0 }, cm = { 0 }; uint64_t n = 0, nm = 0, ny = 0; const uint8_t * ty = NULL; char model[32] = "", pre[32] = "";
    for (uint64_t i = 0; i < nk && !c.bad; ++i) { size_t kn, sn; const char * k = rs(&c, &kn); const uint32_t vt = (uint32_t) rd(&c, 4);
        #define IS(x) (kn == sizeof x - 1 && !memcmp(k, x, kn))
        if (vt == 8 && (IS("tokenizer.ggml.model") || IS("tokenizer.ggml.pre"))) { char * d = k[kn - 1] == 'l' ? model : pre; const char * s = rs(&c, &sn); snprintf(d, 32, "%.*s", (int) (sn < 31 ? sn : 31), s); }
        else if (vt == 8 && IS("tokenizer.chat_template")) t->tpl = rs(&c, &t->tpln);
        else if (vt == 9 && (IS("tokenizer.ggml.tokens") || IS("tokenizer.ggml.merges") || IS("tokenizer.ggml.token_type"))) { cur a = c; const uint32_t et = (uint32_t) rd(&a, 4); const uint64_t m = rd(&a, 8); if (IS("tokenizer.ggml.token_type")) { if (et != 5) FAIL("token types in an unknown format"); ty = a.p; ny = m; } else { if (et != 8) FAIL("vocabulary in an unknown format"); if (IS("tokenizer.ggml.tokens")) { ct = a; n = m; } else { cm = a; nm = m; } } skip(&c, vt); }
        else skip(&c, vt); }
    if (c.bad) FAIL("%s: the metadata are cut off", path); if (strcmp(model, "gpt2") || strcmp(pre, "qwen4")) FAIL("tokenizer '%s' / '%s': only gpt2 / qwen4 is supported", model, pre); if (n < 1000 || n > 1u << 24 || ny != n || !nm || nm > 1u << 26) FAIL("vocabulary incomplete");
    t->n = (int) n; t->type = ty; t->s = malloc(n * sizeof *t->s); t->sl = malloc(n * sizeof *t->sl); for (t->hm = 1; t->hm < 2 * n; t->hm *= 2) {} t->ht = malloc((size_t) t->hm * 4); memset(t->ht, 255, (size_t) t->hm * 4); --t->hm; size_t tot = 0;
    for (uint64_t i = 0; i < n; ++i) { size_t l; t->s[i] = rs(&ct, &l); t->sl[i] = (uint32_t) l; tot += l; uint32_t h = hs(t->s[i], l) & t->hm; while (t->ht[h] >= 0) { const int32_t j = t->ht[h]; if (t->sl[j] == l && !memcmp(t->s[j], t->s[i], l)) FAIL("token %d is there twice", j); h = (h + 1) & t->hm; } t->ht[h] = (int32_t) i; }
    /* GPT-2 bytes: printable ones stand for themselves, the others for U+0100 .. */
    int16_t dec[512]; memset(dec, 255, sizeof dec); int x = 0; for (int b = 0; b < 256; ++b) { const int self = (b >= 33 && b < 127) || (b >= 161 && b < 173) || b >= 174; const int u = self ? b : 256 + x++; dec[u] = (int16_t) b; t->bl[b] = (uint8_t) u8put((uint32_t) u, t->be[b]); if (find(t, t->be[b], t->bl[b]) < 0) FAIL("byte %d has no token", b); }
    for (t->mm = 1; t->mm < 2 * nm; t->mm *= 2) {} t->mt = malloc((size_t) t->mm * sizeof *t->mt); for (uint32_t i = 0; i < t->mm; ++i) t->mt[i].rank = -1; --t->mm;
    for (uint64_t i = 0; i < nm; ++i) { size_t l; const char * m = rs(&cm, &l), * q = l > 1 ? memchr(m + 1, ' ', l - 1) : NULL; char k[1024]; if (!q || l >= sizeof k) FAIL("merge %llu has no two parts", (unsigned long long) i); const size_t la = (size_t) (q - m), lb = l - la - 1; memcpy(k, m, la); memcpy(k + la, q + 1, lb); const int32_t a = find(t, m, la), b = find(t, q + 1, lb), r = find(t, k, la + lb); if (a < 0 || b < 0 || r < 0) FAIL("merge %llu names something that is no token", (unsigned long long) i);
        uint32_t h = hp((uint32_t) a, (uint32_t) b) & t->mm; while (t->mt[h].rank >= 0 && (t->mt[h].a != (uint32_t) a || t->mt[h].b != (uint32_t) b)) h = (h + 1) & t->mm; if (t->mt[h].rank < 0) t->mt[h] = (mrg) { (uint32_t) a, (uint32_t) b, (int32_t) i, r }; }
    t->pb = malloc(tot + 1); t->po = malloc((n + 1) * sizeof *t->po); uint32_t o = 0; uint64_t * v = malloc(n * sizeof *v); t->sp = malloc(n * sizeof *t->sp);
    for (uint64_t i = 0; i < n; ++i) { int32_t y; memcpy(&y, ty + 4 * i, 4); t->po[i] = o; const uint8_t * p = (const uint8_t *) t->s[i]; const uint32_t l = t->sl[i]; if (y == T_NORMAL) for (uint32_t k = 0; k < l;) { size_t a; const uint32_t u = u8get(p + k, l - k, &a); if (u >= 512 || dec[u] < 0) { free(v); FAIL("token %llu is not byte coded", (unsigned long long) i); } t->pb[o++] = (char) dec[u]; k += (uint32_t) a; } else if (y != 5) { memcpy(t->pb + o, p, l); o += l; if (y >= 2 && y <= 4) v[t->nsp++] = (uint64_t) l << 32 | (uint32_t) (n - i); } }
    t->po[n] = o; qsort(v, (size_t) t->nsp, sizeof *v, by_len); for (int i = 0; i < t->nsp; ++i) t->sp[i] = (int32_t) (n - (uint32_t) v[i]); free(v); for (uint32_t i = 0; i < 0x3000; ++i) t->low[i] = flags_slow(i); return t; }
int qtok_n(const qtok * t) { return t->n; } const char * qtok_template(const qtok * t, size_t * n) { *n = t->tpln; return t->tpl; }
static int normal(const qtok * t, int32_t id) { int32_t y; memcpy(&y, t->type + 4 * (size_t) id, 4); return y == T_NORMAL; }
int qtok_special(const qtok * t, int32_t id) { return id < 0 || id >= t->n || !normal(t, id); }
int32_t qtok_find(const qtok * t, const char * x) { return find(t, x, strlen(x)); }
const char * qtok_piece(const qtok * t, int32_t id, int * n) { if (id < 0 || id >= t->n) { *n = 0; return ""; } *n = (int) (t->po[id + 1] - t->po[id]); return t->pb + t->po[id]; }
/* ---- one word ---- */
typedef struct { int32_t rank, l, r, a, b, id; } big; typedef struct { int32_t id, prev, next; uint32_t n; } sym; typedef struct { int32_t * ids; int max, n; sym * S; big * Q; size_t cap; char * w; } out;
static void put(out * o, int32_t id) { if (o->n < o->max) o->ids[o->n] = id; ++o->n; }
static int less(const big * x, const big * y) { return x->rank < y->rank || (x->rank == y->rank && x->l < y->l); }
static void push(big * q, int * n, big x) { int i = (*n)++; while (i) { const int p = (i - 1) / 2; if (!less(&x, &q[p])) break; q[i] = q[p]; i = p; } q[i] = x; }
static big pop(big * q, int * n) { const big r = q[0], x = q[--*n]; int i = 0; for (;;) { int c = 2 * i + 1; if (c >= *n) break; if (c + 1 < *n && less(&q[c + 1], &q[c])) ++c; if (!less(&q[c], &x)) break; q[i] = q[c]; i = c; } q[i] = x; return r; }
static void word(const qtok * t, const uint8_t * p, size_t n, out * o) { /* n raw bytes. Every symbol is a token here, because every byte and every result of a merge is one (checked in qtok_open) */
    if (n > o->cap) { o->cap = 2 * n + 64; o->S = realloc(o->S, o->cap * sizeof *o->S); o->Q = realloc(o->Q, 3 * o->cap * sizeof *o->Q); o->w = realloc(o->w, 2 * o->cap); if (!o->S || !o->Q || !o->w) abort(); }
    size_t m = 0; for (size_t i = 0; i < n; ++i) { memcpy(o->w + m, t->be[p[i]], 2); m += t->bl[p[i]]; } int32_t id = find(t, o->w, m); if (id >= 0 && normal(t, id)) { put(o, id); return; }
    sym * S = o->S; int ns = (int) n, nq = 0; for (int i = 0; i < ns; ++i) S[i] = (sym) { find(t, t->be[p[i]], t->bl[p[i]]), i - 1, i + 1 < ns ? i + 1 : -1, 1 };
    #define TRY(x, y) do { const int l_ = (x), r_ = (y); if (l_ >= 0 && r_ >= 0) { const mrg * g = pair(t, S[l_].id, S[r_].id); if (g) push(o->Q, &nq, (big) { g->rank, l_, r_, S[l_].id, S[r_].id, g->id }); } } while (0)
    for (int i = 1; i < ns; ++i) TRY(i - 1, i);
    while (nq) { const big b = pop(o->Q, &nq); sym * l = &S[b.l], * r = &S[b.r]; if (!l->n || !r->n || l->id != b.a || r->id != b.b || l->next != b.r) continue; l->n += r->n; l->id = b.id; r->n = 0; l->next = r->next; if (r->next >= 0) S[r->next].prev = b.l; TRY(l->prev, b.l); TRY(b.l, l->next); }
    for (int i = 0; i != -1; i = S[i].next) put(o, S[i].id); }
/* ---- text -> words (unicode_split_qwen35) ---- */
static void text(const qtok * t, const uint8_t * s, size_t n, out * o) {
    if (!n) return; uint32_t * cp = malloc((n + 2) * 4), * at = malloc((n + 2) * 4); uint16_t * fl = calloc(n + 4, 2); uint8_t * u = malloc(3 * n + 4); size_t nc = 0, m = 0; if (!cp || !at || !fl || !u) abort();
    for (size_t i = 0; i < n;) { size_t a; const uint32_t c = u8get(s + i, n - i, &a); cp[nc] = c; at[nc] = (uint32_t) m; fl[nc++] = flags(t, c); m += (size_t) u8put(c, (char *) u + m); i += a; } at[nc] = (uint32_t) m; cp[nc] = 0xFFFFFFFFu; /* fl[nc ..] = 0 */
    size_t prev = 0;
    #define CP(p) ((p) < nc ? cp[p] : 0xFFFFFFFFu)
    #define FL(p) ((p) < nc ? fl[p] : 0)
    #define ADD(e) do { const size_t e_ = (e); if (e_ > prev) word(t, u + at[prev], at[e_] - at[prev], o); prev = e_; } while (0)
    #define LOW(c) ((c) == 0x17F ? 's' : (c) >= 'A' && (c) <= 'Z' ? (c) + 32 : (c))
    for (size_t p = 0; p < nc;) { const uint32_t c = cp[p]; const uint16_t f = fl[p];
        if (c == '\'' && p + 1 < nc) { const uint32_t a = LOW(cp[p + 1]); if (a == 's' || a == 't' || a == 'm' || a == 'd') { p += 2; ADD(p); continue; } if (p + 2 < nc) { const uint32_t b = LOW(cp[p + 2]); if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) { p += 3; ADD(p); continue; } } }
        if (!(c == '\r' || c == '\n' || (f & F_NUM)) && ((f | FL(p + 1)) & (F_LET | F_ACC))) { ++p; while (FL(p) & (F_LET | F_ACC)) ++p; ADD(p); continue; }
        if (f & F_NUM) { ++p; ADD(p); continue; }
        uint16_t g = c == ' ' ? FL(p + 1) : f; if (!(g & NOPUNCT) && f) { p += c == ' '; while (!(g & NOPUNCT) && g) { ++p; g = FL(p); } while (CP(p) == '\r' || CP(p) == '\n') ++p; ADD(p); continue; }
        size_t w = 0, nl = 0; while (FL(p + w) & F_WS) { const uint32_t d = cp[p + w]; ++w; if (d == '\r' || d == '\n') nl = p + w; } if (nl) p = nl; else if (w > 1 && p + w < nc) p += w - 1; else p += w ? w : 1; ADD(p); }
    free(cp); free(at); free(fl); free(u); }
static void part(const qtok * t, const char * s, size_t n, int from, out * o) { /* llama.cpp cuts out one control token after the other, the longest names first */
    for (int i = from; i < t->nsp; ++i) { const int32_t id = t->sp[i]; const char * m = t->sl[id] <= n ? memmem(s, n, t->s[id], t->sl[id]) : NULL; if (!m) continue; part(t, s, (size_t) (m - s), i + 1, o); put(o, id); n -= (size_t) (m - s) + t->sl[id]; s = m + t->sl[id]; --i; }
    text(t, (const uint8_t *) s, n, o); }
int qtok_encode(const qtok * t, const char * s, size_t n, int mode, int32_t * ids, int max) { out o = { ids, max, 0, NULL, NULL, 0, NULL }; part(t, s, n, mode == QT_SPECIAL ? 0 : t->nsp, &o); free(o.S); free(o.Q); free(o.w); return o.n; }
