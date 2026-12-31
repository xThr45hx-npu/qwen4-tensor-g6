// q4serve: OpenAI-compatible chat server for Qwen4-35B-A3B on the Tensor G6 NPU, with a chat page at / (webui.html). HTTP part and protections are those of our gemma_serve / lfm_serve: only this phone and its own pages may ask (Origin and Host checks),
// silent connections do not block, it stops by itself some time after the last request. One request at a time, one conversation in the engine; a request that continues it is not read again. Thinking (Qwen's effort levels: xhigh, high, low, off) is off unless asked for.
// Tools: definitions go into the prompt, calls come back as tool_calls. When the context is full it says so; nothing is ever cut out of a conversation.
//   q4serve --weights DIR --vocab FILE --experts FILE [--scales FILE = later row scales for these experts] [--ngram FILE] --progs DIR --p1 DIR --loop DIR [--loop16 DIR --block 1024 = prompts in blocks of so many words] [--slots 128 | 144 | auto = by the free memory] [--ctx 73720 = tokens a chat may have, up to 131072] [--draft 1 = with the drafter; a request can switch it off: "speculative": false] [--power 7] [--port 8106] [--soft 1 = everything on the CPU, exact and slow, for tests]
#define _GNU_SOURCE
#include <arm_neon.h>
#include <arpa/inet.h>
#include <poll.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "cJSON.h"
#include "q4w8.h"
#include <sys/stat.h>
#include "q4fl.h"
#include "q4eng_i.h"
#include "q4ctx.h"
#include "q4eng.h"
#include "q4head.h"
#include "q4k.h"
#include "q4npu.h"
#include "q4prompt.h"
#include "q4rows.h"
#include "q4sess.h"
#include "q4ctx.h"
#include "q4sw.h"
#include "qchat.h"

#define MAX_HDR (64 * 1024)
#define MAX_BODY (64 * 1024 * 1024)
static q4sess *S; static q4eng *E; static q4be *M; static q4x *X; static q4rows *RW; static qtok *TK; static const char *ALIAS = "qwen4-35b-a3b";
static int CTX = 73720;      // tokens a chat may have (--ctx, QWEN_CTX in the start script; at most Q4_MAXPOS = 131072)
enum { T_END = 248046, T_EOS = 248044, T_TH = 248068, T_TH_END = 248069, T_CALL = 248058, T_CALL_END = 248059 };      // <|im_end|> <|endoftext|> <think> </think> <tool_call> </tool_call>; checked against the vocabulary at the start
enum { ROOM = 32 };   // fewer free tokens than this: the conversation is full, no new answer is started
static void cpu_split(double *u, double *k) { struct rusage r; getrusage(RUSAGE_SELF, &r); *u = r.ru_utime.tv_sec * 1e3 + r.ru_utime.tv_usec / 1e3; *k = r.ru_stime.tv_sec * 1e3 + r.ru_stime.tv_usec / 1e3; }
static double now_ms(void);
static double cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

// The chat page (webui.html), served at /. It is one file, uses only this server and keeps its chats in the browser.
#ifndef WEBUI
#define WEBUI "webui.html"
#endif
__asm__(".section .rodata\n.balign 16\nwebui:\n.incbin \"" WEBUI "\"\nwebui_end:\n.byte 0\n.previous\n"); extern const char webui[], webui_end[];
#ifndef ROWS_NGRAM
#define ROWS_NGRAM q4r_ngram      // tests: rows of the table from the net
#define ROWS_AHEAD q4r_ahead
#else
void rh_ahead_rows(void *, const int32_t *, int);
#define ROWS_AHEAD rh_ahead_rows
int ROWS_NGRAM(void *, const int32_t *, float *);
#endif
typedef struct { int fd, failed; char method[8], path[1024]; char *body; size_t body_len; char origin[256], host[256]; int auth; } req;
static volatile sig_atomic_t g_stop;
// Who may use this server: programs (they send no Origin header), pages served from this phone (http://localhost or 127.0.0.1, any port) and the
// origins named in QWEN_CORS (comma list; "*" = every site). Host has to be an address or localhost: a DNS name there is a web page that pointed its
// own name at this phone (QWEN_HOSTS adds names, e.g. a tailnet name). QWEN_TOKEN = also ask for "Authorization: Bearer <token>" (/health excepted).
static int in_list(const char *l, const char *s, size_t n) { for (; l && *l;) { while (*l == ',' || *l == ' ') ++l; const size_t k = strcspn(l, ", "); if (k && k == n && !strncasecmp(l, s, n)) return 1; l += k; } return 0; }
static int name_local(const char *h, size_t n) { return (n == 9 && (!strncasecmp(h, "localhost", 9) || !strncmp(h, "127.0.0.1", 9))) || (n == 5 && !strncmp(h, "[::1]", 5)); }
static size_t name_len(const char *h) { if (*h == '[') { const char *e = strchr(h, ']'); return e ? (size_t)(e - h) + 1 : strlen(h); } return strcspn(h, ":/"); }
static int origin_ok(const char *o) {
  if (!*o) return 1; const char *l = getenv("QWEN_CORS"); if (l && (!strcmp(l, "*") || in_list(l, o, strlen(o)))) return 1;
  const char *h = !strncasecmp(o, "http://", 7) ? o + 7 : !strncasecmp(o, "https://", 8) ? o + 8 : NULL; return h && name_local(h, name_len(h));
}
static int host_ok(const char *h) {
  const size_t n = name_len(h); char t[64]; struct in_addr a; if (!*h || *h == '[' || name_local(h, n) || in_list(getenv("QWEN_HOSTS"), h, n)) return 1;
  if (n >= sizeof t) return 0; memcpy(t, h, n); t[n] = 0; return inet_pton(AF_INET, t, &a) == 1;
}
static int send_all(req *r, const void *buf, size_t n) {
  if (r->failed) return -1; const char *p = buf;
  while (n) { ssize_t w = send(r->fd, p, n, MSG_NOSIGNAL); if (w < 0) { if (errno == EINTR && !g_stop) continue; r->failed = 1; return -1; } p += w; n -= (size_t)w; }
  return 0;
}
static int sendf(req *r, const char *fmt, ...) { char *s = NULL; va_list ap; va_start(ap, fmt); int n = vasprintf(&s, fmt, ap); va_end(ap); if (n < 0) return -1; int rc = send_all(r, s, (size_t)n); free(s); return rc; }
static const char *status_text(int s) { switch (s) { case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found"; case 411: return "Length Required"; case 413: return "Payload Too Large"; case 500: return "Internal Server Error"; default: return "Error"; } }
static void send_head(req *r, int status, const char *ctype, long len, const char *extra) {
  sendf(r, "HTTP/1.1 %d %s\r\nServer: q4serve\r\nConnection: close\r\n", status, status_text(status));
  if (r->origin[0] && origin_ok(r->origin)) sendf(r, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", r->origin);
  if (extra) send_all(r, extra, strlen(extra)); if (ctype) sendf(r, "Content-Type: %s\r\n", ctype); if (len >= 0) sendf(r, "Content-Length: %ld\r\n", len); send_all(r, "\r\n", 2);
}
static void send_json(req *r, int status, cJSON *j) { char *s = cJSON_PrintUnformatted(j); size_t n = strlen(s); send_head(r, status, "application/json; charset=utf-8", (long)n, NULL); send_all(r, s, n); free(s); }
static void send_err(req *r, int status, const char *fmt, ...) {
  char msg[2048]; va_list ap; va_start(ap, fmt); vsnprintf(msg, sizeof msg, fmt, ap); va_end(ap); fprintf(stderr, "[serve] %d %s %s: %s\n", status, r->method, r->path, msg);
  cJSON *j = cJSON_CreateObject(), *e = cJSON_AddObjectToObject(j, "error"); cJSON_AddNumberToObject(e, "code", status); cJSON_AddStringToObject(e, "message", msg);
  cJSON_AddStringToObject(e, "type", status >= 500 ? "server_error" : "invalid_request_error"); send_json(r, status, j); cJSON_Delete(j);
}
static void send_full(req *r, int np, int ctx) {   // the conversation does not fit any more: said plainly, nothing is cut
  char m[300]; snprintf(m, sizeof m, "The memory of this chat is full: it is %d tokens long and the model holds %d. Please start a new chat.", np, ctx); fprintf(stderr, "[serve] context full: %d of %d tokens\n", np, ctx);
  cJSON *j = cJSON_CreateObject(), *e = cJSON_AddObjectToObject(j, "error"); cJSON_AddNumberToObject(e, "code", 400); cJSON_AddStringToObject(e, "message", m); cJSON_AddStringToObject(e, "type", "context_full"); cJSON_AddNumberToObject(e, "n_prompt_tokens", np); cJSON_AddNumberToObject(e, "n_ctx", ctx); send_json(r, 400, j); cJSON_Delete(j);
}
static void sse(req *r, cJSON *j) { char *s = cJSON_PrintUnformatted(j); sendf(r, "data: %s\n\n", s); free(s); }
static int read_request(req *r) {
  char *buf = malloc(MAX_HDR + 1); size_t n = 0; char *end = NULL;
  struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
  #define LATE(s) (clock_gettime(CLOCK_MONOTONIC, &t1), t1.tv_sec - t0.tv_sec > (s))
  while (!end) { if (n >= MAX_HDR) { free(buf); return 413; } ssize_t k = recv(r->fd, buf + n, MAX_HDR - n, 0); if (k <= 0 || LATE(10)) { free(buf); return -1; } n += (size_t)k; buf[n] = 0; end = strstr(buf, "\r\n\r\n"); }
  const size_t hlen = (size_t)(end - buf) + 4; if (sscanf(buf, "%7s %1023s", r->method, r->path) < 2) { free(buf); return 400; }
  long clen = -1; const char *tok = getenv("QWEN_TOKEN"); if (tok && !*tok) tok = NULL; r->auth = !tok;
  for (char *line = strstr(buf, "\r\n") + 2; line < end;) { char *nl = strstr(line, "\r\n"); if (!nl) break; *nl = 0; char *colon = strchr(line, ':');
    if (colon) { *colon = 0; char *v = colon + 1; while (*v == ' ' || *v == '\t') ++v; if (!strcasecmp(line, "Content-Length")) clen = atol(v);
      else if (!strcasecmp(line, "Origin")) snprintf(r->origin, sizeof r->origin, "%s", v); else if (!strcasecmp(line, "Host")) snprintf(r->host, sizeof r->host, "%s", v);
      else if (!strcasecmp(line, "Transfer-Encoding")) { free(buf); return 411; }
      else if (tok && !strcasecmp(line, "Authorization")) r->auth = !strncasecmp(v, "Bearer ", 7) && !strcmp(v + 7, tok); } line = nl + 2; }
  if (clen > MAX_BODY) { free(buf); return 413; }
  if (clen > 0) { r->body = malloc((size_t)clen + 1); r->body_len = (size_t)clen; size_t have = n - hlen; if (have > (size_t)clen) have = (size_t)clen; memcpy(r->body, buf + hlen, have);
    while (have < (size_t)clen) { ssize_t k = recv(r->fd, r->body + have, (size_t)clen - have, 0); if (k <= 0 || LATE(60)) { free(buf); return -1; } have += (size_t)k; } r->body[clen] = 0; }
  free(buf); return 0;
}

// ---------------- the next word: best 64 by the 2-bit scores, exact rows, sampling (q4head)
// settings of the final draw for the NPU (q4draw.h): row 0 = the word behind seq, row 1 = the word behind a guess that is kept
static void draw_set(q4draw_in *a, const q4samp *p, const int32_t *seq, int ns, int think0, int think1, int32_t guess, const q4draw_dist *g, int alone) { static const int32_t NEVER[] = { 248045, T_TH }, THINK[] = { 248045, T_TH, T_CALL, T_CALL_END };      // tokens that make no sense at this place
  if (!a) return; a->rows = 2; a->top_k = p->top_k > 0 ? (uint32_t)p->top_k : 0; a->temp = p->temp; a->top_p = p->top_p; a->min_p = p->min_p; a->rep = p->rep > 0 ? p->rep : 1; a->guess = guess; a->alone = (uint32_t)alone; a->seed = p->seed; const int most = p->rep_n < Q4DRAW_REC ? p->rep_n : Q4DRAW_REC, n = a->rep == 1 || most <= 0 ? 0 : ns < most ? ns : most; a->nrec = (uint32_t)n; a->skip1 = n && n == most; memcpy(a->rec, seq + ns - n, (size_t)n * 4);
  for (int t = 0; t < 2; ++t) { const int th = t ? think1 : think0; a->nban[t] = th ? 4 : 2; memcpy(a->ban[t], th ? THINK : NEVER, th ? sizeof THINK : sizeof NEVER); } if (g) a->g = *g; else a->g.n = 0; }
static FILE *TR;   // Q4_TRACE=file (tests): one line per written word: request, place, word, second best, their distance, row of the pass it was read from, guess

// ---------------- generation output: reasoning / content / tool-call split, UTF-8 safe streaming, stop strings
typedef struct { char *s; size_t n, cap, sent; } buf;
static void badd(buf *b, const char *s, size_t n) { if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = realloc(b->s, b->cap); } memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0; }
static size_t utf8_safe(const char *s, size_t n) {    // length of the longest prefix that does not end inside a UTF-8 sequence
  size_t i = n; int k = 0; while (i > 0 && k < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { --i; ++k; }
  if (i == 0) return n; const unsigned char c = (unsigned char)s[i - 1]; const int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
  return (size_t)(k + 1) >= (size_t)need ? n : i - 1;
}
static char *utf8_dup(const char *s, size_t n) {   // copy with U+FFFD for every byte that is not valid UTF-8
  char *o = malloc(3 * n + 1); size_t k = 0;
  for (size_t i = 0; i < n;) { const unsigned char c = (unsigned char)s[i]; const size_t l = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : (c >> 4) == 14 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0; int ok = l && i + l <= n;
    for (size_t j = 1; ok && j < l; ++j) ok = ((unsigned char)s[i + j] & 0xC0) == 0x80;
    if (ok && l > 2) { const unsigned char d = (unsigned char)s[i + 1]; ok = !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d > 0x9F) && !(c == 0xF0 && d < 0x90) && !(c == 0xF4 && d > 0x8F); }
    if (ok && c) { memcpy(o + k, s + i, l); k += l; i += l; } else { if (c) { memcpy(o + k, "\xEF\xBF\xBD", 3); k += 3; } ++i; } }
  o[k] = 0; return o;
}
typedef struct {
  req *r; int stream; char id[48]; long created; int mode;   // mode: 0 content, 1 thinking, 3 inside a tool call
  buf content, reasoning, call; cJSON *calls; const js *tools; int finished; const char *finish;
  char **stops; int nstops; size_t stop_hold;
} gen;
static cJSON *chunk(gen *g, cJSON *delta, const char *finish) {
  cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "id", g->id); cJSON_AddStringToObject(j, "object", "chat.completion.chunk"); cJSON_AddNumberToObject(j, "created", (double)g->created);
  cJSON_AddStringToObject(j, "model", ALIAS); cJSON *ch = cJSON_AddArrayToObject(j, "choices"), *c = cJSON_CreateObject(); cJSON_AddNumberToObject(c, "index", 0);
  cJSON_AddItemToObject(c, "delta", delta); if (finish) cJSON_AddStringToObject(c, "finish_reason", finish); else cJSON_AddNullToObject(c, "finish_reason"); cJSON_AddItemToArray(ch, c); return j;
}
static void flush_field(gen *g, buf *b, const char *field, int final) {   // stream the unsent, complete part of content / reasoning
  if (!g->stream || g->r->failed) return; size_t end = b->n;
  if (!final && b == &g->content && g->stop_hold) end = end > g->stop_hold ? end - g->stop_hold : 0;
  if (end <= b->sent) return; end = b->sent + utf8_safe(b->s + b->sent, end - b->sent); if (end <= b->sent) return;
  char *t = utf8_dup(b->s + b->sent, end - b->sent); cJSON *d = cJSON_CreateObject(); cJSON_AddStringToObject(d, field, t); free(t);
  cJSON *j = chunk(g, d, NULL); sse(g->r, j); cJSON_Delete(j); b->sent = end;
}
// "\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n" -> a call in OpenAI's form; values become numbers, objects .. if the tool's schema (or, without one, their look) says so. 0 = not in that form
static const char *want(const gen *g, const char *fn, size_t fl, const char *key, size_t kl) { for (int i = 0; g->tools && i < g->tools->c; ++i) { const js *t = g->tools->v[i], *f = js_get(t, "function"); if (!f) f = t; const js *n = js_get(f, "name"); if (!n || n->t != JS_STR || n->n != fl || memcmp(n->s, fn, fl)) continue; const js *p = js_get(js_get(f, "parameters"), "properties"); for (int k = 0; p && k < p->c; ++k) if (p->kn[k] == kl && !memcmp(p->k[k], key, kl)) return js_str(js_get(p->v[k], "type")); } return NULL; }
static int one_call(gen *g) {
  const char *p = g->call.s ? g->call.s : "", *e = p + g->call.n, *q; if (!(q = memmem(p, (size_t)(e - p), "<function=", 10))) return 0; const char *fn = q + 10; if (!(q = memmem(fn, (size_t)(e - fn), ">", 1))) return 0; const size_t fl = (size_t)(q - fn); p = q + 1; js_buf a = { 0 }; jb_puts(&a, "{"); int n = 0;
  while ((q = memmem(p, (size_t)(e - p), "<parameter=", 11))) { const char *k = q + 11; if (!(q = memmem(k, (size_t)(e - k), ">\n", 2))) break; const size_t kl = (size_t)(q - k); const char *v = q + 2, *z = memmem(v, (size_t)(e - v), "\n</parameter>", 13); if (!z) { if (e - v >= 12 && !memcmp(v, "</parameter>", 12)) z = v; else break; } p = z + (z == v && *v == '<' ? 12 : 13); const size_t vl = (size_t)(z - v);
    const char *ty = want(g, fn, fl, k, kl); js *j = ty && !strcmp(ty, "string") ? NULL : js_parse(v, vl, NULL, 0); if (j && j->t == JS_STR && !ty) { js_free(j); j = NULL; } if (n++) jb_puts(&a, ", "); jb_quote(&a, k, kl); jb_puts(&a, ": "); if (j) js_dumps(j, &a); else jb_quote(&a, v, vl); js_free(j); }
  jb_puts(&a, "}"); char id[40], *nm = utf8_dup(fn, fl); snprintf(id, sizeof id, "call_%08x%08x", (unsigned)rand(), (unsigned)rand()); cJSON *c = cJSON_CreateObject(), *f; const int ix = g->calls ? cJSON_GetArraySize(g->calls) : 0; cJSON_AddStringToObject(c, "id", id); cJSON_AddStringToObject(c, "type", "function"); f = cJSON_AddObjectToObject(c, "function"); cJSON_AddStringToObject(f, "name", nm); cJSON_AddStringToObject(f, "arguments", a.p); free(nm); free(a.p);
  if (!g->calls) g->calls = cJSON_CreateArray(); if (g->stream && !g->r->failed) { flush_field(g, &g->content, "content", 1); cJSON *d = cJSON_CreateObject(), *l = cJSON_AddArrayToObject(d, "tool_calls"), *k = cJSON_Duplicate(c, 1); cJSON_AddNumberToObject(k, "index", ix); cJSON_AddItemToArray(l, k); cJSON *j = chunk(g, d, NULL); sse(g->r, j); cJSON_Delete(j); } cJSON_AddItemToArray(g->calls, c); return 1;
}
static void on_token(gen *g, int id) {
  if (id == T_TH_END && g->mode == 1) { flush_field(g, &g->reasoning, "reasoning_content", 1); g->mode = 0; return; }
  if (id == T_CALL && g->mode == 0) { g->mode = 3; g->call.n = 0; return; }
  if (id == T_CALL_END && g->mode == 3) { g->mode = 0; if (!one_call(g)) { badd(&g->content, "<tool_call>", 11); badd(&g->content, g->call.s ? g->call.s : "", g->call.n); badd(&g->content, "</tool_call>", 12); flush_field(g, &g->content, "content", 0); } return; }
  if (qtok_special(TK, id)) return; int n; const char *p = qtok_piece(TK, id, &n);
  if (g->mode == 3) { badd(&g->call, p, (size_t)n); return; }
  if (g->mode == 1) { if (!g->reasoning.n) while (n > 0 && (*p == '\n' || *p == ' ')) { ++p; --n; } if (n > 0) { badd(&g->reasoning, p, (size_t)n); flush_field(g, &g->reasoning, "reasoning_content", 0); } return; }
  if (g->content.n == 0) { while (n > 0 && (*p == '\n' || *p == ' ')) { ++p; --n; } if (!n) return; }   // no empty lines before the answer
  const size_t before = g->content.n; badd(&g->content, p, n); size_t cut = (size_t)-1;
  for (int i = 0; i < g->nstops; ++i) {
    const size_t sl = strlen(g->stops[i]); const size_t from = before >= sl ? before - sl + 1 : 0; char *m = memmem(g->content.s + from, g->content.n - from, g->stops[i], sl);
    if (m && (size_t)(m - g->content.s) < cut) cut = (size_t)(m - g->content.s);
  }
  if (cut != (size_t)-1) { g->content.n = cut; g->content.s[cut] = 0; g->finished = 1; g->finish = "stop"; }
  flush_field(g, &g->content, "content", 0);
}

// ---------------- /v1/chat/completions
static int gone(req *r) { char b; const ssize_t k = r->failed ? 0 : recv(r->fd, &b, 1, MSG_PEEK | MSG_DONTWAIT); if (!k || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) r->failed = 1; return r->failed; }   // closed by the client
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double num_or(const cJSON *o, const char *k, double d) { const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, k); return cJSON_IsNumber(v) ? v->valuedouble : d; }
// What this server has answered lately, as text and as tokens: when the page sends an answer back, its own tokens are used again (writing a text again can give other tokens than the model chose), so the engine finds the whole conversation in its state.
enum { NSAID = 24 }; static qc_said SAID[NSAID]; static int nsaid;
static void remember(const char *s, size_t n, const char *call, const int32_t *ids, int k) { char *t = NULL; if (!call) { char *u = utf8_dup(s ? s : "", s ? n : 0); size_t a = 0, e = strlen(u); while (a < e && strchr(" \n\t\r", u[a])) ++a; while (e > a && strchr(" \n\t\r", u[e - 1])) --e; if (e == a) { free(u); return; } t = strndup(u + a, e - a); free(u); }
  if (nsaid == NSAID) { free((char *)SAID[0].text); free((char *)SAID[0].call); free((int32_t *)SAID[0].ids); memmove(SAID, SAID + 1, sizeof *SAID * (size_t)--nsaid); } int32_t *v = malloc(sizeof *v * (size_t)k); memcpy(v, ids, sizeof *v * (size_t)k); SAID[nsaid++] = (qc_said){ t, call ? strdup(call) : NULL, v, k }; }
// asked before every block of the prompt (1,024 words): Stop works between two blocks. A long prompt of a streaming request: the answer's head goes out at once, then how far the reading is: for our page ("return_progress": true) as a chunk without choices (llama.cpp's name: prompt_progress), for others as a comment line, which keeps the connection alive
typedef struct { req *r; gen *g; int progress, known, open, total; double t0, last; } rd; static rd *RD;
static void open_stream(rd *d) { if (d->open) return; d->open = 1; send_head(d->r, 200, "text/event-stream", -1, "Cache-Control: no-cache\r\n"); cJSON *a = cJSON_CreateObject(); cJSON_AddStringToObject(a, "role", "assistant"); cJSON_AddNullToObject(a, "content"); cJSON *j = chunk(d->g, a, NULL); sse(d->r, j); cJSON_Delete(j); }
static void told(rd *d, int done) { d->last = now_ms();
  if (d->progress) { cJSON *j = cJSON_CreateObject(), *p; cJSON_AddStringToObject(j, "id", d->g->id); cJSON_AddStringToObject(j, "object", "chat.completion.chunk"); cJSON_AddNumberToObject(j, "created", (double)d->g->created); cJSON_AddStringToObject(j, "model", ALIAS); cJSON_AddArrayToObject(j, "choices"); p = cJSON_AddObjectToObject(j, "prompt_progress");
    cJSON_AddNumberToObject(p, "total", d->total); cJSON_AddNumberToObject(p, "cache", d->known); cJSON_AddNumberToObject(p, "processed", done); cJSON_AddNumberToObject(p, "time_ms", now_ms() - d->t0); sse(d->r, j); cJSON_Delete(j); } else sendf(d->r, ": read %d of %d\n\n", done, d->total); }
// from inside a block, after every layer: a sign of life every 2 s. A block takes 8 to 25 s; a browser gives up connections that are silent when the phone changes its network (12-25 12:19)
static void alive(void *c, int l, int pos, int n, int where) { (void)c; rd *d = RD; if (where && d && d->open && l < NL && now_ms() - d->last > 2000) told(d, pos + n * (l + 1) / (NL + 1)); }
static int reading(void *u, int done, int total) {
  rd *d = u; d->total = total; if (g_stop || gone(d->r)) return 1; if (d->known < 0) { d->known = done; d->t0 = now_ms(); } if (!d->g->stream || (!d->open && total - done <= 1024)) return 0; open_stream(d);
  told(d, done);
  return gone(d->r); }
// ---------------- writing with the block drafter (DFlash2, q4fl.h) and passes of up to 8 words (q4w8.h): every request, unless it asks for "exact": true (or the server runs with QWEN_EXACT=1): those take the way of before the block drafter and give its answers letter for letter.
// How a word's chances are rounded depends a little on how many words share a pass, so two words that are nearly tied can come out the other way round than in a pass of one word.
// Every place of the text has a random number of its own (seed + place), Qwen4's own chances and that number say which word stands there, and a guess only counts if it is that word: guesses change how fast it goes, not what is drawn
static q4w8 *W8; static q4fl *FL; static FILE *USE; static int SYS = -1; /* token "system" */
/* When too few guesses are right (stories), a pass of the block drafter costs more than it brings: then the answer goes on with passes of 2 words and Qwen4's own drafter, as before. When nearly all of those guesses are right (code after the story), it comes back.
   Measured 12-30, the same memory for both: share of right guesses 45 % = 8 to 12 % slower than the way before, 73 % = 50 % faster */
static double LOW = 0.55, BACK = 0.85; enum { BACK_AFTER = 40, SWITCHES = 6 };
typedef struct { int ngen, nthink, passes, guesses, kept, gear[3], low, turns; double missing, load_ms, tpu_ms, pick_ms; } wrote;
static uint64_t mix(uint64_t s, int place) { uint64_t z = s + 0x9E3779B97F4A7C15ull * ((uint64_t)place + 1); z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; z ^= z >> 31; return z ? z : 1; }
static int write_fast(req *r, gen *g, const q4samp *sp, int32_t *seq, int *pns, int maxt, int budget, int guessing, wrote *w) {      // seq[0 .. ns - 1): read; the last word of seq is not. 0 or -1
  static const int32_t NEVER[] = { 248045, T_TH }, THINK[] = { 248045, T_TH, T_CALL, T_CALL_END }; int ns = *pns, bad = 0; q4w8_stat s0; q4w8_stats(W8, &s0, 1); w->low = 0; ++w->turns; q4w8_flash(W8, FL); q4fl_fresh(FL); bad = q4w8_enter(W8);
  while (!bad && !g->finished && !gone(r) && !g_stop) {
    if (guessing && w->turns <= SWITCHES && q4fl_low(FL, LOW)) { w->low = 1; break; }
    if (!q4w8_fits(W8, ns)) { g->finished = 1; g->finish = "length"; break; }      // the last 8 places of the memory of a chat
    if (w->ngen >= maxt) { g->finished = 1; g->finish = "length"; break; }
    const double z = now_ms(); int G = guessing ? q4fl_gear(FL) : 0, k = 0, hits = 0; if (G > maxt - w->ngen - 1) G = maxt - w->ngen - 1; if (G > CTX - ns - 1) G = CTX - ns - 1; if (G < 0) G = 0;
    int32_t t[8] = { seq[ns - 1] }, id[8]; if ((bad = (G && q4fl_guess(FL, t[0], ns - 1, G, t + 1)) || q4w8_pass(W8, t, G + 1) || q4w8_check(W8, id, NULL))) break; ++w->passes; ++w->gear[G > 3 ? 0 : G > 1 ? 1 : 2];
    for (int row = 0; row <= G; ++row) { k = row + 1; int32_t tok; const int think = g->mode == 1;
      if (think && budget >= 0 && w->nthink >= budget) tok = T_TH_END; else { q4dist d; q4samp q = *sp; q.seed = mix(sp->seed, ns); const int nr = ns < sp->rep_n ? ns : sp->rep_n; q4h_dist(q4w8_cands(W8, row), sp, seq + ns - nr, nr, think ? THINK : NEVER, think ? 4 : 2, &d); q4samp z = q; tok = q4h_draw(&d, &q);
        if (TR) { q4dist a; q4samp o = *sp; o.temp = 1; o.top_p = 1; o.min_p = 0; o.top_k = 6; q4h_dist(q4w8_cands(W8, row), &o, seq + ns - nr, nr, think ? THINK : NEVER, think ? 4 : 2, &a); fprintf(TR, "D %d %d %.6f %d", w->ngen, tok, d.roll ? q4h_unit(&z) : -1.0, d.n); for (int i = 0; i < d.n && i < 20; ++i) fprintf(TR, " %d:%.6f", d.id[i], d.p[i]); fprintf(TR, " |"); for (int i = 0; i < a.n; ++i) fprintf(TR, " %d:%.4f", a.id[i], a.l[i]); fputc('\n', TR); } }
      if (TR) fprintf(TR, "F %d %d %d %d\n", w->ngen, tok, row, row < G ? t[row + 1] : -1);
      if (tok == T_END || tok == T_EOS) { g->finished = 1; g->finish = "stop"; break; }
      if (g->mode == 1) ++w->nthink; seq[ns++] = tok; ++w->ngen; on_token(g, tok); const int hit = row < G && tok == t[row + 1]; if (row < G) { ++w->guesses; w->kept += hit; hits += hit; }
      if (g->finished || gone(r) || g_stop) break; if (w->ngen >= maxt) { g->finished = 1; g->finish = "length"; break; } if (!hit) break; }
    if ((bad = q4w8_accept(W8, k) || q4s_took(S, t, k))) break; if (G) q4fl_seen(FL, G, hits, now_ms() - z);      // only the words up to here count: a stop in the middle of a pass leaves nothing behind
  }
  if (!bad) bad = q4w8_leave(W8); q4w8_stats(W8, &s0, 1); w->missing += (double)s0.missing; w->load_ms += s0.load_ms; w->tpu_ms += s0.tpu_ms; w->pick_ms += s0.pick_ms; if (bad) { q4w8_abort(W8); q4s_forget(S); g->finish = "error"; } if (TR) fflush(TR); *pns = ns; return bad ? -1 : 0;
}
static double heat(const char *zone) { static char p[2][80]; const int k = zone[0] == 'q'; if (!p[k][0]) for (int i = 0; i < 80 && !p[k][0]; ++i) { char q[80], t[64] = ""; snprintf(q, sizeof q, "/sys/class/thermal/thermal_zone%d/type", i); FILE *f = fopen(q, "r"); if (!f) continue; if (fgets(t, sizeof t, f) && !strncmp(t, zone, strlen(zone))) snprintf(p[k], sizeof p[k], "/sys/class/thermal/thermal_zone%d/temp", i); fclose(f); } FILE *f = p[k][0] ? fopen(p[k], "r") : NULL; double v = 0; if (f) { if (fscanf(f, "%lf", &v) != 1) v = 0; fclose(f); } return v / 1000; }
// one line per answer, numbers only, nothing of what was said: QWEN_LOG=<file>
static void note_use(const char *way, double temp, int np, int nread, double read_ms, int ngen, double ms, double passes, const int *gear, double kept, double missing, double cpu, const char *fin, double b0, double q0) {
  if (!USE || ngen < 1) return; const time_t t = time(NULL); struct tm m; char d[32]; localtime_r(&t, &m); strftime(d, sizeof d, "%Y-%m-%d %H:%M:%S", &m); fseek(USE, 0, SEEK_END); if (!ftell(USE)) fputs("time,way,temperature_setting,prompt_words,read_words,read_ms,written,tokens_per_s,words_per_pass,passes_8,passes_4,passes_2,guesses_kept_percent,experts_missing_per_pass,cpu_ms_per_word,end,phone_c_start,phone_c_end,battery_c_start,battery_c_end\n", USE);
  fprintf(USE, "%s,%s,%.2f,%d,%d,%.0f,%d,%.2f,%.3f,%d,%d,%d,%.1f,%.1f,%.2f,%s,%.1f,%.1f,%.1f,%.1f\n", d, way, temp, np, nread, read_ms, ngen, ngen * 1e3 / (ms + 1e-9), ngen / (passes + 1e-9), gear ? gear[0] : 0, gear ? gear[1] : 0, gear ? gear[2] : 0, kept, missing, cpu, fin ? fin : "?", q0, heat("quiet_therm"), b0, heat("battery")); fflush(USE); }
// the word before which a system text (seq[from .. to)) begins to change from day to day and from folder to folder: looked for in its last 1,500 words
static int same_until(const int32_t *seq, int from, int to) { static const char *W[] = { "Today's date", "Current date", "current date", "<env>", "Working directory", "working directory:" }; const int a = to - 1500 > from ? to - 1500 : from; char *t = malloc((size_t)(to - a) * 64 + 1); int *at = malloc((size_t)(to - a + 1) * sizeof *at); if (!t || !at) { free(t); free(at); return to - 400; } size_t n = 0; for (int i = a; i < to; ++i) { at[i - a] = (int)n; int k; const char *p = qtok_piece(TK, seq[i], &k); if (k > 64) k = 64; memcpy(t + n, p, (size_t)k); n += (size_t)k; } at[to - a] = (int)n; t[n] = 0;
  size_t first = n; for (size_t i = 0; i < sizeof W / sizeof *W; ++i) { const char *z = memmem(t, n, W[i], strlen(W[i])); if (z && (size_t)(z - t) < first) first = (size_t)(z - t); } int i = 0; while (i < to - a && at[i + 1] <= (int)first) ++i; const int b = first < n && a + i > from ? a + i : to - 400; free(t); free(at); return b; }
static void handle_chat(req *r) {
  char err[512] = ""; js *q = r->body ? js_parse(r->body, r->body_len, err, sizeof err) : NULL; cJSON *body = q ? cJSON_Parse(r->body) : NULL; if (!body) { send_err(r, 400, "invalid JSON body: %s", err); js_free(q); return; }
  const js *tools = js_get(q, "tools"), *kw = js_get(q, "chat_template_kwargs"); int budget = -1, effort = QE_OFF; if (js_get(q, "reasoning_effort") || js_get(q, "enable_thinking")) effort = qchat_effort(q, err, sizeof err); else if (js_get(kw, "reasoning_effort") || js_get(kw, "enable_thinking")) effort = qchat_effort(kw, err, sizeof err); if (effort < 0) { send_err(r, 400, "%s", err); goto bye; }
  { const cJSON *rb = cJSON_GetObjectItemCaseSensitive(body, "reasoning_budget_tokens"); if (cJSON_IsNumber(rb)) budget = rb->valueint;
    /* an agent (OpenCode) that has no level chosen sends none: think a little, as with "low" */ if (tools && !js_get(q, "reasoning_effort") && !js_get(q, "enable_thinking") && !kw) { effort = QE_LOW; if (budget < 0) budget = 3000; } } if (r->body_len / 64 > (size_t)CTX) { send_full(r, (int)(r->body_len / 4), CTX); goto bye; }
  const qc_opts co = { effort, !js_bool(js_get(kw, "preserve_thinking"), 1), 0, SAID, nsaid }; qc_seg *sg; const int nsg = qchat_segs(js_get(q, "messages"), tools, &co, &sg, err, sizeof err); if (nsg < 0) { send_err(r, 400, "%s", err); goto bye; }
  int mark = 0; int32_t *ids; const int np = qchat_ids(TK, sg, nsg, &ids); { int k = 0; while (k < nsg && !(sg[k].special && !strcmp(sg[k].text, "<|im_end|>\n"))) ++k; int32_t *t; if (k < nsg) { mark = qchat_ids(TK, sg, k + 1, &t); free(t); } } qchat_free(sg, nsg);      // mark: end of the frame (effort, tools), the same for every chat with these tools
  if (np + ROOM > CTX) { send_full(r, np, CTX); free(ids); goto bye; }
  q4samp sp = { (float)num_or(body, "temperature", 1.0), (float)num_or(body, "top_p", 0.95), (float)num_or(body, "min_p", 0), (float)num_or(body, "repeat_penalty", 1.0), (int)num_or(body, "top_k", 20), 64, 0 }; if (sp.rep <= 0) sp.rep = 1;   // as the model file recommends
  const double seed = num_or(body, "seed", -1); sp.seed = seed >= 0 ? (uint64_t)seed * 0x9E3779B97F4A7C15ull + 1 : (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ ((uint64_t)rand() << 20);
  int maxt = (int)num_or(body, "max_completion_tokens", num_or(body, "max_tokens", -1)); if (maxt < 0 || maxt > CTX - np) maxt = CTX - np;
  gen g = { 0 }; g.r = r; g.mode = effort != QE_OFF; g.tools = tools && tools->t == JS_ARR ? tools : NULL; g.stream = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(body, "stream")); g.created = (long)time(NULL); snprintf(g.id, sizeof g.id, "chatcmpl-%08x%08x", (unsigned)rand(), (unsigned)rand());
  const cJSON *st = cJSON_GetObjectItemCaseSensitive(body, "stop");
  if (cJSON_IsString(st) && st->valuestring[0]) { g.stops = malloc(sizeof(char *)); g.stops[g.nstops++] = strdup(st->valuestring); }
  else if (cJSON_IsArray(st)) { g.stops = malloc(sizeof(char *) * (cJSON_GetArraySize(st) + 1)); for (const cJSON *x = st->child; x; x = x->next) if (cJSON_IsString(x) && x->valuestring[0]) g.stops[g.nstops++] = strdup(x->valuestring); }
  for (int i = 0; i < g.nstops; ++i) if (strlen(g.stops[i]) - 1 > g.stop_hold) g.stop_hold = strlen(g.stops[i]) - 1;
  int32_t *seq = malloc(sizeof(int32_t) * (size_t)(np + maxt + 1)); memcpy(seq, ids, sizeof(int32_t) * (size_t)np); free(ids);
  const int spec = q4e_has_drafter(E) && !cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(body, "speculative")); q4e_drafter(E, spec); q4e_early(E, cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(body, "early_look")));   // early_look: tests, see q4eng.h
  const cJSON *bd = cJSON_GetObjectItemCaseSensitive(body, "block_drafter");      // tests: false = the way before, "alone" = the same passes without guesses
  const cJSON *ex = cJSON_GetObjectItemCaseSensitive(body, "exact"); const char *ee = getenv("QWEN_EXACT"); const int exact = cJSON_IsBool(ex) ? cJSON_IsTrue(ex) : ee && *ee == '1';
  const int fast = W8 && FL && !exact && np > 1 && np + 16 < CTX && spec && !cJSON_IsFalse(bd) && q4w8_fits(W8, np + 64), alone = cJSON_IsString(bd) && !strcmp(bd->valuestring, "alone"); if (FL) q4fl_sleep(FL, !fast); q4s_all(S, fast, seq[np - 1]); { /* the system text behind the frame up to the date or the folder, which OpenCode writes at its end: this part is the same tomorrow and in another folder, so it is worth saving. No such place found: without the last 400 words */
    int e_ = mark; while (e_ > 0 && e_ + 2 < np && seq[e_] == 248045 && SYS >= 0 && seq[e_ + 1] == SYS) { int k = e_ + 2; while (k < np && seq[k] != T_END) ++k; if (k + 2 >= np) break; e_ = k + 2; } q4s_fixed(S, e_ - 400 > mark ? same_until(seq, mark, e_) : 0); }
  const double b0 = heat("battery"), h0 = heat("quiet_therm");
  const double t0 = now_ms(), c0 = cpu_ms(); q4s_info pi = { 0 }; rd rs = { r, &g, cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(body, "return_progress")), -1, 0, np, 0, 0 }; q4c_stat cz; q4c_stats(q4e_ctx(E), -1, &cz, 1); RD = &rs; const int rc = q4s_prompt(S, seq, np - fast, mark, reading, &rs, &pi); RD = NULL; const double t1 = now_ms(), c1 = cpu_ms();
  fprintf(stderr, "[serve] prompt %d tokens: %d known (%s), %d read in %.0f ms (CPU %.0f ms); effort %d budget %d temp %.2f%s max %d%s\n", np, pi.kept, pi.how ? pi.how : "-", pi.read, t1 - t0, c1 - c0, effort, budget, sp.temp, exact ? " exact" : "", maxt, rc == -2 ? "; STOPPED while reading" : "");
  q4c_stats(q4e_ctx(E), -1, &cz, 1); if (cz.words) fprintf(stderr, "[serve] reading: %.0f changed pools per word and layer, choice %.0f ms, bringing in %.0f ms, store %.0f ms\n", (double)cz.changed / (double)cz.words, cz.score_ms, cz.copy_ms, cz.add_ms);
  if (rc && rs.open) { if (rc == -1) { sendf(r, "data: {\"error\":{\"code\":500,\"message\":\"the NPU reported an error, please try again\",\"type\":\"server_error\"}}\n\n"); fprintf(stderr, "[serve] the NPU reported an error while reading\n"); } goto end; }
  if (rc) { if (rc == -1) send_err(r, 500, "the NPU reported an error, please try again"); else if (rc == -3) send_full(r, np, CTX); goto end; }   // -2: the client has gone
  if (g.stream) open_stream(&rs);
  double u1, k1, u2, k2; cpu_split(&u1, &k1); q4x_stat x0, x1; q4x_stats(X, &x0, 0); q4e_stat e0, e1; q4e_stats(E, &e0, 0);
  int ns = np, ngen = 0, nthink = 0, full = 0, rounds = 0, kept = 0; wrote wf = { 0 }; int slow = !fast, tried = 0, oldw = 0; double share = 0;
  again: if (!slow) { const int e_ = write_fast(r, &g, &sp, seq, &ns, maxt, budget, !alone, &wf); ngen = wf.ngen; nthink = wf.nthink; if (!e_ && wf.low && !g.finished) { q4s_info p2 = { 0 }; q4fl_sleep(FL, 1); q4s_all(S, 0, 0); if (q4s_prompt(S, seq, ns, 0, NULL, NULL, &p2)) { g.finish = "error"; g.finished = 1; } slow = 1; tried = 0; share = 0.7; } }
  // The drafter guesses the word after next, a pass reads the chosen word and the guess, then the guess is kept or not (q4h_verify: what comes out follows the model alone, at every temperature). `open`: so many words of the last pass count, but that is not entered yet
  static long nreq; ++nreq; int row = 0, open = 0, thinks[2] = { -1, -1 }; int32_t guess = -1;
  while (slow && !g.finished && !gone(r) && !g_stop) {
    if (ngen >= maxt) { g.finished = 1; g.finish = "length"; break; }
    // the word comes from the NPU (sp_q4pick): with the pass itself, or once more from its candidates (the first word of an answer; other words forbidden than expected). Nothing is calculated here
    int32_t tok; const int think = g.mode == 1; if (think && budget >= 0 && nthink >= budget) tok = T_TH_END; else { const q4draw_out *w = thinks[row] == think ? q4e_drawn(E, 0) : NULL; if (!w && guess < 0) { draw_set(q4e_draw_in(E, 0), &sp, seq, ns, think, think, -1, NULL, 1); w = q4e_draw_again(E, 0); } if (!w) { g.finish = "error"; break; } tok = w->tok[row]; sp.seed = w->seed[row]; }
    const int hit = guess >= 0 && tok == guess;
    if (TR) { const q4cand *np = (const q4cand *)q4e_cand(E, row); if (np) fprintf(TR, "%ld %d %d %d %.3f %d %d\n", nreq, ngen, tok, np[1].id, np[0].l - np[1].l, row, guess); fflush(TR); }
    if (tok == T_END || tok == T_EOS) { g.finished = 1; g.finish = "stop"; break; }
    if (g.mode == 1) ++nthink; seq[ns++] = tok; ++ngen; oldw += fast; on_token(&g, tok); if (guess >= 0) { ++rounds; kept += hit; ++tried; share += 0.05 * (hit - share); } guess = -1;
    if (hit) { open = 2; row = 1; continue; }   // the guess was right: the scores behind it are there already
    if (g.finished || gone(r) || g_stop) break; if (ngen >= maxt) { g.finished = 1; g.finish = "length"; break; }
    if (fast && wf.turns < SWITCHES && tried >= BACK_AFTER && share >= BACK && q4w8_fits(W8, ns)) { if (open && q4s_take(S, open)) { g.finish = "error"; open = 0; break; } open = 0; slow = 0; q4fl_sleep(FL, 0); wf.ngen = ngen; wf.nthink = nthink; goto again; }      // the engine has read everything but the last word: what write_fast wants
    int32_t two[2] = { tok, 0 }; int w = 1, rc_ = 0; const q4draw_dist *dg = NULL;
    if (spec && ns + 1 < CTX && ngen + 1 < maxt) { const int th = g.mode == 1; draw_set(q4e_draw_in(E, 1), &sp, seq, ns, th, th, -1, NULL, 1); if (!(rc_ = q4s_draft(S, open, tok))) { const q4draw_out *d = q4e_drawn(E, 1); if (!d) rc_ = -1; else { const int t = q4e_drow(E); dg = &d->d[t]; two[1] = guess = d->tok[t]; sp.seed = d->seed[t]; w = 2; } } } else if (open) rc_ = q4s_take(S, open);
    thinks[0] = g.mode == 1; thinks[1] = g.mode == 1 && guess != T_TH_END; if (!rc_) draw_set(q4e_draw_in(E, 0), &sp, seq, ns, thinks[0], thinks[1], guess, dg, 0);
    if (rc_ || q4s_open_pass(S, two, w)) { g.finish = "error"; open = 0; break; } open = 1; row = 0;
  }
  if (open && q4s_take(S, open)) g.finish = "error";
  full = ns >= CTX; const double t2 = now_ms(), c2 = cpu_ms(); cpu_split(&u2, &k2); q4x_stats(X, &x1, 0); q4e_stats(E, &e1, 0); if (g.mode == 3) { badd(&g.content, "<tool_call>", 11); badd(&g.content, g.call.s ? g.call.s : "", g.call.n); }
  if (g.finish && !strcmp(g.finish, "stop") && !g.nstops && g.mode == 0) { const int h = effort == QE_OFF ? 2 : 1; const cJSON *c0_ = g.calls ? cJSON_GetArrayItem(g.calls, 0) : NULL; remember(g.content.s, g.content.n, c0_ ? cJSON_GetObjectItemCaseSensitive(c0_, "id")->valuestring : NULL, seq + np - h, ns - np + h); if (g.calls) g.finish = "tool_calls"; }
  else if ((r->failed || g_stop) && g.mode == 0 && !g.calls && !g.nstops && g.content.sent == g.content.n) { const int h = effort == QE_OFF ? 2 : 1; remember(g.content.s, g.content.n, NULL, seq + np - h, ns - np + h); }   // stopped by the user: the page sends back what it has seen
  fprintf(stderr, "[serve] wrote %d tokens (%d thinking) in %.0f ms (%.1f tok/s; programs %.1f ms per token, CPU %.2f ms: %.2f own + %.2f kernel; %.1f experts missing per token, %.2f ms waiting for them), finish %s%s%s\n", ngen, nthink, t2 - t1, ngen ? ngen * 1e3 / (t2 - t1) : 0, ngen ? (e1.work_ms - e0.work_ms) / ngen : 0, ngen ? (c2 - c1) / ngen : 0, ngen ? (u2 - u1) / ngen : 0, ngen ? (k2 - k1) / ngen : 0, ngen ? (double)(x1.missed - x0.missed) / ngen : 0, ngen ? (x1.wait_ms - x0.wait_ms) / ngen : 0, g.finish ? g.finish : "?", full ? ", context full" : "", r->failed ? " (client gone)" : "");
  const double old_ = (double)(e1.passes - e0.passes), all_ = fast ? wf.passes + old_ : old_; const int own = rounds, ownk = kept; if (fast) { rounds += wf.guesses; kept += wf.kept; const double k = wf.passes + 1e-9; fprintf(stderr, "[serve] block drafter%s: %d passes (8 / 4 / 2 words: %d / %d / %d), %.3f words per pass, %d of %d guesses kept; per pass %.1f experts missing, %.1f ms waiting for them, TPU %.1f ms, word pick %.1f\n", alone ? " (no guesses)" : "", wf.passes, wf.gear[0], wf.gear[1], wf.gear[2], (ngen - oldw) / k, wf.kept, wf.guesses, wf.missing / k, wf.load_ms / k, wf.tpu_ms / k, wf.pick_ms / k); if (oldw) fprintf(stderr, "[serve] too few guesses were right: %d of the %d words with passes of 2 words (%.0f passes, %d of %d guesses kept), %d turns of the block drafter\n", oldw, ngen, old_, ownk, own, wf.turns); }
  note_use(fast ? oldw ? "dflash2 + 2 words" : "dflash2" : exact ? "exact" : spec ? "2 words" : "1 word", sp.temp, np, pi.read, t1 - t0, ngen, t2 - t1, all_, fast ? wf.gear : NULL, rounds ? 100.0 * kept / rounds : 0, (wf.missing + (fast && !oldw ? 0 : (double)(x1.missed - x0.missed) - (fast ? wf.missing : 0))) / (all_ + 1e-9), ngen ? (c2 - c1) / ngen : 0, g.finish, b0, h0);
  if (rounds && !fast) fprintf(stderr, "[serve] drafter: %d of %d guesses kept (%.1f %%), %.3f words per pass, %.2f ms per guess\n", kept, rounds, 100.0 * kept / rounds, (double)ngen / (double)(e1.passes - e0.passes + 1e-9), (e1.draft_ms - e0.draft_ms) / (double)(e1.drafts - e0.drafts + 1e-9));
  if (ngen && !fast) { const double k = (double)(e1.passes - e0.passes) + 1e-9; fprintf(stderr, "[serve] per pass: %.1f ms = rows %.1f, handing over %.1f, waiting for programs %.1f, for experts %.1f, rest %.1f; + accept %.2f; calls %.1f, second calls %.1f\n", (e1.ms - e0.ms) / k, (e1.rows_ms - e0.rows_ms) / k, (e1.send_ms - e0.send_ms) / k, (e1.wait_ms - e0.wait_ms) / k, (e1.load_ms - e0.load_ms) / k, (e1.ms - e0.ms - e1.rows_ms + e0.rows_ms - e1.send_ms + e0.send_ms - e1.wait_ms + e0.wait_ms - e1.load_ms + e0.load_ms) / k, (e1.accept_ms - e0.accept_ms) / k, (e1.calls - e0.calls) / k, (e1.second - e0.second) / k); }
  q4c_stats(q4e_ctx(E), -1, &cz, 1); if (cz.words) { const double k = (double)(e1.passes - e0.passes) + 1e-9; fprintf(stderr, "[serve] long chat, per pass: choice %.2f, bringing in %.2f, store %.2f ms; changed pools per word and layer %.0f, brought in %.0f; early look %s, too late %ld\n", cz.score_ms / k, cz.copy_ms / k, cz.add_ms / k, (double)cz.changed / (double)cz.words, (double)cz.copied / (double)cz.calls, cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(body, "early_look")) ? "on" : "off", e1.late - e0.late); }
  cJSON *tm = cJSON_CreateObject(); cJSON_AddNumberToObject(tm, "cache_n", pi.kept); cJSON_AddNumberToObject(tm, "prompt_n", pi.read); cJSON_AddNumberToObject(tm, "prompt_ms", t1 - t0); cJSON_AddNumberToObject(tm, "prompt_per_second", pi.read * 1e3 / (t1 - t0 + 1e-9));
  cJSON_AddNumberToObject(tm, "predicted_n", ngen); cJSON_AddNumberToObject(tm, "predicted_ms", t2 - t1); cJSON_AddNumberToObject(tm, "predicted_per_second", ngen * 1e3 / (t2 - t1 + 1e-9)); cJSON_AddNumberToObject(tm, "cpu_ms_per_token", ngen ? (c2 - c1) / ngen : 0);
  cJSON_AddNumberToObject(tm, "passes", all_); if (rounds) { cJSON_AddNumberToObject(tm, "draft_n", rounds); cJSON_AddNumberToObject(tm, "draft_n_accepted", kept); }
  cJSON *us = cJSON_CreateObject(); cJSON_AddNumberToObject(us, "prompt_tokens", np); cJSON_AddNumberToObject(us, "completion_tokens", ngen); cJSON_AddNumberToObject(us, "total_tokens", ns); const char *fin = g.finish ? g.finish : "stop";
  if (g.stream) {
    flush_field(&g, &g.reasoning, "reasoning_content", 1); flush_field(&g, &g.content, "content", 1);
    cJSON *j = chunk(&g, cJSON_CreateObject(), fin); cJSON_AddItemToObject(j, "usage", us); cJSON_AddItemToObject(j, "timings", tm); if (full) cJSON_AddTrueToObject(j, "context_full"); sse(r, j); cJSON_Delete(j); send_all(r, "data: [DONE]\n\n", 14);
  } else {
    cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "id", g.id); cJSON_AddStringToObject(j, "object", "chat.completion"); cJSON_AddNumberToObject(j, "created", (double)g.created); cJSON_AddStringToObject(j, "model", ALIAS);
    cJSON *ch = cJSON_AddArrayToObject(j, "choices"), *c = cJSON_CreateObject(), *m = cJSON_CreateObject(); cJSON_AddNumberToObject(c, "index", 0); cJSON_AddStringToObject(m, "role", "assistant");
    { char *u = utf8_dup(g.content.s ? g.content.s : "", g.content.n); cJSON_AddStringToObject(m, "content", u); free(u); } if (g.reasoning.n) { char *u = utf8_dup(g.reasoning.s, g.reasoning.n); cJSON_AddStringToObject(m, "reasoning_content", u); free(u); }
    if (g.calls) { cJSON_AddItemToObject(m, "tool_calls", g.calls); g.calls = NULL; } cJSON_AddItemToObject(c, "message", m); cJSON_AddStringToObject(c, "finish_reason", fin); cJSON_AddItemToArray(ch, c); cJSON_AddItemToObject(j, "usage", us); cJSON_AddItemToObject(j, "timings", tm); if (full) cJSON_AddTrueToObject(j, "context_full"); send_json(r, 200, j); cJSON_Delete(j);
  }
end:
  for (int i = 0; i < g.nstops; ++i) free(g.stops[i]); free(g.stops); free(g.content.s); free(g.reasoning.s); free(g.call.s); cJSON_Delete(g.calls); free(seq);
bye:
  cJSON_Delete(body); js_free(q);
}

static void handle(req *r) {
  char *q = strchr(r->path, '?'); if (q) *q = 0;
  if (!origin_ok(r->origin) || !host_ok(r->host)) { r->origin[0] = 0; send_err(r, 403, "this web page may not use the server (see QWEN_CORS, QWEN_HOSTS)"); return; }
  if (!strcmp(r->method, "GET") && (!strcmp(r->path, "/") || !strcmp(r->path, "/index.html"))) {   // no token needed: the page holds nothing private, its requests do need it
    const long n = (long)(webui_end - webui); send_head(r, 200, "text/html; charset=utf-8", n, "Cache-Control: no-cache\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
      "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n"); send_all(r, webui, (size_t)n); return; }
  if (!strcmp(r->method, "GET") && !strcmp(r->path, "/favicon.ico")) { send_head(r, 204, NULL, 0, NULL); return; }
  if (!r->auth && strcmp(r->method, "OPTIONS") && strcmp(r->path, "/health")) { send_err(r, 401, "token needed (Authorization: Bearer)"); return; }
  if (!strcmp(r->method, "OPTIONS")) { send_head(r, 204, NULL, 0, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n"); return; }
  if (!strcmp(r->method, "GET") && (!strcmp(r->path, "/health") || !strcmp(r->path, "/v1/health"))) { cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "status", "ok"); send_json(r, 200, j); cJSON_Delete(j); return; }
  if (!strcmp(r->method, "GET") && (!strcmp(r->path, "/v1/models") || !strcmp(r->path, "/models"))) {
    cJSON *j = cJSON_CreateObject(), *a; cJSON_AddStringToObject(j, "object", "list"); a = cJSON_AddArrayToObject(j, "data"); cJSON *m = cJSON_CreateObject();
    cJSON_AddStringToObject(m, "id", ALIAS); cJSON_AddStringToObject(m, "object", "model"); cJSON_AddNumberToObject(m, "created", 0); cJSON_AddStringToObject(m, "owned_by", "local");
    cJSON *meta = cJSON_AddObjectToObject(m, "meta"); cJSON_AddNumberToObject(meta, "n_ctx", CTX); cJSON_AddNumberToObject(meta, "n_vocab", VOC);
    cJSON_AddItemToArray(a, m); send_json(r, 200, j); cJSON_Delete(j); return; }
  if (!strcmp(r->method, "POST") && (!strcmp(r->path, "/v1/chat/completions") || !strcmp(r->path, "/chat/completions"))) { handle_chat(r); return; }
  send_err(r, 404, "no route for %s %s", r->method, r->path);
}
static void on_stop(int s) { (void)s; if (g_stop) _exit(1); g_stop = 1; }   // a second signal exits at once
static void soft_src(void *c, int l, int e, char *d) { q4sw_expert(q4sw_file(c, l), e, d); }
static void wake(int on) { q4x_awake(X, on); if (M->ctx && !strcmp(M->name, "NPU")) q4npu_wake(M, on); }
static int need(const char *n, int id) { if (qtok_find(TK, n) == id) return 0; fprintf(stderr, "[serve] the vocabulary has %s at another place\n", n); return 1; }
/* how many experts per layer stay in memory: auto-scales from 152/128 (16 GB Pixel 11 Pro XL/Fold) down to 64/48/32 (12 GB Pixel 11) based on free RAM */
enum { SL_MIN = 32, SL_LOW = 128, SL_HIGH = 144, SL_HIGH_FT = 152, MB_BASE = 1770 /* engine + p1c + head/embed */, MB_KEEP = 1400 /* headroom for browser + snapshots + Android */ };
static long mem_free(void) { FILE *f = fopen("/proc/meminfo", "r"); char l[128]; long k = 0; while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld kB", &k) == 1) break; if (f) fclose(f); return k / 1024; }
static int pick_slots(int want, long mb, int layers, int is_ft) { const int hi = is_ft ? SL_HIGH_FT : SL_HIGH; const long sb = is_ft ? 794624L : (long)SLOT; const long kv_mb = (long)(CTX / 1024 * 6.0);
  if (want > 0) { fprintf(stderr, "[serve] %d experts per layer in memory: asked for (QWEN_SLOTS / --slots), %ld MB free\n", want, mb); return want; }
  const int cands[] = { hi, 128, 112, 96, 80, 64, 48, 32 }; int n = SL_MIN; long best_left = 0;
  for (size_t i = 0; i < sizeof cands / sizeof cands[0]; ++i) { const long x = (long)layers * cands[i] * sb >> 20, left = mb - MB_BASE - x - kv_mb, need_keep = (cands[i] == hi) ? 1900 : MB_KEEP; if (left >= need_keep) { n = cands[i]; best_left = left; break; } best_left = left; }
  fprintf(stderr, "[serve] %d experts per layer in memory (auto): %ld MB free, ctx %d (~%ld MB headroom)\n", n, mb, CTX, best_left); return n; }
/* The block drafter and its programs take about FLASH_MB. It stays off if that would push out too many experts: fewer than FL_SLOTS per layer would be left, or more than two steps of the list */
enum { FLASH_MB = 1000 /* 430 measured; the rest stays free for a second program like OpenCode: with 520 and 152 experts only 1.1 GB were left while it had 27,000 words read (12-30) */, FL_SLOTS = 48 };      /* measured 12-30, drafter with 16 experts per layer less against without it: program 28.8 / 20.3, 27.3 / 18.5, 20.8 / 17.7, 21.1 / 15.7 tokens/s (96 / 112, 80 / 96, 64 / 80, 48 / 64 experts). Fewer than 48: not measured, so off */
static int room_for_flash(int want, long mb, int layers, int is_ft, int *slots) { const int a = pick_slots(want, mb, layers, is_ft), b = want > 0 ? a : pick_slots(want, mb - FLASH_MB, layers, is_ft); const char *m = getenv("QWEN_DFLASH_MIN"); const int least = m && atoi(m) > 0 ? atoi(m) : FL_SLOTS;      /* the variable is for tests */
  const int ok = b >= least && a - b <= 40 && (want <= 0 || mb - MB_BASE - ((long)layers * a * (is_ft ? 794624L : (long)SLOT) >> 20) - (long)(CTX / 1024 * 6.0) - FLASH_MB > 700); *slots = ok ? b : a; if (!ok) fprintf(stderr, "[serve] block drafter off: it would leave %d instead of %d experts per layer in memory\n", b, a); return ok; }
int main(int argc, char **argv) {
  const char *host = "127.0.0.1", *wd = NULL, *vocab = NULL, *experts = NULL, *scales = NULL, *ngram = NULL, *progs = NULL, *p1 = NULL, *loop = NULL, *loop16 = NULL, *split = NULL; const char *w8dir = NULL, *keepdir = NULL; int port = 8106, slots = 0, power = 7, soft = 0, snaps = 9, block = 0, draft = 1;
  for (int i = 1; i < argc; ++i) { const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL; if (v) ++i; else k = "?";
    if (!strcmp(k, "--host")) host = v; else if (!strcmp(k, "--port")) port = atoi(v); else if (!strcmp(k, "--weights")) wd = v; else if (!strcmp(k, "--vocab")) vocab = v; else if (!strcmp(k, "--experts")) experts = v; else if (!strcmp(k, "--scales")) scales = v; else if (!strcmp(k, "--ngram")) ngram = v; else if (!strcmp(k, "--progs")) progs = v; else if (!strcmp(k, "--p1")) p1 = v; else if (!strcmp(k, "--loop")) loop = v; else if (!strcmp(k, "--loop16")) loop16 = v; else if (!strcmp(k, "--split")) split = v; else if (!strcmp(k, "--block")) block = atoi(v);
    else if (!strcmp(k, "--slots")) slots = atoi(v)   /* auto = 0 */; else if (!strcmp(k, "--power")) power = atoi(v); else if (!strcmp(k, "--soft")) soft = atoi(v); else if (!strcmp(k, "--draft")) draft = atoi(v); else if (!strcmp(k, "--snapshots")) snaps = atoi(v); else if (!strcmp(k, "--ctx")) CTX = atoi(v); else if (!strcmp(k, "--alias")) ALIAS = v; else if (!strcmp(k, "--w8")) w8dir = v; else if (!strcmp(k, "--keep")) keepdir = v; else { fprintf(stderr, "q4serve: unknown option %s (see the top of q4serve.c)\n", k); return 1; } }
  if (CTX < 4096 || CTX > Q4_MAXPOS) { fprintf(stderr, "--ctx: 4096 .. %d\n", Q4_MAXPOS); return 1; }
  if (!wd || !vocab || (!soft && (!experts || !progs || !p1 || !loop || !split))) { fprintf(stderr, "--weights, --vocab, --experts, --progs, --p1, --loop and --split are needed\n"); return 1; } char err[512]; const double t0 = now_ms(); if (!(TK = qtok_open(vocab, err, sizeof err))) { fprintf(stderr, "[serve] tokenizer: %s\n", err); return 2; }
  if (need("<|im_end|>", T_END) || need("<|endoftext|>", T_EOS) || need("<|im_start|>", 248045) || need("<think>", T_TH) || need("</think>", T_TH_END) || need("<tool_call>", T_CALL) || need("</tool_call>", T_CALL_END) || qtok_n(TK) != VOC) return 2;
  #define NO(what) do { fprintf(stderr, "[serve] cannot start: %s: %s\n", what, err); return 2; } while (0)
  const int layers = NL + (draft ? 1 : 0); const long mb0 = mem_free(); const int is_ft = (!soft && loop && strstr(loop, "sp_ft_") != NULL); { const char *off = getenv("QWEN_DFLASH"); if (off && *off == '0') w8dir = NULL; } if (w8dir && access(w8dir, R_OK)) { fprintf(stderr, "[serve] block drafter off: %s is not there\n", w8dir); w8dir = NULL; } if (w8dir && !room_for_flash(slots, mb0, layers, is_ft, &slots)) w8dir = NULL; else if (!w8dir) slots = pick_slots(slots, mb0, layers, is_ft); if (w8dir) setenv("QWEN_W8", w8dir, 1); if (soft) { fprintf(stderr, "[serve] there is no CPU mode: this server runs on the NPU\n"); return 1; } { const q4npu_opts no = { progs, p1, loop, 0, NL - 1, 1, draft, block > 0 && loop16, loop16, layers * slots, power, NULL, 0, split, 31039488 }; 
#ifdef STAND_IN   // tests: test/null.c, no NPU
    q4be *q4null_open(int slots); (void)no; if (!(M = q4null_open(layers * slots))) NO("stand-in");
#else
    if (!(M = q4npu_open(&no, err, sizeof err))) NO("NPU");
#endif
    }
  const q4x_opts xo = { soft ? NULL : experts, soft ? soft_src : NULL, M, layers, slots, 2, 0, 0, soft ? NULL : scales }; if (!(X = q4x_open(&xo, M, err, sizeof err))) NO("experts"); if (!(RW = q4r_open(wd, ngram, err, sizeof err))) NO("rows"); const q4e_opts eo = { 0, NL - 1, 1, draft, q4r_embed, ROWS_NGRAM, RW, ngram ? (void (*)(void *, const int32_t *, int))ROWS_AHEAD : NULL, NULL, NULL, wd, block > 0, 4, alive }; if (!(E = q4e_open(&eo, M, X, err, sizeof err))) NO("engine"); if (block && q4p_open(E, block, err, sizeof err)) NO("prompts"); S = q4s_open(E, snaps);
  if (w8dir) { char p[700]; snprintf(p, sizeof p, "%s/flash", w8dir); if (!(W8 = q4w8_open(E, err, sizeof err)) || !(FL = q4fl_open(E, p, err, sizeof err))) { fprintf(stderr, "[serve] block drafter off: %s\n", err); W8 = NULL; FL = NULL; } else { E->fl = FL; q4fl_sleep(FL, 1); fprintf(stderr, "[serve] block drafter on%s, %ld MB free now\n", getenv("QWEN_EXACT") && *getenv("QWEN_EXACT") == '1' ? ", but QWEN_EXACT=1: only for requests with \"exact\": false" : "", mem_free()); } }
  { int32_t t[8]; if (qtok_encode(TK, "system", 6, QT_PLAIN, t, 8) == 1) SYS = t[0]; const char *off = getenv("QWEN_KEEP"); if (keepdir && !(off && *off == '0')) { /* valid for these model files and this form of the state only */
      uint64_t key = 0x51344B31; const char *fs[3] = { experts, wd, vocab }; for (int i = 0; i < 3; ++i) { struct stat st; if (fs[i] && !stat(fs[i], &st)) key = (key ^ (uint64_t)st.st_size ^ (S_ISDIR(st.st_mode) ? 0 : (uint64_t)st.st_mtime << 20)) * 0x9E3779B97F4A7C15ull; } key ^= q4e_snapfixed(E); if (q4s_disk(S, keepdir, key, 4 /* OpenCode: two forms of the text (tool servers late or not) for each level of thinking in use */)) fprintf(stderr, "[state] %s cannot be used, goes on without saving\n", keepdir); } }
  if (getenv("QWEN_LOG")) USE = fopen(getenv("QWEN_LOG"), "a");
  fprintf(stderr, "[serve] ready in %.1f s on %s; held: %.0f MB experts (%d per layer), up to %.0f MB snapshots; %ld MB free before, %ld now\n", (now_ms() - t0) / 1e3, M->name, (double)layers * slots * M->expert / 1e6, slots, snaps * 17.2 + (double)q4s_limit / 1e6, mb0, mem_free());
  if (getenv("Q4_STATE")) { const double z = now_ms(); if (!q4s_read(S, getenv("Q4_STATE"))) fprintf(stderr, "[serve] goes on with a saved text of %d words (%.1f s)\n", q4s_pos(S), (now_ms() - z) / 1e3); }   // tests: long reads over several runs
  if (getenv("Q4_TRACE")) TR = fopen(getenv("Q4_TRACE"), "a");
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in a = { 0 }; a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); inet_pton(AF_INET, host, &a.sin_addr);
  if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("bind/listen"); return 3; }
  // sigaction WITHOUT SA_RESTART: bionic's signal() restarts accept(), so SIGTERM only set the flag and the server never exited
  // (2026-12-12: pkill and timeout 900 both left a root lfm_serve holding the NPU buffers for 5.7 h)
  struct sigaction sa = { 0 }; sa.sa_handler = on_stop; sigemptyset(&sa.sa_mask); sa.sa_flags = 0; sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL);
  signal(SIGPIPE, SIG_IGN); srand((unsigned)time(NULL));
  fprintf(stderr, "[serve] listening on http://%s:%d (model %s, context %d)\n", host, port, ALIAS, CTX);
  const int idle = getenv("QWEN_IDLE_MS") ? atoi(getenv("QWEN_IDLE_MS")) : 3000; int awake = 1; wake(1);      /* or the first conversation runs with the storage asleep */
  // Browsers open spare connections and leave them silent: those wait in w[] (2 s at most) while the ones that have something to say are served.
  const int quit = getenv("QWEN_QUIT_MS") ? atoi(getenv("QWEN_QUIT_MS")) : 0; double heard = now_ms();   // > 0: stop by itself after this long without any request (an open page asks every 15 s)
  enum { NW = 64 }; struct { int fd; double t; } w[NW]; int nw = 0; double last = now_ms();
  while (!g_stop) {
    struct pollfd pf[NW + 1]; pf[0] = (struct pollfd){ s, nw < NW ? POLLIN : 0, 0 }; for (int i = 0; i < nw; ++i) pf[i + 1] = (struct pollfd){ w[i].fd, POLLIN, 0 };
    const int n0 = nw, k = poll(pf, (nfds_t)nw + 1, nw ? 200 : awake ? idle : quit > 0 ? 1000 : -1); if (k < 0) { if (errno != EINTR) { perror("poll"); usleep(100000); } continue; }
    if (quit > 0 && !nw && !pf[0].revents && now_ms() - heard > quit) { fprintf(stderr, "[serve] no request for %d s\n", quit / 1000); break; }
    if (awake && now_ms() - last >= idle) { wake(0); awake = 0; }   // idle: let the NPU and the memory clock rest
    if (pf[0].revents) {
      const int c = accept(s, NULL, NULL); if (c < 0) { if (errno != EINTR) { perror("accept"); if (errno == EBADF || errno == EINVAL || errno == ENOTSOCK) break; usleep(100000); } }
      else { struct timeval rt = { 2, 0 }, wt = { 30, 0 }; setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt); setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &wt, sizeof wt);
        w[nw].fd = c; w[nw++].t = now_ms(); }
    }
    for (int i = 0; i < n0 && !g_stop; ++i) if (pf[i + 1].revents) {
      req r = { 0 }; r.fd = w[i].fd; w[i].fd = -1; const int rc = read_request(&r); if (rc >= 0) heard = now_ms();
      if (rc > 0) send_err(&r, rc, "bad request"); else if (rc == 0) { if (!strcmp(r.method, "POST")) { if (!awake) { wake(1); awake = 1; } } handle(&r); if (!strcmp(r.method, "POST")) last = heard = now_ms(); }
      free(r.body); close(r.fd);
      if (rc == 0 && !strcmp(r.method, "POST")) for (int q = 0; q < nw; ++q) w[q].t = now_ms();   // the others could not be heard during a long answer
    }
    int m = 0; for (int i = 0; i < nw; ++i) { if (w[i].fd < 0) continue; if (now_ms() - w[i].t > 2000) { struct pollfd q = { w[i].fd, POLLIN, 0 }; if (poll(&q, 1, 0) <= 0) { close(w[i].fd); continue; } } w[m++] = w[i]; } nw = m;
  }
  for (int i = 0; i < nw; ++i) close(w[i].fd);
  if (getenv("Q4_STATE") && q4s_pos(S) > 2048) { const int n = q4s_pos(S), b = q4s_write(S, getenv("Q4_STATE")); fprintf(stderr, "[serve] text of %d words saved: %s\n", n, b ? "FAILED" : "ok"); }
  fprintf(stderr, "[serve] stopped\n"); return 0;
}
