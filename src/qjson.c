/* qjson.c: see qjson.h */
#include "qjson.h"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
void jb_put(js_buf * b, const char * p, size_t n) { if (b->n + n + 1 > b->cap) { b->cap = 2 * (b->n + n) + 256; b->p = realloc(b->p, b->cap); if (!b->p) abort(); } if (n) memcpy(b->p + b->n, p, n); b->n += n; b->p[b->n] = 0; }
void jb_puts(js_buf * b, const char * s) { jb_put(b, s, strlen(s)); }
void jb_printf(js_buf * b, const char * f, ...) { char t[1024]; va_list a; va_start(a, f); const int n = vsnprintf(t, sizeof t, f, a); va_end(a); if (n < (int) sizeof t) { jb_put(b, t, (size_t) n); return; } char * q = malloc((size_t) n + 1); va_start(a, f); vsnprintf(q, (size_t) n + 1, f, a); va_end(a); jb_put(b, q, (size_t) n); free(q); }
typedef struct { const char * p, * e, * b; const char * msg; } rd;
static void ws(rd * r) { while (r->p < r->e && (*r->p == ' ' || *r->p == '\t' || *r->p == '\n' || *r->p == '\r')) ++r->p; }
static js * mk(js_type t) { js * v = calloc(1, sizeof *v); if (!v) abort(); v->t = t; return v; }
void js_free(js * v) { if (!v) return; for (int i = 0; i < v->c; ++i) { js_free(v->v[i]); if (v->k) free(v->k[i]); } free(v->v); free(v->k); free(v->kn); free(v->s); free(v); }
static int hex4(const char * p, unsigned * o) { unsigned x = 0; for (int i = 0; i < 4; ++i) { const char c = p[i]; x = x << 4 | (unsigned) (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : 99); if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return 0; } *o = x; return 1; }
static size_t u8put(unsigned c, char * o) { if (c < 0x80) { o[0] = (char) c; return 1; } if (c < 0x800) { o[0] = (char) (0xC0 | c >> 6); o[1] = (char) (0x80 | (c & 63)); return 2; } if (c < 0x10000) { o[0] = (char) (0xE0 | c >> 12); o[1] = (char) (0x80 | (c >> 6 & 63)); o[2] = (char) (0x80 | (c & 63)); return 3; } o[0] = (char) (0xF0 | c >> 18); o[1] = (char) (0x80 | (c >> 12 & 63)); o[2] = (char) (0x80 | (c >> 6 & 63)); o[3] = (char) (0x80 | (c & 63)); return 4; }
static char * str(rd * r, size_t * n) { /* after the opening quote */
    const char * q = r->p; while (q < r->e && *q != '"') q += *q == '\\' ? 2 : 1; if (q >= r->e) { r->msg = "a string has no end"; return NULL; } char * o = malloc((size_t) (q - r->p) + 4); size_t k = 0;
    while (*r->p != '"') { const char c = *r->p++; if ((unsigned char) c < 32) { r->msg = "control character in a string"; free(o); return NULL; } if (c != '\\') { o[k++] = c; continue; }
        const char x = *r->p++; switch (x) { case '"': case '\\': case '/': o[k++] = x; break; case 'b': o[k++] = '\b'; break; case 'f': o[k++] = '\f'; break; case 'n': o[k++] = '\n'; break; case 'r': o[k++] = '\r'; break; case 't': o[k++] = '\t'; break;
            case 'u': { unsigned a, b; if (r->e - r->p < 4 || !hex4(r->p, &a)) { r->msg = "bad \\u in a string"; free(o); return NULL; } r->p += 4; if (a >= 0xD800 && a < 0xDC00 && r->e - r->p >= 6 && r->p[0] == '\\' && r->p[1] == 'u' && hex4(r->p + 2, &b) && b >= 0xDC00 && b < 0xE000) { a = 0x10000 + ((a - 0xD800) << 10) + (b - 0xDC00); r->p += 6; } else if (a >= 0xD800 && a < 0xE000) a = 0xFFFD; k += u8put(a, o + k); break; }
            default: r->msg = "unknown escape in a string"; free(o); return NULL; } }
    ++r->p; o[k] = 0; *n = k; return o; }
static js * val(rd * r, int depth) {
    if (depth > 128) { r->msg = "nested too deeply"; return NULL; } ws(r); if (r->p >= r->e) { r->msg = "the text ends too early"; return NULL; } const char c = *r->p;
    if (c == '"') { ++r->p; js * v = mk(JS_STR); v->s = str(r, &v->n); if (!v->s) { js_free(v); return NULL; } return v; }
    if (c == '{' || c == '[') { const int ob = c == '{'; js * v = mk(ob ? JS_OBJ : JS_ARR); int cap = 0; ++r->p; ws(r); if (r->p < r->e && *r->p == (ob ? '}' : ']')) { ++r->p; return v; }
        for (;;) { char * k = NULL; size_t kn = 0; if (ob) { ws(r); if (r->p >= r->e || *r->p != '"') { r->msg = "a member needs a name in quotes"; js_free(v); return NULL; } ++r->p; k = str(r, &kn); if (!k) { js_free(v); return NULL; } ws(r); if (r->p >= r->e || *r->p != ':') { r->msg = "':' missing"; free(k); js_free(v); return NULL; } ++r->p; }
            js * x = val(r, depth + 1); if (!x) { free(k); js_free(v); return NULL; } int at = -1; if (ob) for (int i = 0; i < v->c; ++i) if (v->kn[i] == kn && !memcmp(v->k[i], k, kn)) at = i;      /* the same name twice: last value, first place (as Python) */
            if (at >= 0) { js_free(v->v[at]); v->v[at] = x; free(k); } else { if (v->c == cap) { cap = cap ? 2 * cap : 8; v->v = realloc(v->v, (size_t) cap * sizeof *v->v); if (ob) { v->k = realloc(v->k, (size_t) cap * sizeof *v->k); v->kn = realloc(v->kn, (size_t) cap * sizeof *v->kn); } } v->v[v->c] = x; if (ob) { v->k[v->c] = k; v->kn[v->c] = kn; } ++v->c; }
            ws(r); if (r->p >= r->e) { r->msg = "the text ends too early"; js_free(v); return NULL; } if (*r->p == ',') { ++r->p; continue; } if (*r->p == (ob ? '}' : ']')) { ++r->p; return v; } r->msg = "',' or a closing bracket missing"; js_free(v); return NULL; } }
    if (c == '-' || (c >= '0' && c <= '9')) { const char * q = r->p; if (*q == '-') ++q; if (q >= r->e || *q < '0' || *q > '9') goto bad; if (*q == '0') ++q; else while (q < r->e && *q >= '0' && *q <= '9') ++q; if (q < r->e && *q == '.') { ++q; if (q >= r->e || *q < '0' || *q > '9') goto bad; while (q < r->e && *q >= '0' && *q <= '9') ++q; }
        if (q < r->e && (*q == 'e' || *q == 'E')) { ++q; if (q < r->e && (*q == '+' || *q == '-')) ++q; if (q >= r->e || *q < '0' || *q > '9') goto bad; while (q < r->e && *q >= '0' && *q <= '9') ++q; } js * v = mk(JS_NUM); v->n = (size_t) (q - r->p); v->s = malloc(v->n + 1); memcpy(v->s, r->p, v->n); v->s[v->n] = 0; r->p = q; return v; bad: r->msg = "bad number"; return NULL; }
    #define WORD(w, t) if ((size_t) (r->e - r->p) >= sizeof w - 1 && !memcmp(r->p, w, sizeof w - 1)) { r->p += sizeof w - 1; return mk(t); }
    WORD("true", JS_TRUE) WORD("false", JS_FALSE) WORD("null", JS_NULL) r->msg = "unexpected character"; return NULL; }
js * js_parse(const char * p, size_t n, char * err, size_t errn) { rd r = { p, p + n, p, NULL }; js * v = val(&r, 0); if (v) { ws(&r); if (r.p != r.e) { r.msg = "something follows after the end"; js_free(v); v = NULL; } } if (!v && err) snprintf(err, errn, "JSON, byte %zu: %s", (size_t) (r.p - r.b), r.msg ? r.msg : "?"); return v; }
js * js_get(const js * o, const char * name) { if (!o || o->t != JS_OBJ) return NULL; const size_t n = strlen(name); for (int i = 0; i < o->c; ++i) if (o->kn[i] == n && !memcmp(o->k[i], name, n)) return o->v[i]; return NULL; }
const char * js_str(const js * v) { return v && v->t == JS_STR ? v->s : NULL; }
double js_num(const js * v, double other) { return v && v->t == JS_NUM ? strtod(v->s, NULL) : other; }
int js_bool(const js * v, int other) { return !v ? other : v->t == JS_TRUE ? 1 : v->t == JS_FALSE ? 0 : other; }
static void num(const js * v, js_buf * b) { /* whole numbers as written (-0 becomes 0), the rest as Python's repr(float) */
    if (!strpbrk(v->s, ".eE")) { jb_puts(b, strcmp(v->s, "-0") ? v->s : "0"); return; } const double d = strtod(v->s, NULL); if (isinf(d)) { jb_puts(b, d > 0 ? "Infinity" : "-Infinity"); return; } char t[40]; int p = 1; for (; p <= 17; ++p) { snprintf(t, sizeof t, "%.*e", p - 1, d); if (strtod(t, NULL) == d) break; }
    if (p > 17) p = 17; const int x = atoi(strchr(t, 'e') + 1); if (d != 0 && (x < -4 || x >= 16)) { char * e = strchr(t, 'e'); *e = 0; jb_puts(b, t); jb_printf(b, "e%c%02d", x < 0 ? '-' : '+', abs(x)); return; } snprintf(t, sizeof t, "%.*f", p - 1 - x > 1 ? p - 1 - x : 1, d); jb_puts(b, t); }
static void qstr(js_buf * b, const char * p, size_t n) { jb_put(b, "\"", 1); size_t a = 0; for (size_t i = 0; i < n; ++i) { const unsigned char c = (unsigned char) p[i]; if (c >= 32 && c != '"' && c != '\\') continue; jb_put(b, p + a, i - a); a = i + 1;
        switch (c) { case '"': jb_puts(b, "\\\""); break; case '\\': jb_puts(b, "\\\\"); break; case '\n': jb_puts(b, "\\n"); break; case '\r': jb_puts(b, "\\r"); break; case '\t': jb_puts(b, "\\t"); break; case '\b': jb_puts(b, "\\b"); break; case '\f': jb_puts(b, "\\f"); break; default: jb_printf(b, "\\u%04x", c); } } jb_put(b, p + a, n - a); jb_put(b, "\"", 1); }
void js_dumps(const js * v, js_buf * b) { switch (v->t) { case JS_NULL: jb_puts(b, "null"); break; case JS_TRUE: jb_puts(b, "true"); break; case JS_FALSE: jb_puts(b, "false"); break; case JS_NUM: num(v, b); break; case JS_STR: qstr(b, v->s, v->n); break;
        case JS_ARR: jb_puts(b, "["); for (int i = 0; i < v->c; ++i) { if (i) jb_puts(b, ", "); js_dumps(v->v[i], b); } jb_puts(b, "]"); break; case JS_OBJ: jb_puts(b, "{"); for (int i = 0; i < v->c; ++i) { if (i) jb_puts(b, ", "); qstr(b, v->k[i], v->kn[i]); jb_puts(b, ": "); js_dumps(v->v[i], b); } jb_puts(b, "}"); } }
void jb_quote(js_buf * b, const char * p, size_t n) { js_buf t = { 0 }; for (size_t i = 0; i < n;) { const unsigned char c = (unsigned char) p[i]; const size_t l = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0; int ok = l && i + l <= n; for (size_t k = 1; ok && k < l; ++k) ok = ((unsigned char) p[i + k] & 0xC0) == 0x80;
        if (ok) { jb_put(&t, p + i, l); i += l; } else { jb_puts(&t, "\xEF\xBF\xBD"); ++i; } } qstr(b, t.p ? t.p : "", t.n); free(t.p); }
