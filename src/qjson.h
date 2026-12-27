/* qjson: small JSON reader / writer for the engine and the server. Keeps numbers as written, the order of the members, and strings with their length.
 * js_dumps writes like Python's json.dumps(v, ensure_ascii=False): the chat encoder of Qwen4 prints tools and tool arguments that way. */
#pragma once
#include <stddef.h>
typedef enum { JS_NULL, JS_FALSE, JS_TRUE, JS_NUM, JS_STR, JS_ARR, JS_OBJ } js_type;
typedef struct js { js_type t; char * s; size_t n; struct js ** v; char ** k; size_t * kn; int c; } js;      /* s, n: text of a string / a number as written; v[c]: elements or member values, k[c]: member names */
js * js_parse(const char * p, size_t n, char * err, size_t errn);      /* the whole text has to be one value; NULL + message otherwise. Depth at most 128 */
void js_free(js * v);
js * js_get(const js * o, const char * name);                          /* member or NULL (also if o is no object) */
const char * js_str(const js * v);                                     /* text of a string, else NULL */
double js_num(const js * v, double other); int js_bool(const js * v, int other);
typedef struct { char * p; size_t n, cap; } js_buf;
void jb_put(js_buf * b, const char * p, size_t n); void jb_puts(js_buf * b, const char * s);
void jb_printf(js_buf * b, const char * f, ...) __attribute__((format(printf, 2, 3)));
void js_dumps(const js * v, js_buf * out);                             /* Python style: ", " and ": ", UTF-8 stays */
void jb_quote(js_buf * b, const char * p, size_t n);                   /* "..." for our own answers; broken UTF-8 becomes U+FFFD */
