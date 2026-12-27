/* q4w.c: see q4w.h */
#include "q4w.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
static double bpv(const char * t) { return !strcmp(t, "u4") ? .5 : !strcmp(t, "u2") ? .25 : !strcmp(t, "i8") ? 1 : !strcmp(t, "f16") || !strcmp(t, "bf16") || !strcmp(t, "i16") ? 2 : !strcmp(t, "f32") || !strcmp(t, "i32") ? 4 : 0; }
void q4w_close(q4wf * f) { if (f->map) munmap(f->map, f->len); if (f->fd > 0) close(f->fd); free(f->t); memset(f, 0, sizeof *f); }
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); if (h) fclose(h); q4w_close(f); return -1; } while (0)
int q4w_open(q4wf * f, const char * dir, const char * part, char * err, size_t errn) {
    memset(f, 0, sizeof *f); snprintf(f->path, sizeof f->path, "%s/%s", dir, part); char p[300], l[512]; snprintf(p, sizeof p, "%s.bin", f->path); FILE * h = NULL; struct stat st; f->fd = open(p, O_RDONLY | O_CLOEXEC); if (f->fd < 0 || fstat(f->fd, &st)) FAIL("cannot open %s", p); f->len = (size_t) st.st_size;
    f->map = mmap(NULL, f->len, PROT_READ, MAP_SHARED, f->fd, 0); if (f->map == MAP_FAILED) { f->map = NULL; FAIL("cannot map %s", p); } snprintf(p, sizeof p, "%s.tsv", f->path); if (!(h = fopen(p, "r"))) FAIL("cannot open %s", p); int cap = 0; if (!fgets(l, sizeof l, h)) FAIL("%s is empty", p);
    while (fgets(l, sizeof l, h)) { if (f->nt == cap) f->t = realloc(f->t, (size_t) (cap = 2 * cap + 32) * sizeof *f->t); q4t * t = &f->t[f->nt]; memset(t, 0, sizeof *t); char sh[80]; if (sscanf(l, "%39s %7s %79s %zu %zu %d", t->name, t->type, sh, &t->off, &t->n, &t->rot) != 6) FAIL("%s: line %d", p, f->nt + 2); int64_t k = 1; for (char * s = sh; *s && t->nd < 4;) { t->d[t->nd] = strtoll(s, &s, 10); k *= t->d[t->nd++]; if (*s == 'x') ++s; }
        if (t->off % 64 || t->off + t->n > f->len || (double) k * bpv(t->type) != (double) t->n) FAIL("%s: %s does not fit (%s, %zu bytes at %zu)", p, t->name, t->type, t->n, t->off); t->p = f->map + t->off; ++f->nt; }
    fclose(h); return 0; }
const q4t * q4w_get(const q4wf * f, const char * n) { for (int i = 0; i < f->nt; ++i) if (!strcmp(f->t[i].name, n)) return &f->t[i]; return NULL; }
const void * q4w_need(const q4wf * f, const char * n, const char * ty, int64_t k) { const q4t * t = q4w_get(f, n); int64_t m = t ? 1 : 0; for (int i = 0; t && i < t->nd; ++i) m *= t->d[i]; if (!t || strcmp(t->type, ty) || m != k) { fprintf(stderr, "%s: tensor %s (%s, %lld values) %s\n", f->path, n, ty, (long long) k, t ? "has another type or size" : "is missing"); exit(3); } return t->p; }
