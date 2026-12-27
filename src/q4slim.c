/* q4slim <export dir> <part> <out dir> : copies a part of the export without the experts (tensors exps.*), same names and form, so that the exact chain can run from it together with the expert file */
#include "q4w.h"
#include <stdio.h>
#include <string.h>
int main(int c, char ** v) { if (c < 4) return 1; char e[300], p[400]; q4wf f; if (q4w_open(&f, v[1], v[2], e, sizeof e)) { puts(e); return 1; } snprintf(p, sizeof p, "%s/%s.bin", v[3], v[2]); FILE * b = fopen(p, "wb"); snprintf(p, sizeof p, "%s/%s.tsv", v[3], v[2]); FILE * t = fopen(p, "w"); if (!b || !t) return 1; fprintf(t, "name\ttype\tshape\toffset\tbytes\trotation_block\n"); size_t at = 0; static const char z[64];
    for (int i = 0; i < f.nt; ++i) { const q4t * q = &f.t[i]; if (!strncmp(q->name, "exps.", 5)) continue; const size_t pad = -at % 64; fwrite(z, 1, pad, b); at += pad; fprintf(t, "%s\t%s\t", q->name, q->type); for (int k = 0; k < q->nd; ++k) fprintf(t, "%s%lld", k ? "x" : "", (long long) q->d[k]); fprintf(t, "\t%zu\t%zu\t%d\n", at, q->n, q->rot); if (fwrite(q->p, 1, q->n, b) != q->n) return 1; at += q->n; } if (fclose(b) || fclose(t)) return 1; printf("%s: %.1f MB\n", v[2], at / 1e6); return 0; }
