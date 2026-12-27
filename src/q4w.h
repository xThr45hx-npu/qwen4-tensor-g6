/* q4w: weight files of the export (../qwen4/w1: one .bin + .tsv per layer, README.txt there), mapped read only */
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct { char name[40]; char type[8]; int nd; int64_t d[4]; size_t off, n; int rot; const void * p; } q4t;
typedef struct { q4t * t; int nt; uint8_t * map; size_t len; int fd; char path[256]; } q4wf;
int q4w_open(q4wf * f, const char * dir, const char * part, char * err, size_t errn);      /* part = L00 .. L39, head, embed; checks sizes and types */
void q4w_close(q4wf * f);
const q4t * q4w_get(const q4wf * f, const char * name);      /* NULL if absent */
const void * q4w_need(const q4wf * f, const char * name, const char * type, int64_t n);      /* n = number of values; stops the program if it does not fit */
