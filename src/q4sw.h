/* q4sw: the programs of PROGRAMS.md in exact math on the CPU, from the export files */
#pragma once
#include "q4be.h"
#include "q4w.h"
typedef struct { const char * dir; int first, last; int kv4, f16, mtp; } q4sw_opts;      /* layers first .. last are opened; kv4: attention reads the 4-bit cache (as the NPU), else the exact keys and values; f16: DeltaNet state in fp16 (as the NPU); mtp: the drafter too (L40) */
q4be * q4sw_open(const q4sw_opts * o, int slots, char * err, size_t errn);
const q4wf * q4sw_file(q4be * b, int l);                                       /* l = NL: head, NL + 1: the drafter's layer */
void q4sw_expert(const q4wf * f, int e, char * dst);                           /* one expert from the export file into a slot (the software's own order: 792,576 bytes) */
void q4sw_logits(q4be * b, const float * h, float * y);                        /* all scores with the exact 4-bit rows; h = output 0 of the head program */
extern int q4sw_acc;                                                        /* tests: 16 = the second attention program adds up in 16 bit, cell after cell */
