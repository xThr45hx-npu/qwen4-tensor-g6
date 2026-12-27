/* q4npu: the programs of ../qwen4_ref/PROGRAMS.md on the Tensor G6 NPU (libnpu_g6). One program per kind, one weight file per layer. For the first steps single kinds can run in software in the same buffers. */
#pragma once
/* split: folder with sp_a2s sp_p2s sp_a16s sp_r16s, attention in two programs for texts beyond 2,051 words (../NOTES.md); the layer files need their pieces, so they have exactly split_bytes; with prompts 8 MB for the second live block come behind them in memory */
#include "q4be.h"
typedef struct { const char * dir;            /* folder with sp_dn, sp_at, sp_ple, sp_hd (desc / p0 / p2 of each kind; ple and hd also their weights p1.bin) */
    const char * p1;                          /* folder with L00.p1 .. L39.p1: the weights of the layers */
    const char * loop; int first, last, head; /* loop: folder of the expert loop */
    int mtp; /* the drafter: L40.p1, sp_mtp, sp_hm, sp_hmm, sp_ho instead of sp_hd */ int prompts; /* also the programs for prompts: dir/sp_p16s, dir/sp_b16s on the same weights (files with addprompt.sh's pieces), and loop16 */ const char * loop16;
    int slots, power; q4be * soft; unsigned soft_kinds; const char * split; size_t split_bytes; } q4npu_opts;      /* soft_kinds: bit K_x = this kind runs in `soft` (opened with f16 = 1, slots 0; for K_EX the slots must be in software order) */
q4be * q4npu_open(const q4npu_opts * o, char * err, size_t errn);
int q4npu_crash(void);                        /* crash + watchdog counter of the NPU; -1 = not readable */
void q4npu_wake(q4be * b, int on);            /* 0: the NPU and the memory clock may rest between requests */
void q4npu_mem(const char * where);           /* with Q4_MEM=1: prints the free memory */
