/* q4pexp: the experts for blocks of words (reading long texts) on the NPU: choice and weights (sp_q4p_route), the experts themselves, which fetch their rows on their own (sp_q4p_exp16g), and adding up (sp_q4p_add). Programs and layouts: q4p_exp_abi.h */
#pragma once
#include <stddef.h>
#include "npu_g6.h"
#include "q4p_exp_abi.h"
typedef struct q4pexp q4pexp;
q4pexp * q4pexp_open(g6_dev * d, const char * dir, g6_buf * slots, char * err, size_t errn);
const q4p_plan * q4pexp_route(q4pexp * p, g6_buf * lg, int words);      /* scores f32 [words][256] -> which expert reads which words; NULL = error */
int q4pexp_sum(q4pexp * p, g6_buf * y, int words, unsigned flags);      /* Q4PA_ZERO before the first, Q4PA_FINALIZE behind the last call; waits for it */
enum { Q4PEXP_RING = 4 };
/* call k (k % Q4PEXP_RING has to be free): n blocks b[] of the plan with the slots slot[] of their experts, results added to y; q4pexp_wait(k) waits for both programs */
int q4pexp_start(q4pexp * p, long k, const q4p_plan * plan, const int * b, const int * slot, int n, unsigned long h256, g6_buf * xr, g6_buf * y, int words); int q4pexp_wait(q4pexp * p, long k, double * ms);
