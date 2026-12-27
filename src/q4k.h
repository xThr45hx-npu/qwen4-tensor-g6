/* q4k: kernels of the software programs: matrices as they lie in the export files (4 / 2 bit codes, bf16, f32) times one vector of f32. The input is taken as 21-bit whole numbers (three signed 7-bit digits), the sums are exact, so the result is as good as f32. Several threads */
#pragma once
#include <stddef.h>
#include <stdint.h>
void q4k_threads(int n);                                         /* once, before the first use (default 4) */
void q4k_par(void (*fn)(void * a, int i), void * a, int n);      /* fn(a, 0 .. n - 1), spread over the threads */
void q4k_u4(const void * q, const uint16_t * s16, const float * x, float * y, int rows, int cols);      /* (code - 8) * scale (fp16); cols a multiple of 32 */
void q4k_u2(const void * q, const uint16_t * s16, const float * x, float * y, int rows, int cols);      /* (code - 2) * scale (fp16); cols a multiple of 64 */
void q4k_bf(const void * w, const float * x, float * y, int rows, int cols);      /* bf16 weights; cols a multiple of 16 */
void q4k_f32(const void * w, const float * x, float * y, int rows, int cols);
void q4k_had(float * x, int n, int block);                       /* x := x H / sqrt(block), block by block */
void q4k_silu(float * x, int n); void q4k_sig(float * x, int n);
float q4k_dot(const float * a, const float * b, int n); double q4k_sum2(const float * a, int n);
