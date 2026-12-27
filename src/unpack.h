/* the experts back out of the NPU's order (inverse of ../qwen4_ref/ex/expack.c), into the order of the software programs (q4sw_expert). Lets the exact chain run from the expert file, without the export files. */
#pragma once
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
static void unmat2(const uint8_t * s, uint8_t * dst, int N, int K) { const int n = N / 16, rb = K / 4; for (int g = 0; g < n / 32; ++g) for (int k = 0; k < K / 32; ++k) for (int t = 0; t < 16; ++t) { uint8_t * d = dst + (size_t) (t * n + g * 32) * (size_t) rb + k * 8; for (int cp = 0; cp < 16; ++cp) { const int by = cp >> 1, sh = (cp & 1) * 4; for (int r = 0; r < 32; r += 2) { const uint8_t v = *s++; uint8_t * a = &d[(size_t) r * (size_t) rb + (size_t) by], * b = &d[(size_t) (r + 1) * (size_t) rb + (size_t) by]; *a = (uint8_t) ((sh ? *a : 0) | (v & 15) << sh); *b = (uint8_t) ((sh ? *b : 0) | (v >> 4) << sh); } } } }
static void q4_unpack(const uint8_t * slot, const uint32_t * places, uint8_t * out) { /* out: 524,288 B gate + up, 262,144 B down, 1,024 + 2,048 fp16 scales */ unmat2(slot, out, 1024, 2048); unmat2(slot + 557056, out + 524288, 2048, 512); uint16_t * s = (uint16_t *) (out + 786432); for (int i = 0; i < 3072; ++i) { float f; memcpy(&f, slot + places[i], 4); __fp16 h = (__fp16) f; memcpy(s + i, &h, 2); } }
