// front.h: settings of sp_front (kernels/pools/ops_front.c). Input 0 = the one big buffer of the rows (its word 1 = offset of front_head), input 1 = packed rows of the word table and records of the n-gram table, output = history of the n-gram block. Offsets in bytes, in input 0 unless it says otherwise.
#pragma once
enum { FRONT_D = 2048, FRONT_RING = 16, FRONT_ZEROS = 8, FRONT_ROWS = 16, FRONT_EMB = 2056, FRONT_REC = 130 };
struct front_head { unsigned next, pad[15]; unsigned at[FRONT_RING]; };     // call number i uses the block at at[i % FRONT_RING]; the program counts itself, so calls can wait in line
struct front { unsigned magic[4];                                           // done in this order:
  unsigned ncopy, copy;                                                    // list of { from, to, bytes, 0 }, a multiple of 4 bytes each
  unsigned hist_from, hist_n;                                              // hist_n bytes inside the output from hist_from to its beginning
  unsigned nadd, a[FRONT_ROWS], b[FRONT_ROWS], sum[FRONT_ROWS];            // rows f32 [2048]: sum = a + b
  unsigned nemb, emb, streams, step, emb_to[FRONT_ROWS];                   // rows of the word table from emb on in input 1, FRONT_EMB bytes each: fp16 scale, 6 spare bytes, int8 [2048] -> f32, `streams` times one behind the other; step > 0: row i goes to emb_to[0] + i * step, else to emb_to[i]
  unsigned nng, ng, ngflags, ng_to[FRONT_ROWS];                            // words from ng on in input 1, 16 records of FRONT_REC bytes each: 128 values of 4 bits, fp16 scale -> f32 [2048]; flags: 1 = values lie half a step higher, 2 = turned back with a 128-point Hadamard
  unsigned nzero, zero[FRONT_ZEROS], zero_n[FRONT_ZEROS];                  // bytes set to 0
  unsigned done; };
