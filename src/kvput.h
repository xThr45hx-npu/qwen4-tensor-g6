// kvput.h: settings of sp_kvput (kernels/pools/ops_kvput.c), at the start of input 0. Offsets in bytes: kn, vn in input 1, code, scale, hole in the output.
#pragma once
enum { KVP_PIECES = 80, KVP_SCRATCH = 4096 };
struct kvput { unsigned magic[4]; unsigned first, n, code, scale, hole;    // n words from position first on; pools of 4 words: codes [pool][2048], scales f32 [pool][16] = 4 x (key 0, value 0, key 1, value 1), one byte a word that is set to 0
  unsigned kn[KVP_PIECES], vn[KVP_PIECES];                                 // the words lie in pieces of 16: keys and values f32 [16][2 heads][256]
  unsigned done; };                                                        // scratch: input 0 from KVP_SCRATCH on, 48 KB
