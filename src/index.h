// index.h: settings of sp_index (kernels/pools/ops_index.c), at the start of input 0. Offsets in bytes; tab, gq, gk, carry in input 0, q_from, k_from in input 1, cs_to, q_to, key_to in the output.
#pragma once
enum { IDX_D = 128, IDX_HEADS = 4, IDX_HI = 256, IDX_LO = 512, IDX_W16 = 1, IDX_W2 = 2, IDX_CHUNK = 16384, IDX_W16_BYTES = 2162688, IDX_W2_BYTES = 2228224 };
struct index { unsigned magic[4]; unsigned tab, gq, gk, carry;            // positions table as in kernels/prep; gains of the query and key norm f32 [128]; raw keys of the words of the unfinished pool f32 [3][128]
  unsigned pos, ncs, cs_to;                                               // cos, sin f32 [ncs][64] for the words from position pos on
  unsigned nq, q_from, q_to, per_call, call_bytes;                        // queries f32 [nq][4][128] -> normalized and turned, per_call words in every call_bytes
  unsigned first, nk, k_from, layout, key_to;                             // raw keys f32 [nk][128] of the words from position first on -> every finished pool of 4 words: mean, norm, turned, int8, into the weights of the scoring program (IDX_W16: 16 words a call, IDX_W2: 2)
  unsigned done; float scratch[256]; };
