// group.h: settings of sp_group (kernels/pools/ops_group.c). Input 0 = one big buffer that begins with grp_head and holds the settings of the calls, the lists, the rows and the masks (offsets in bytes); input 1 = the store of the attention cache; output = scales of the live block; weights = those of the attention layer, live block inside.
#pragma once
enum { GRP_RING = 16 };
struct grp_head { unsigned next, pad[15]; unsigned at[GRP_RING]; };      // at the start of input 0. Call number i uses the block at at[i % GRP_RING]; the program counts `next` itself, the host only writes at[], so calls can wait in line
struct grp_copy { unsigned from, to, n, pad; };                            // n bytes, a multiple of 16; both ends in input 0, on 16 bytes
struct grp_row { unsigned n, at, ncell, cell[4], none; };                  // open cells of a mask row: 4 for each of the n places in the list u16 [n] at `at`, and ncell single ones; none = 1: nothing is open, cell 0 gets -1000
struct grp { unsigned magic[4];
  unsigned ncopy, copy;                                                    // list of copies
  unsigned npool, pool, code, scale, cells, key[2], val[2];                // list of { u16 place, u16 pool }, places rising; pools of 2,048 B from `code` on, scales f32 [16] from `scale` on in input 1; cells of the live block; its four parts in the weights. Output: key scales f32 [2][cells], then value scales
  unsigned nrow, row, mask, width;                                         // rows to open: list of grp_row, mask f32 [nrow][width] in input 0
  unsigned close, wipe; unsigned done; };                                  // close: offset of an earlier block whose rows are closed again (all cells back to -30000), 0 = none. wipe = 1: nobody knows what is in this mask (first use, or something else wrote there), close every cell first
