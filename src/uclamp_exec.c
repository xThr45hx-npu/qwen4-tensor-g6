// uclamp_exec <util_min 0..1024> cmd [args] — set uclamp.min on this task (inherited by every thread it creates), then exec. Needs root
// (CAP_SYS_NICE); without it the clamp is skipped and the command still runs. Used by the :8100 LFM launcher (2026-12-10).
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
struct sa { uint32_t size, policy; uint64_t flags; int32_t nice; uint32_t prio; uint64_t rt, dl, per; uint32_t umin, umax; };
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s util_min cmd [args]\n", argv[0]); return 2; }
  struct sa a = { .size = sizeof a, .flags = 0x10 | 0x20 /* KEEP_PARAMS | UTIL_CLAMP_MIN */, .umin = (uint32_t) atoi(argv[1]) };
  if (syscall(__NR_sched_setattr, 0, &a, 0)) fprintf(stderr, "[uclamp_exec] sched_setattr: %s\n", strerror(errno));
  else fprintf(stderr, "[uclamp_exec] uclamp.min %u\n", a.umin);
  execvp(argv[2], argv + 2); fprintf(stderr, "[uclamp_exec] exec: %s\n", strerror(errno)); return 127;
}
