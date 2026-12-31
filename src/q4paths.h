/* q4paths.h : where the small NPU programs lie (model/npu_ops): QWEN_OPS_DIR, else next to where the server runs. And what an older libnpu_g6 does not have. */
#ifndef Q4PATHS_H
#define Q4PATHS_H
#include <stdio.h>
#include <stdlib.h>
static inline const char * q4_ops(const char * name) {
    static _Thread_local char p[8][600]; static _Thread_local int k; k = (k + 1) & 7; const char * d = getenv("QWEN_OPS_DIR");
    snprintf(p[k], sizeof p[k], "%s%s%s", d && *d ? d : "model/npu_ops", *name ? "/" : "", name); return p[k];
}
#ifndef G6_HAS_ADDRESS   /* build.sh sets it when the runtime tells the TPU address of a buffer (needed for experts straight from the storage) */
static inline const char * q4_g6_error(void) { return "see the lines above"; }
#define g6_last_error q4_g6_error
#endif
#endif
