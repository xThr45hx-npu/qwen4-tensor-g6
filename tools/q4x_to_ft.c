/* q4x_to_ft.c : Pure-C multi-threaded converter from Google-layout experts*.q4x (843,776 B/slot)
 * to FreeTPU experts_ft.q4x (794,624 B/slot = 194*4096 B O_DIRECT-aligned, -524 MB smaller!).
 * Preserves Q4EXPRT v1 header with updated slot=794624, order=2, and fresh ARMv8 CRC-32C checksums.
 * Optional --verify-dir compares generated Layer 0 e0..e13 + h256 byte-for-byte against reference!
 *
 * Usage:
 *   q4x_to_ft <in.q4x> <places.u32> <out_ft.q4x> [--threads N] [--scales opt.q4s]
 *   q4x_to_ft --verify <in.q4x> <places.u32> <ft_ex14_dir>
 */
#define _GNU_SOURCE
#include "../src/q4_ft_pack.h"
#include <arm_acle.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { Q4X_HEAD = 65536, Q4X_LAYERS = 41, Q4X_NX = 256 };

typedef struct {
    char     magic[8];
    uint32_t version, slot, layers, experts, order, pad[3];
    struct { uint32_t done, trained; uint8_t src[32]; } l[Q4X_LAYERS];
    uint32_t crc[Q4X_LAYERS][Q4X_NX];
} q4x_head;

static uint32_t crc32c_buf(const void *p, size_t n) {
    const uint64_t *q = (const uint64_t *)p;
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n / 8; ++i) c = __crc32cd(c, q[i]);
    return ~c;
}

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int pread_all(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t k = 0;
    while (k < n) {
        ssize_t r = pread(fd, p + k, n - k, off + (off_t)k);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        k += (size_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t k = 0;
    while (k < n) {
        ssize_t r = pwrite(fd, p + k, n - k, off + (off_t)k);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        k += (size_t)r;
    }
    return 0;
}

typedef struct {
    int fd_in, fd_out;
    uint32_t layers;
    uint32_t places[3072];
    q4x_head *hdr_out;
    _Atomic uint32_t next_idx;
    _Atomic int err;
} WorkCtx;

static void *worker(void *arg) {
    WorkCtx *w = (WorkCtx *)arg;
    uint8_t *in_buf   = (uint8_t *)malloc(Q4_ORIG_SLOT);
    uint8_t *out_buf  = (uint8_t *)malloc(Q4_FT_SLOT);
    uint8_t *scratch  = (uint8_t *)malloc(1024u * 2048u);
    if (!in_buf || !out_buf || !scratch) { atomic_store(&w->err, 1); return NULL; }

    const uint32_t total = w->layers * Q4X_NX;
    for (;;) {
        uint32_t idx = atomic_fetch_add(&w->next_idx, 1u);
        if (idx >= total || atomic_load(&w->err)) break;
        const uint32_t l = idx / Q4X_NX;
        const uint32_t e = idx % Q4X_NX;
        if (!w->hdr_out->l[l].done) continue;

        const off_t off_in  = (off_t)Q4X_HEAD + (off_t)idx * (off_t)Q4_ORIG_SLOT;
        const off_t off_out = (off_t)Q4X_HEAD + (off_t)idx * (off_t)Q4_FT_SLOT;
        if (pread_all(w->fd_in, in_buf, Q4_ORIG_SLOT, off_in) != 0) {
            fprintf(stderr, "read failed l=%u e=%u: %s\n", l, e, strerror(errno));
            atomic_store(&w->err, 1);
            break;
        }
        q4_ft_pack_slot(in_buf, w->places, NULL, out_buf, scratch);
        w->hdr_out->crc[l][e] = crc32c_buf(out_buf, Q4_FT_SLOT);
        if (pwrite_all(w->fd_out, out_buf, Q4_FT_SLOT, off_out) != 0) {
            fprintf(stderr, "write failed l=%u e=%u: %s\n", l, e, strerror(errno));
            atomic_store(&w->err, 1);
            break;
        }
    }
    free(in_buf); free(out_buf); free(scratch);
    return NULL;
}

static int run_verify(const char *q4x_p, const char *pl_p, const char *ref_dir) {
    uint32_t places[3072];
    FILE *fp = fopen(pl_p, "rb");
    if (!fp || fread(places, 4, 3072, fp) != 3072) { fprintf(stderr, "read %s\n", pl_p); return 1; }
    fclose(fp);

    uint8_t h256_gen[Q4_H256_BYTES], h256_ref[Q4_H256_BYTES];
    q4_ft_make_h256(h256_gen);
    char path[512];
    snprintf(path, sizeof path, "%s/h256.bin", ref_dir);
    FILE *fh = fopen(path, "rb");
    if (!fh || fread(h256_ref, 1, Q4_H256_BYTES, fh) != Q4_H256_BYTES) { fprintf(stderr, "read %s\n", path); return 1; }
    fclose(fh);
    if (memcmp(h256_gen, h256_ref, Q4_H256_BYTES) != 0) {
        fprintf(stderr, "FAIL: h256.bin mismatch!\n");
        return 1;
    }
    printf("h256.bin: EXACT 32,768-byte match!\n");

    int fd = open(q4x_p, O_RDONLY);
    if (fd < 0) { perror("open q4x"); return 1; }
    uint8_t *orig = (uint8_t *)malloc(Q4_ORIG_SLOT);
    uint8_t *gen  = (uint8_t *)malloc(Q4_FT_SLOT);
    uint8_t *ref  = (uint8_t *)malloc(Q4_FT_PAYLOAD);
    uint8_t *scr  = (uint8_t *)malloc(1024u * 2048u);

    double t0 = now_s();
    for (int i = 0; i < 14; ++i) {
        if (pread_all(fd, orig, Q4_ORIG_SLOT, (off_t)Q4X_HEAD + (off_t)i * Q4_ORIG_SLOT) != 0) return 1;
        q4_ft_pack_slot(orig, places, NULL, gen, scr);
        snprintf(path, sizeof path, "%s/e%d.bin", ref_dir, i);
        FILE *fe = fopen(path, "rb");
        if (!fe || fread(ref, 1, Q4_FT_PAYLOAD, fe) != Q4_FT_PAYLOAD) { fprintf(stderr, "read %s\n", path); return 1; }
        fclose(fe);
        if (memcmp(gen, ref, Q4_FT_PAYLOAD) != 0) {
            size_t bad = 0;
            while (bad < Q4_FT_PAYLOAD && gen[bad] == ref[bad]) ++bad;
            fprintf(stderr, "FAIL: e%d.bin first diff at byte %zu (gen=0x%02x ref=0x%02x)\n", i, bad, gen[bad], ref[bad]);
            return 1;
        }
    }
    double dt = now_s() - t0;
    printf("e0..e13.bin: ALL 14 EXACT 792,576-byte match! (%.2f ms/slot single-threaded)\n", dt * 1000.0 / 14.0);
    close(fd); free(orig); free(gen); free(ref); free(scr);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "--verify")) {
        return run_verify(argv[2], argv[3], argv[4]);
    }
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <in.q4x> <places.u32> <out_ft.q4x> [--threads N]\n", argv[0]);
        fprintf(stderr, "       %s --verify <in.q4x> <places.u32> <ft_ex14_dir>\n", argv[0]);
        return 1;
    }
    const char *in_p = argv[1], *pl_p = argv[2], *out_p = argv[3];
    int nthr = 6;
    for (int i = 4; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], "--threads")) nthr = atoi(argv[++i]);
    }
    if (nthr < 1) nthr = 1;
    if (nthr > 16) nthr = 16;

    WorkCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    FILE *fp = fopen(pl_p, "rb");
    if (!fp || fread(ctx.places, 4, 3072, fp) != 3072) { fprintf(stderr, "read %s failed\n", pl_p); return 1; }
    fclose(fp);

    ctx.fd_in = open(in_p, O_RDONLY | O_CLOEXEC);
    if (ctx.fd_in < 0) { perror(in_p); return 1; }

    q4x_head *hdr = (q4x_head *)calloc(1, Q4X_HEAD);
    if (pread_all(ctx.fd_in, hdr, sizeof *hdr, 0) != 0 ||
        memcmp(hdr->magic, "Q4EXPRT", 8) != 0 ||
        hdr->version != 1 || hdr->slot != Q4_ORIG_SLOT) {
        fprintf(stderr, "%s: invalid Q4EXPRT v1 header (slot=%u)\n", in_p, hdr->slot);
        return 1;
    }
    ctx.layers = hdr->layers;
    uint32_t orig_base = crc32c_buf(hdr->crc, sizeof hdr->crc);
    hdr->slot = Q4_FT_SLOT;
    hdr->order = 2; /* FreeTPU G6 layout */
    hdr->pad[0] = orig_base; /* lets q4x.c validate Q4SCALE files built for the source experts.q4x */
    memset(hdr->crc, 0, sizeof hdr->crc);
    ctx.hdr_out = hdr;

    ctx.fd_out = open(out_p, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (ctx.fd_out < 0) { perror(out_p); return 1; }
    /* Pre-size header */
    if (pwrite_all(ctx.fd_out, hdr, Q4X_HEAD, 0) != 0) { perror("write hdr"); return 1; }

    double t0 = now_s();
    pthread_t th[16];
    for (int i = 0; i < nthr; ++i) pthread_create(&th[i], NULL, worker, &ctx);
    for (int i = 0; i < nthr; ++i) pthread_join(th[i], NULL);
    if (atomic_load(&ctx.err)) { fprintf(stderr, "Conversion failed!\n"); return 1; }

    /* Write final header with all CRC-32C checksums */
    if (pwrite_all(ctx.fd_out, hdr, Q4X_HEAD, 0) != 0) { perror("write final hdr"); return 1; }
    fsync(ctx.fd_out);
    close(ctx.fd_out);
    close(ctx.fd_in);
    double dt = now_s() - t0;
    printf("Converted %u layers x %u experts (%u slots) -> %s in %.2f s (%.2f ms/slot, %d threads)!\n",
           ctx.layers, Q4X_NX, ctx.layers * Q4X_NX, out_p, dt, dt * 1000.0 / (ctx.layers * Q4X_NX), nthr);
    free(hdr);
    return 0;
}
