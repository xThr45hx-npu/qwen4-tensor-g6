/* q4pack <export dir | dir with L??.x2> <expert file> <order: sw | npu> <first layer> <last layer> [replace] [trained] : puts the experts of these layers ready made into the file (made if absent). A layer whose export file is already in it (same sha256) is skipped.
 * The export file is checked against its sha256 first; every written piece is read back from storage (O_DIRECT) and compared by checksum. */
#define _GNU_SOURCE
#include "q4sw.h"
#include "q4x.h"
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#ifdef HAVE_EXPACK
void expack(uint8_t * slot, const uint8_t * tmpl, const uint32_t * places, const uint8_t * gu, const uint16_t * gus, const uint8_t * dn, const uint16_t * dns);      /* ../qwen4_ref/ex/expack.c; Q4_EXDIR holds exp_template.bin, exp_scale_places.u32, exp_scale_places16.u32 */
void expack16(uint8_t * slot, const uint32_t * places16, const uint16_t * gus);      /* the second order of the gate + up scales, for the prompt loop */
static uint8_t tmpl[SLOT]; static uint32_t places[3072], places16[1024]; static int part(const char * d, const char * n, void * p, size_t k) { char q[400]; snprintf(q, sizeof q, "%s/%s", d, n); FILE * f = fopen(q, "rb"); const size_t r = f ? fread(p, 1, k, f) : 0; if (f) fclose(f); if (r != k) fprintf(stderr, "cannot read %s\n", q); return r != k; }
#endif
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static const uint32_t K[64] = { 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
static void block(uint32x4_t h[2], const uint8_t * p) { uint32x4_t m[4], a = h[0], b = h[1]; for (int i = 0; i < 4; ++i) m[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i))); for (int i = 0; i < 16; ++i) { const uint32x4_t w = vaddq_u32(m[i & 3], vld1q_u32(K + 4 * i)); if (i < 12) m[i & 3] = vsha256su1q_u32(vsha256su0q_u32(m[i & 3], m[(i + 1) & 3]), m[(i + 2) & 3], m[(i + 3) & 3]); const uint32x4_t t = a; a = vsha256hq_u32(a, b, w); b = vsha256h2q_u32(b, t, w); } h[0] = vaddq_u32(h[0], a); h[1] = vaddq_u32(h[1], b); }
static void sha256(const uint8_t * p, size_t n, uint8_t out[32]) { static const uint32_t I[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 }; uint32x4_t h[2] = { vld1q_u32(I), vld1q_u32(I + 4) }; size_t i = 0; for (; i + 64 <= n; i += 64) block(h, p + i); uint8_t t[128] = { 0 }; const size_t r = n - i; memcpy(t, p + i, r); t[r] = 0x80; const size_t e = r < 56 ? 64 : 128; for (int k = 0; k < 8; ++k) t[e - 1 - (size_t) k] = (uint8_t) ((uint64_t) n * 8 >> 8 * k); block(h, t); if (e == 128) block(h, t + 64); vst1q_u8(out, vrev32q_u8(vreinterpretq_u8_u32(h[0]))); vst1q_u8(out + 16, vrev32q_u8(vreinterpretq_u8_u32(h[1]))); }
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); return 1; } while (0)
int main(int c, char ** v) { if (c < 6) DIE("q4pack <export dir> <expert file> <sw | npu> <first> <last> [replace]"); const int npu = !strcmp(v[3], "npu"), a = atoi(v[4]), b = atoi(v[5]), rep = c > 6 && !strcmp(v[6], "replace"), trn = c > 6 && !strcmp(v[c - 1], "trained"); if (a < 0 || b >= Q4X_LAYERS || a > b || (!npu && strcmp(v[3], "sw"))) DIE("layers 0 .. %d, order sw or npu", Q4X_LAYERS - 1);
#ifdef HAVE_EXPACK
    const char * xd = getenv("Q4_EXDIR") ? getenv("Q4_EXDIR") : "../qwen4_ref/ex"; if (npu && (part(xd, "exp_template.bin", tmpl, SLOT) || part(xd, "exp_scale_places.u32", places, sizeof places) || part(xd, "exp_scale_places16.u32", places16, sizeof places16))) return 1;
#else
    if (npu) DIE("built without the packer of the NPU programs");
#endif
    q4x_head * h; char * buf; if (posix_memalign((void **) &h, 4096, Q4X_HEAD) || posix_memalign((void **) &buf, 4096, (size_t) SLOT * 16)) DIE("no memory"); memset(h, 0, Q4X_HEAD); const int f = open(v[2], O_RDWR | O_CREAT | O_CLOEXEC, 0644); if (f < 0) DIE("%s: %s", v[2], strerror(errno)); const ssize_t r = pread(f, h, Q4X_HEAD, 0);
    if (r == 0) { memcpy(h->magic, "Q4EXPRT", 8); h->version = 1; h->slot = SLOT; h->layers = Q4X_LAYERS; h->experts = NX; h->order = (uint32_t) npu; } else if (r != Q4X_HEAD || memcmp(h->magic, "Q4EXPRT", 8) || h->version != 1 || h->slot != SLOT || h->order != (uint32_t) npu) DIE("%s: another kind of file", v[2]);
    for (int l = a; l <= b; ++l) { char p[16], err[300], q[400]; snprintf(p, sizeof p, "L%02d", l); q4wf w; int x2 = 0; snprintf(q, sizeof q, "%s/%s.x2", v[1], p); struct stat xs; if (!stat(q, &xs)) { /* only the experts of a layer: "Q4E2LAY1", layer, 256, channel, 0, order of the hidden values, then the four arrays */ x2 = 1; memset(&w, 0, sizeof w); w.fd = open(q, O_RDONLY | O_CLOEXEC); w.len = (size_t) xs.st_size; if (w.fd < 0 || w.len != 203161624 || (w.map = mmap(NULL, w.len, PROT_READ, MAP_SHARED, w.fd, 0)) == MAP_FAILED || memcmp(w.map, "Q4E2LAY1", 8) || *(uint32_t *) (w.map + 8) != (uint32_t) l) DIE("%s: no expert file of layer %d", q, l); } else if (q4w_open(&w, v[1], p, err, sizeof err)) DIE("%s", err);
        const uint8_t * GU = x2 ? w.map + 262168 : q4w_need(&w, "exps.gateup.q", "u2", (int64_t) NX * 1024 * D), * DN = x2 ? w.map + 135004184 : q4w_need(&w, "exps.down.q", "u2", (int64_t) NX * D * 512), * GS = x2 ? w.map + 134479896 : q4w_need(&w, "exps.gateup.s", "f16", (int64_t) NX * 1024), * DS = x2 ? w.map + 202113048 : q4w_need(&w, "exps.down.s", "f16", (int64_t) NX * D);
        const double t0 = now(); uint8_t s[32]; madvise(w.map, w.len, MADV_SEQUENTIAL); sha256(w.map, w.len, s); char hex[65]; for (int i = 0; i < 32; ++i) sprintf(hex + 2 * i, "%02x", s[i]); snprintf(q, sizeof q, x2 ? "%s/READY.txt" : "%s/%s.sha256", v[1], p); FILE * g = fopen(q, "r"); char ln[300] = ""; int fit = 0; while (g && fgets(ln, sizeof ln, g)) fit |= strstr(ln, hex) != NULL && (!x2 || !strncmp(ln, p, 3)); if (!fit) DIE("%s: the checksum does not fit", p); fclose(g);
        if (h->l[l].done && !memcmp(h->l[l].src, s, 32)) { printf("layer %d: already there\n", l); q4w_close(&w); continue; } if (h->l[l].done && !rep) DIE("layer %d is there from another export file; 'replace' overwrites it", l);
        struct statvfs vs; const off_t at = Q4X_HEAD + (off_t) l * NX * SLOT; if (fstatvfs(f, &vs) || (double) vs.f_bavail * vs.f_frsize < (getenv("MIN_FREE_GB") ? atof(getenv("MIN_FREE_GB")) : 12) * 1e9 + (double) NX * SLOT) DIE("too little storage would stay free, stopped before layer %d", l); h->l[l].done = 0; if (pwrite(f, h, Q4X_HEAD, 0) != Q4X_HEAD) DIE("write: %s", strerror(errno));
        const double t1 = now(); for (int e = 0; e < NX; e += 16) { memset(buf, 0, (size_t) SLOT * 16); for (int i = 0; i < 16; ++i) { char * d = buf + (size_t) i * SLOT;
#ifdef HAVE_EXPACK
                if (npu) { expack((uint8_t *) d, tmpl, places, GU + (size_t) (e + i) * 524288, (const uint16_t *) (GS + (size_t) (e + i) * 2048), DN + (size_t) (e + i) * 262144, (const uint16_t *) (DS + (size_t) (e + i) * 4096)); expack16((uint8_t *) d, places16, (const uint16_t *) (GS + (size_t) (e + i) * 2048)); } else
#endif
                { memcpy(d, GU + (size_t) (e + i) * 524288, 524288); memcpy(d + 524288, DN + (size_t) (e + i) * 262144, 262144); memcpy(d + 786432, GS + (size_t) (e + i) * 2048, 2048); memcpy(d + 788480, DS + (size_t) (e + i) * 4096, 4096); } h->crc[l][e + i] = q4x_crc(d, SLOT); } size_t k = 0; while (k < (size_t) SLOT * 16) { const ssize_t n = pwrite(f, buf + k, (size_t) SLOT * 16 - k, at + (off_t) e * SLOT + (off_t) k); if (n <= 0) DIE("write: %s", strerror(errno)); k += (size_t) n; } }
        if (fdatasync(f)) DIE("sync: %s", strerror(errno)); const double t2 = now(); const int o = open(v[2], O_RDONLY | O_DIRECT | O_CLOEXEC); if (o < 0) DIE("O_DIRECT: %s", strerror(errno)); for (int e = 0; e < NX; e += 16) { if (pread(o, buf, (size_t) SLOT * 16, at + (off_t) e * SLOT) != (ssize_t) SLOT * 16) DIE("reading back: %s", strerror(errno)); for (int i = 0; i < 16; ++i) if (q4x_crc(buf + (size_t) i * SLOT, SLOT) != h->crc[l][e + i]) DIE("layer %d expert %d: reads back wrong", l, e + i); } close(o);
        snprintf(q, sizeof q, "%s/TRAINED.txt", v[1]); g = fopen(q, "r"); int tr = trn; while (g && fgets(ln, sizeof ln, g)) tr |= !strncmp(ln, p, 3); if (g) fclose(g); h->l[l].trained = (uint32_t) tr; memcpy(h->l[l].src, s, 32); h->l[l].done = 1; if (pwrite(f, h, Q4X_HEAD, 0) != Q4X_HEAD || fdatasync(f)) DIE("write: %s", strerror(errno)); q4w_close(&w); printf("layer %d: packed (%s), sha256 %.0f ms, packing and writing %.0f ms, read back %.0f ms\n", l, tr ? "trained" : "rounded", t1 - t0, t2 - t1, now() - t2); fflush(stdout); }
    close(f); return 0; }
