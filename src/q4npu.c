/* q4npu.c: see q4npu.h. Run as root in the cpuset /top-app, environment G6_TRANSPORT=direct G6_MPS=6 G6_WL_MEM=6 (test/npu.sh) */
#include "q4paths.h"
#include "q4npu.h"
#include "npu_g6.h"
#include "q4ctx.h"
#include "at_chain_abi.h"
#include "q4_ft_pack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
void q4sw_ex(const char * slots, char * X, char * Y);
static double asked;
/* places of the bound programs: 0 .. 39 layers, 40 the drafter's layer, then the single ones */
enum { I_HD = NL + 1, I_PLE, I_MF, I_HM, I_HMM, I_HO, N_IX }; static int ix(int kind, int l) { switch (kind) { case K_HD: return I_HD; case K_PLE: return I_PLE; case K_MF: return I_MF; case K_HM: return l == NL ? I_HM : I_HMM; case K_HO: return I_HO; default: return l; } }
enum { BIGB = 8 << 20 };      /* the live block for prompts, behind the layer file */
typedef struct { g6_dev * d; g6_prog * p[K_N]; void * g[N_IX], * g16[NL + 1], * ga[5][NL + 1], * gchain[NL + 1], * gchain64[NL + 1], * gdnex[NL], * gdnex3[10], * loop, * loop16, * gpick, * gkvadd, * gprep, * g8[NL], * g8x[7]; const char * w8; g6_buf * w[N_IX], * wgrp[10], * op_w; q4npu_opts o; double soft_ms; } ctx;      /* [l][1]: the n-gram block of layer 1 */
static void * n_p1_host(q4be * b, int l) { ctx * c = b->ctx; return (l >= 0 && l < N_IX && c->w[l]) ? c->w[l]->host : NULL; }
#define G(b) ((g6_buf *) (b)->h)
static void * n_w_buf(q4be * b, int l) { ctx * c = b->ctx; return l >= 0 && l < N_IX ? c->w[l] : NULL; }
static void * n_wk_buf(q4be * b, int l) { static g6_buf * v[N_IX]; ctx * c = b->ctx; if (l < 0 || l >= N_IX || !c->w[l] || c->w[l]->size < (size_t) ATC_P1_TOTAL) return NULL; if (!v[l]) v[l] = g6_view(c->d, c->w[l], ATC_WK0_OFF, 2 * 2228224); return v[l]; }
static void cvac(q4be * b, const void * p, size_t n) { (void) b; for (uintptr_t a = (uintptr_t) p & ~63ul; a < (uintptr_t) p + n; a += 64) __asm__ volatile("dc cvac, %0" : : "r"(a)); __asm__ volatile("dsb ish"); }
static void civac(q4be * b, const void * p, size_t n) { (void) b; __asm__ volatile("dsb ish"); for (uintptr_t a = (uintptr_t) p & ~63ul; a < (uintptr_t) p + n; a += 64) __asm__ volatile("dc civac, %0" : : "r"(a)); __asm__ volatile("dsb ish"); }
static q4buf * wrap(g6_buf * g) { if (!g) return NULL; q4buf * x = calloc(1, sizeof *x); x->host = g->host; x->size = g->size; x->h = g; return x; }
static q4buf * n_alloc(q4be * b, size_t n) { ctx * c = b->ctx; g6_buf * g = g6_alloc(c->d, (n + 4095) & ~(size_t) 4095); if (!g) return NULL; memset(g->host, 0, g->size); if (g6_flush(g)) return NULL; asked += (double) g->size; return wrap(g); }
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <errno.h>
/* The experts' memory, for the storage (O_DIRECT) and the TPU at once, so that the CPU copies nothing. */
#include <linux/memfd.h>
#include <sys/syscall.h>
/* One memfd in pieces of 64 MB (the kernel's normal limit for one udmabuf). The TPU's programs count from ONE start address, so the pieces must lie back to back for the TPU: its
   addresses are given out from the top down, so the last piece is mapped first. The first tries fill the gaps between older blocks (the same memory under a new handle, the library maps one handle only once: costs addresses only). */
#ifdef G6_HAS_ADDRESS
static q4buf * direct_alloc(q4be * b, size_t n) { ctx * c = b->ctx; const size_t Z = 2u << 20, P = 64u << 20; n = (n + P - 1) & ~(P - 1); const int np = (int) (n / P); const double t0 = g6_now_ms(); const int m = (int) syscall(SYS_memfd_create, "experts", MFD_CLOEXEC | MFD_ALLOW_SEALING); if (m < 0 || ftruncate(m, (off_t) n) || fcntl(m, F_ADD_SEALS, F_SEAL_SHRINK)) { perror("[direct] memfd"); if (m >= 0) close(m); return NULL; }
    char * at = mmap(NULL, n + Z, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); char * h = mmap((char *) (((uintptr_t) at + Z - 1) & ~(Z - 1)), n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, m, 0); if (at == MAP_FAILED || h == MAP_FAILED) { perror("[direct] memfd map"); close(m); return NULL; }
    /* ordinary pages on purpose. RAN 2026-12-29: where large ones were asked for (MADV_COLLAPSE), the TPU read other data than the CPU sees, and gave wrong answers without an error */
    memset(h, 0, n); civac(b, h, n);
    const int u = open("/dev/udmabuf", O_RDWR | O_CLOEXEC); static g6_buf * got[400]; int ngot = 0; /* on a failure everything goes back, else the way through the CPU would need the memory twice */
    #define GIVE_BACK do { while (ngot) { g6_buf * z_ = got[--ngot]; g6_buf_free(z_); } munmap(at, n + Z); close(m); if (u >= 0) close(u); return NULL; } while (0)
    if (u < 0) { perror("[direct] /dev/udmabuf"); GIVE_BACK; } unsigned long long last = 0; g6_buf * g = NULL; int tries = 0, i = np;
    #define PIECE(k) ({ struct udmabuf_create q = { (uint32_t) m, UDMABUF_FLAGS_CLOEXEC, (uint64_t) (k) * P, P }; const int f = ioctl(u, UDMABUF_CREATE, &q); if (f < 0) { fprintf(stderr, "[direct] udmabuf: %s\n", strerror(errno)); GIVE_BACK; } g6_buf * z_ = g6_import_fd(c->d, f, P, 0); if (!z_) { close(f); GIVE_BACK; } got[ngot++] = z_; z_; })
    /* i: the piece to map next. If the block above cannot be continued (something else lies there) or would not start on a 4 GB line (RAN 2026-12-29: a block across a line, and one that reached 0x..fb000000, both gave wrong answers with the right experts in memory; from a line on, as the block from the system's heap lies, all is right), what is mapped so far stays as a filler and the search goes on below */
    while (i > 0 && tries < 400) { ++tries; const int top = i == np; g = PIECE(i - 1); if (!top && g->va + P != last) { i = np; last = 0; continue; } if (top && ((g->va + P - n) & 0xffffffffull)) continue; last = g->va; --i; }
    if (i) { fprintf(stderr, "[direct] no room of %zu MB in one piece for the TPU after %d tries\n", n >> 20, tries); GIVE_BACK; }
    close(u); g->host = h; g->size = n; asked += (double) n; fprintf(stderr, "[direct] %zu MB for experts in %d pieces, back to back from 0x%llx (%d mapped to find the room), %.1f s\n", n >> 20, np, last, tries, (g6_now_ms() - t0) / 1e3); return wrap(g); }
#else
static q4buf * direct_alloc(q4be * b, size_t n) { (void) b; (void) n; fprintf(stderr, "[direct] this libnpu_g6 does not tell the TPU address of a buffer: missing experts go through the CPU\n"); return NULL; }
#endif
static q4buf * n_view(q4be * b, q4buf * p, size_t o, size_t n) { ctx * c = b->ctx; return wrap(g6_view(c->d, G(p), o, n)); }
static void n_release(q4be * b, q4buf * x) { (void) b; free(x); }
static int is_soft(const ctx * c, int k) { return c->o.soft_kinds >> k & 1; }
/* Q4_GAPS=<file>: every call with its times (ms): submitted (host clock), done (driver), firmware, work: test/gaps.py finds the gaps in which the NPU has nothing to do */
typedef struct { void * r; int kind, l, words; double at, t[3]; } gap; static gap * GP; static int gn, gmost = 400000; static double gnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void gap_end(void) { FILE * f = fopen(getenv("Q4_GAPS"), "w"); for (int i = 0; f && i < gn; ++i) fprintf(f, "%d %d %d %.4f %.4f %.4f %.4f\n", GP[i].kind, GP[i].l, GP[i].words, GP[i].at, GP[i].t[0], GP[i].t[1], GP[i].t[2]); if (f) fclose(f); }
static void gap_in(void * r, int kind, int l, int words) { if (!GP || !r || gn >= gmost) return; GP[gn++] = (gap) { r, kind, l, words, gnow(), { -1, -1, -1 } }; }
static void gap_out(const void * r, const double * t) { if (!GP) return; for (int i = gn - 1; i >= 0 && i > gn - 5000; --i) if (GP[i].r == r) { memcpy(GP[i].t, t, sizeof GP[i].t); GP[i].r = NULL; return; } }
static void * n_submit(q4be * b, int kind, int l, q4buf ** in, int ni, q4buf ** out, int no, int words) { ctx * c = b->ctx; if (is_soft(c, kind)) { for (int i = 0; i < ni; ++i) civac(b, in[i]->host, in[i]->size); double ms = 0; if (kind == K_EX) q4sw_ex(b->slots->host, in[0]->host, out[0]->host); else { void * r = c->o.soft->submit(c->o.soft, kind, l, in, ni, out, no, words); if (!r) return NULL; c->o.soft->wait(c->o.soft, r, &ms); } for (int i = 0; i < no; ++i) civac(b, out[i]->host, out[i]->size); c->soft_ms = ms; return &c->soft_ms; }
    g6_buf * gi[16], * go[16]; for (int i = 0; i < ni; ++i) gi[i] = G(in[i]); for (int i = 0; i < no; ++i) go[i] = G(out[i]); void * g = kind == K_8DN || kind == K_8AT ? c->g8[l] : kind >= K_8PLE && kind <= K_8PICK ? c->g8x[kind - K_8PLE] : kind == K_DNEX3 ? c->gdnex3[l] : kind == K_PICK ? c->gpick : kind == K_KVADD ? c->gkvadd : kind == K_PREP ? c->gprep : kind == K_DNEX ? c->gdnex[l] : kind == K_ATCHAIN64 ? c->gchain64[l] : kind == K_ATCHAIN ? c->gchain[l] : kind >= K_APRE && kind <= K_APOST16S ? c->ga[kind - K_APRE][l] : kind == K_EX ? c->loop : kind == K_EX16 ? c->loop16 : kind == K_DN16 || kind == K_AT16 ? c->g16[l] : c->g[ix(kind, l)]; void * r = g ? g6_submit(c->d, g, gi, ni, go, no) : NULL; gap_in(r, kind, l, words); return r; }
static int n_wait(q4be * b, void * r, double * ms) { ctx * c = b->ctx; if (r == &c->soft_ms) return 0; double t[3] = { 0 }; const void * key = r; const int e = g6_wait_timing(r, t); gap_out(key, t); if (ms) *ms += t[2]; return e; }
static void n_places(q4be * b, int l, int big, const int * pl, const uint8_t * const * pool, int n) { ctx * c = b->ctx; if (is_soft(c, K_AT) || is_soft(c, K_APOST)) c->o.soft->places(c->o.soft, l, big, pl, pool, n); if (c->w[l]) q4c_place((uint8_t *) c->w[l]->host + (big ? c->o.split_bytes : 0), big, pl, pool, n); }
int q4npu_crash(void) { int s = 0; static const char * F[2] = { "firmware_crash_count", "watchdog_timeout_count" }; for (int i = 0; i < 2; ++i) { char p[120]; snprintf(p, sizeof p, "/sys/class/edgetpu/santafe/device/%s", F[i]); FILE * f = fopen(p, "r"); int v; if (!f || fscanf(f, "%d", &v) != 1) { if (f) fclose(f); return -1; } fclose(f); s += v; } return s; }
/* Q4_MEM=1: free memory of the phone after every step of the start, against what we have asked for ourselves; the rest is what the driver takes (working memory of every bound program) */
static void mem(const char * w) { static double last; if (!getenv("Q4_MEM")) return; FILE * f = fopen("/proc/meminfo", "r"); char l[128]; double a = 0; while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %lf", &a) == 1) break; if (f) fclose(f); a /= 1024; printf("memory: %-34s free %6.0f MB (%+6.0f), own buffers so far %6.0f MB\n", w, a, last ? a - last : 0, asked / 1048576); fflush(stdout); last = a; }
void q4npu_mem(const char * w) { mem(w); }
/* programs for 8 words: the layer's own few pieces lie behind its weights (tools/own8.py): <QWEN_W8>/own/L??.own at this place */
static size_t own_size(const ctx * c, const char * n) { char p[600]; struct stat st; if (!c->w8) return 0; snprintf(p, sizeof p, "%s/own/%s.own", c->w8, n); return stat(p, &st) ? 0 : (((size_t) st.st_size + 4095) & ~(size_t) 4095); }
static int own_read(const ctx * c, const char * n, char * to, size_t room) { char p[600]; snprintf(p, sizeof p, "%s/own/%s.own", c->w8, n); FILE * f = fopen(p, "rb"); if (!f) return 1; const size_t k = fread(to, 1, room, f); const int bad = !k || fgetc(f) != EOF; fclose(f); return bad; }
/* more: so many bytes 0x88 (empty cells) behind the file */
static g6_buf * file(g6_dev * d, const char * p, size_t more) { struct stat st; FILE * f = fopen(p, "rb"); if (!f || fstat(fileno(f), &st)) { if (f) fclose(f); return NULL; } g6_buf * b = g6_alloc(d, (((size_t) st.st_size + 4095) & ~(size_t) 4095) + more); if (b && more) memset(b->host + (((size_t) st.st_size + 4095) & ~(size_t) 4095), 0x88, more); if (b && (fread(b->host, 1, (size_t) st.st_size, f) != (size_t) st.st_size || g6_flush(b))) b = NULL; if (b) asked += (double) b->size; fclose(f); return b; }
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); return NULL; } while (0)
q4be * q4npu_open(const q4npu_opts * o, char * err, size_t errn) { ctx * c = calloc(1, sizeof *c); c->o = *o; mem("before"); if (getenv("Q4_GAPS") && !GP && (GP = malloc((size_t) gmost * sizeof *GP))) atexit(gap_end); if (!(c->d = g6_open(o->power))) FAIL("the NPU does not open"); q4be * b = calloc(1, sizeof *b); *b = (q4be) { "NPU", 2, n_alloc, n_view, n_release, cvac, civac, n_submit, n_wait, n_places, NULL, SLOT, c, 1, c->d, 0, n_p1_host, n_w_buf, n_wk_buf }; char p[600]; c->w8 = getenv("QWEN_W8"); if (c->w8 && !*c->w8) c->w8 = NULL;
    const char * env_ac = getenv("QWEN_ATCHAIN");
    const int use_atchain = o->split && (!env_ac || atoi(env_ac) != 0);
    const int ft_ex = (o->loop && strstr(o->loop, "sp_ft_") != NULL) || (getenv("QWEN_FT_EXPERTS") && atoi(getenv("QWEN_FT_EXPERTS")) != 0);
    const char * env_dx3 = getenv("QWEN_DNEX3");
    const char * dx3p = getenv("DNEX3_PROG");
    if (!dx3p || !*dx3p) dx3p = q4_ops("sp_dnex3");
    const int use_dnex3 = ft_ex && (!env_dx3 ? (g6_transport(c->d) == 0) : atoi(env_dx3) != 0) && !is_soft(c, K_DN) && !is_soft(c, K_EX) && o->first == 0 && o->last >= NL - 1 && access(dx3p, R_OK) == 0;
    if (use_dnex3) {
        size_t stride = 0, lsz[NL] = { 0 };
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            const int l0 = (b_idx == 0) ? 1 : 4 * b_idx, ng = (b_idx == 0) ? 2 : 3;
            for (int g = 0; g < ng; ++g) {
                struct stat st;
                snprintf(p, sizeof p, "%s/L%02d.p1", o->p1, l0 + g);
                if (stat(p, &st)) FAIL("cannot stat %s", p);
                lsz[l0 + g] = (size_t) st.st_size;
                char on_[8]; snprintf(on_, sizeof on_, "L%02d", l0 + g); const size_t al = (((size_t) st.st_size + 4095u) & ~(size_t) 4095u) + own_size(c, on_);
                if (al > stride) stride = al;
            }
        }
        b->dn3_stride = stride;
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            const int l0 = (b_idx == 0) ? 1 : 4 * b_idx, ng = (b_idx == 0) ? 2 : 3;
            c->wgrp[b_idx] = g6_alloc(c->d, (size_t) ng * stride);
            if (!c->wgrp[b_idx]) FAIL("no memory for dn3 weight group %d", b_idx);
            asked += (double) c->wgrp[b_idx]->size;
            for (int g = 0; g < ng; ++g) {
                const int li = l0 + g;
                snprintf(p, sizeof p, "%s/L%02d.p1", o->p1, li);
                FILE * fp = fopen(p, "rb");
                if (!fp || fread((uint8_t *) c->wgrp[b_idx]->host + (size_t) g * stride, 1, lsz[li], fp) != lsz[li]) {
                    if (fp) fclose(fp);
                    FAIL("cannot read %s into shared group", p);
                }
                fclose(fp);
                char on_[8]; snprintf(on_, sizeof on_, "L%02d", li); const size_t fz_ = (lsz[li] + 4095u) & ~(size_t) 4095u, oz_ = own_size(c, on_);
                if (oz_ && own_read(c, on_, (char *) c->wgrp[b_idx]->host + (size_t) g * stride + fz_, oz_)) FAIL("cannot read the 8-word pieces of layer %d", li);
                c->w[li] = g6_view(c->d, c->wgrp[b_idx], (size_t) g * stride, fz_ + oz_);
                if (!c->w[li]) FAIL("g6_view failed for layer %d", li);
            }
            if (g6_flush(c->wgrp[b_idx])) FAIL("flush wgrp %d", b_idx);
        }
        mem("dn3 shared weight groups (0 dup)");
    }
    for (int i = 0; i < N_IX; ++i) { int k = i < NL ? (IS_AT(i) ? K_AT : K_DN) : -1; const char * n = NULL; if (i < NL) { if (i < o->first || i > o->last) continue; n = k == K_AT ? "sp_at" : "sp_dn"; } else switch (i) { case MTP: if (!o->mtp) continue; k = K_AT; n = "sp_at"; break; case I_HD: continue; /* the old single program */ case I_PLE: if (o->first > 1 || o->last < 1) continue; k = K_PLE; n = "sp_ple"; break; case I_MF: if (!o->mtp) continue; k = K_MF; n = "sp_mtp"; break; case I_HM: case I_HMM: if (i == I_HM ? !o->head : !o->mtp) continue; k = K_HM; n = "sp_hm"; break; case I_HO: if (!o->head) continue; k = K_HO; n = "sp_ho"; break; }
        if (is_soft(c, k)) continue; snprintf(p, sizeof p, "%s/%s", o->dir, n); if (!c->p[k] && !(c->p[k] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); if (i <= MTP) snprintf(p, sizeof p, "%s/L%02d.p1", o->p1, i); else snprintf(p, sizeof p, "%s/%s/p1.bin", o->dir, i == I_HMM ? "sp_hmm" : n);
        size_t more = 0;
        if (use_atchain && i <= MTP && k == K_AT) more = ATC_P1_TOTAL - ATC_SPLIT_BYTES;
        else if (o->split && o->prompts && i < NL && k == K_AT) more = BIGB;
        char on_[8]; snprintf(on_, sizeof on_, i < NL ? "L%02d" : i == I_PLE ? "ple" : "-", i); const size_t oz_ = !c->w[i] ? own_size(c, on_) : 0; more += oz_;
        if (!c->w[i] && !(c->w[i] = file(c->d, p, more))) FAIL("cannot load the weights %s", p);
        if (use_atchain && i <= MTP && k == K_AT && c->w[i]->size >= ATC_P1_TOTAL) { memset((uint8_t *) c->w[i]->host + ATC_QN_OFF, 0, ATC_P1_TOTAL - ATC_QN_OFF); g6_flush(c->w[i]); }
        if (oz_) { char * at_ = (char *) c->w[i]->host + c->w[i]->size - oz_; if (own_read(c, on_, at_, oz_) || g6_flush(c->w[i])) FAIL("cannot read the 8-word pieces of %s", on_); }
        if (!(c->g[i] = g6_bind_buf(c->d, c->p[k], c->w[i]))) FAIL("the program does not take the weights %s", p); if (i < 4 || i % 8 == 7 || i >= NL) { char t[40]; snprintf(t, sizeof t, i < NL ? "layer %d bound" : "single program %d bound", i); mem(t); } }
    if (o->split) for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) { if ((l > o->last && l != MTP) || !IS_AT(l)) continue; static const char * const N[5] = { "sp_a2s", "sp_p2s", "sp_a16s", "sp_r16s", "sp_p16s" }; for (int i = 0; i < (o->prompts ? 5 : 2); ++i) { if (i >= 3 && l == MTP) continue; /* the drafter only needs its keys and values */ const int k = K_APRE + i; if (is_soft(c, k)) continue; snprintf(p, sizeof p, "%s/%s", o->split, N[i]); if (!c->p[k] && !(c->p[k] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); if (c->w[l]->size < o->split_bytes) FAIL("layer %d has no weights for the two attention programs", l); if (!(c->ga[i][l] = g6_bind_buf(c->d, c->p[k], c->w[l]))) FAIL("the program %s does not take the weights of layer %d", p, l); } }
    const char * env_ax = getenv("QWEN_ATEX");
    const int want_atex = ft_ex && (!env_ax || atoi(env_ax) != 0);
    int loaded_atex = 0;
    if (use_atchain && !is_soft(c, K_AT)) {
        char cp[600]; const char * env_p = getenv("ATCHAIN_PROG");
        if (env_p && *env_p) snprintf(cp, sizeof cp, "%s", env_p);
        else if (want_atex && getenv("ATFTEX_PROG") && *getenv("ATFTEX_PROG")) { snprintf(cp, sizeof cp, "%s", getenv("ATFTEX_PROG")); loaded_atex |= 1; }
        else if (want_atex && access(q4_ops("sp_at_ftex_128k/desc.bin"), R_OK) == 0) {
            snprintf(cp, sizeof cp, "%s", q4_ops("sp_at_ftex_128k"));
            loaded_atex |= 1;
        } else {
            snprintf(cp, sizeof cp, "%s/../npool/sp_at_chain_128k_fast", o->split);
            if (access(cp, R_OK) != 0) snprintf(cp, sizeof cp, "%s/../npool/sp_at_chain_live", o->split);
        }
        if (!(c->p[K_ATCHAIN] = g6_load(c->d, cp))) FAIL("cannot load the chained attention program %s", cp);
        for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) {
            if ((l > o->last && l != MTP) || !IS_AT(l)) continue;
            if (c->w[l]->size < ATC_P1_TOTAL) FAIL("layer %d weight buffer too small for at_chain (%zu < %d)", l, c->w[l]->size, ATC_P1_TOTAL);
            if (!(c->gchain[l] = g6_bind_buf(c->d, c->p[K_ATCHAIN], c->w[l]))) FAIL("sp_at_chain_live does not take weights of layer %d", l);
        }
        b->has_atchain = 1;
        fprintf(stderr, "[atchain] bound K_ATCHAIN (%s) to attention layers\n", cp);
        /* Also bind optional 64k skip-WK1 program (prefer sp_at_ftex_64k when want_atex) to the exact same c->w[l] */
        char cp64[600]; const char * env_p64 = getenv("ATCHAIN64_PROG");
        if (env_p64 && *env_p64) snprintf(cp64, sizeof cp64, "%s", env_p64);
        else if (want_atex && getenv("ATFTEX64_PROG") && *getenv("ATFTEX64_PROG")) { snprintf(cp64, sizeof cp64, "%s", getenv("ATFTEX64_PROG")); loaded_atex |= 2; }
        else if (want_atex && access(q4_ops("sp_at_ftex_64k/desc.bin"), R_OK) == 0) {
            snprintf(cp64, sizeof cp64, "%s", q4_ops("sp_at_ftex_64k"));
            loaded_atex |= 2;
        } else {
            snprintf(cp64, sizeof cp64, "%s/../npool/sp_at_chain_64k_fast", o->split);
            if (access(cp64, R_OK) != 0) snprintf(cp64, sizeof cp64, "%s/../npool/sp_at_chain_64k_live", o->split);
        }
        if (access(cp64, R_OK) == 0 && (c->p[K_ATCHAIN64] = g6_load(c->d, cp64))) {
            int ok64 = 1;
            for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) {
                if ((l > o->last && l != MTP) || !IS_AT(l)) continue;
                if (!(c->gchain64[l] = g6_bind_buf(c->d, c->p[K_ATCHAIN64], c->w[l]))) { ok64 = 0; break; }
            }
            if (ok64) {
                b->has_atchain |= 2;
                fprintf(stderr, "[atchain] bound K_ATCHAIN64 skip-WK1 (%s)\n", cp64);
            }
        }
        mem("atchain bound");
    }
    const size_t slot_b = ft_ex ? (size_t) Q4_FT_SLOT : (size_t) SLOT;
    b->expert = slot_b;
    b->h256_off = ft_ex ? (uint64_t) o->slots * (uint64_t) slot_b : 0ULL;
    const size_t slots_bytes = (size_t) o->slots * slot_b + (ft_ex ? (size_t) Q4_H256_BYTES : 0u);
    /* QWEN_DIRECT=0: missing experts go through the CPU as before 2026-12-30 (read, scales, copied) */
    { const char * q_ = getenv("QWEN_DIRECT"); if (q_ && !atoi(q_)) b->direct = 0; else if ((b->slots = direct_alloc(b, slots_bytes))) b->direct = 1; else fprintf(stderr, "[direct] not possible here: experts go through the CPU as before\n"); }
    if (!b->slots && !(b->slots = n_alloc(b, slots_bytes))) FAIL("no memory for %d experts (%zu B)", o->slots, slots_bytes);
    if (ft_ex) {
        q4_ft_make_h256((uint8_t *) b->slots->host + b->h256_off);
        cvac(b, (uint8_t *) b->slots->host + b->h256_off, Q4_H256_BYTES);
        fprintf(stderr, "[ft_experts] enabled FreeTPU experts (slot=%zu B, h256_off=%llu)\n", slot_b, (unsigned long long) b->h256_off);
    }
    if (loaded_atex & 1) {
        int ok = 1;
        for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) {
            if ((l > o->last && l != MTP) || !IS_AT(l)) continue;
            if (!c->gchain[l] || g6_set_param(c->gchain[l], 2, G(b->slots))) { ok = 0; break; }
        }
        if (ok) { b->has_atex |= 1; fprintf(stderr, "[atex] bound 128k AT+EX (bp[2]=slots)\n"); }
    }
    if (loaded_atex & 2) {
        int ok = 1;
        for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) {
            if ((l > o->last && l != MTP) || !IS_AT(l)) continue;
            if (!c->gchain64[l] || g6_set_param(c->gchain64[l], 2, G(b->slots))) { ok = 0; break; }
        }
        if (ok) { b->has_atex |= 2; fprintf(stderr, "[atex] bound 64k AT+EX (bp[2]=slots)\n"); }
    }
    if (!is_soft(c, K_EX)) {
        const char * loop_p = o->loop;
        const char * env_xw = getenv("QWEN_EXWT");
        if (ft_ex && (!env_xw || atoi(env_xw) != 0)) {
            const char * xwp = getenv("EXWT_PROG");
            if (!xwp || !*xwp) xwp = q4_ops("sp_ft_exm2_wt");
            if (access(xwp, R_OK) == 0) { loop_p = xwp; b->has_exwt = 1; fprintf(stderr, "[exwt] using NPU-weight expert loop (%s)\n", xwp); }
        }
        if (!(c->p[K_EX] = g6_load(c->d, loop_p))) FAIL("cannot load the program %s", loop_p);
        if (!(c->loop = g6_bind_buf(c->d, c->p[K_EX], G(b->slots)))) FAIL("the expert loop does not take its memory");
    } mem("memory of the experts, loop bound");
    if (c->w8) { static const char * const N8[6] = { "sp_8dn", "sp_8at", "sp_8ple", "sp_8hm", "sp_8ho", "sp_8ex" }; for (int i = 0; i < 6; ++i) { snprintf(p, sizeof p, "%s/%s", c->w8, N8[i]); if (!(c->p[K_8DN + i] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); }
        for (int l = 0; l < NL; ++l) if (!(c->g8[l] = g6_bind_buf(c->d, c->p[IS_AT(l) ? K_8AT : K_8DN], c->w[l]))) FAIL("the 8-word program does not take the weights of layer %d", l);
        g6_buf * const ws_[4] = { c->w[I_PLE], c->w[I_HM], c->w[I_HO], G(b->slots) }; for (int i = 0; i < 4; ++i) if (!ws_[i] || !(c->g8x[i] = g6_bind_buf(c->d, c->p[K_8PLE + i], ws_[i]))) FAIL("the program %s does not take its weights", N8[2 + i]);
        b->has_w8 = 1; mem("programs for 8 words"); }
    if (use_dnex3 && (c->p[K_DNEX3] = g6_load(c->d, dx3p))) {
        int ok3 = 1;
        for (int b_idx = 0; b_idx < 10; ++b_idx) {
            if (!c->wgrp[b_idx] || !(c->gdnex3[b_idx] = g6_bind_buf(c->d, c->p[K_DNEX3], c->wgrp[b_idx]))) { ok3 = 0; break; }
        }
        if (ok3) {
            b->has_dnex3 = 1;
            fprintf(stderr, "[dnex3] bound K_DNEX3 (%s) to 10 shared-weight groups (0 MB dup, stride=%zu)\n", dx3p, b->dn3_stride);
        }
    }
    {
        const char * env_dx = getenv("QWEN_DNEX");
        const int use_dnex = (!env_dx || atoi(env_dx) != 0) && !is_soft(c, K_DN) && !is_soft(c, K_EX);
        if (use_dnex) {
            const char * dx_name = ft_ex ? "sp_dn_ftex_live" : "sp_dn_ex_live";
            char dxp[600]; const char * env_p = getenv("DNEX_PROG");
            if (env_p && *env_p) snprintf(dxp, sizeof dxp, "%s", env_p);
            else if (o->split) {
                snprintf(dxp, sizeof dxp, "%s/../npool/%s", o->split, dx_name);
            } else snprintf(dxp, sizeof dxp, "model/npool/%s", dx_name);
            if (access(dxp, R_OK) == 0 && (c->p[K_DNEX] = g6_load(c->d, dxp))) {
                int ok_dx = 1, nbound = 0;
                for (int l = o->first; l <= o->last && l < NL; ++l) {
                    if (IS_AT(l)) continue;
                    if (b->has_dnex3 && l >= 1) continue; /* L1..L38 DN run inside K_DNEX3 */
                    if (!(c->gdnex[l] = g6_bind_buf(c->d, c->p[K_DNEX], c->w[l])) || g6_set_param(c->gdnex[l], 2, G(b->slots))) { ok_dx = 0; break; }
                    ++nbound;
                }
                if (ok_dx && nbound > 0) {
                    b->has_dnex = 1;
                    fprintf(stderr, "[dnex] bound K_DNEX (%s) to %d DeltaNet layer(s) (bp[2]=slots)\n", dxp, nbound);
                }
            }
        }
    }
    if (o->prompts) { for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) { if (l > o->last && l != MTP) continue; const int k = IS_AT(l) ? K_AT16 : K_DN16; const size_t want = k == K_AT16 ? 28872704 : 30224384; if (c->w[l]->size < want) FAIL("layer %d has no weights for prompts (qwen4_ref/tools/addprompt.sh)", l); snprintf(p, sizeof p, "%s/%s", o->dir, k == K_AT16 ? "sp_b16s" : "sp_p16s"); if (!c->p[k] && !(c->p[k] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); if (!(c->g16[l] = g6_bind_buf(c->d, c->p[k], c->w[l]))) FAIL("the prompt program does not take the weights of layer %d", l); }
        if (!(c->p[K_EX16] = g6_load(c->d, o->loop16)) || !(c->loop16 = g6_bind_buf(c->d, c->p[K_EX16], G(b->slots)))) FAIL("cannot load the program %s", o->loop16); mem("programs for prompts"); }
    {
        const char * env_ops = getenv("QWEN_NPU_OPS");
        if (!env_ops || atoi(env_ops) != 0) {
            const char * base = q4_ops("");
            c->op_w = g6_alloc(c->d, 1 << 20);
            if (c->op_w) {
                const char * pp = getenv("Q4PICK_PROG");
                char pb[600];
                if (!pp || !*pp) { snprintf(pb, sizeof pb, "%s/sp_q4pick", base); pp = pb; }
                if (access(pp, R_OK) == 0 && (c->p[K_PICK] = g6_load(c->d, pp)) && (c->gpick = g6_bind_buf(c->d, c->p[K_PICK], c->op_w))) {
                    b->has_pick = 1;
                    b->op_min_in0 = g6_in_size(c->gpick, 0);
                    b->op_min_in1 = g6_in_size(c->gpick, 1);
                    b->op_min_out = g6_out_size(c->gpick, 0);
                    fprintf(stderr, "[npu_ops] bound sp_q4pick (%s)\n", pp);
                }
                const char * pk = getenv("Q4KVADD_PROG");
                if (!pk || !*pk) { snprintf(pb, sizeof pb, "%s/sp_q4kvadd", base); pk = pb; }
                if (access(pk, R_OK) == 0 && (c->p[K_KVADD] = g6_load(c->d, pk)) && (c->gkvadd = g6_bind_buf(c->d, c->p[K_KVADD], c->op_w))) {
                    b->has_kvadd = 1;
                    if (g6_in_size(c->gkvadd, 0) > b->op_min_in0) b->op_min_in0 = g6_in_size(c->gkvadd, 0);
                    if (g6_in_size(c->gkvadd, 1) > b->op_min_in1) b->op_min_in1 = g6_in_size(c->gkvadd, 1);
                    if (g6_out_size(c->gkvadd, 0) > b->op_min_out) b->op_min_out = g6_out_size(c->gkvadd, 0);
                    fprintf(stderr, "[npu_ops] bound sp_q4kvadd (%s)\n", pk);
                }
                if (c->w8) { snprintf(pb, sizeof pb, "%s/sp_8add", c->w8); if (access(pb, R_OK) == 0 && (c->p[K_8ADD] = g6_load(c->d, pb)) && (c->g8x[4] = g6_bind_buf(c->d, c->p[K_8ADD], c->op_w))) b->has_w8 = 2; snprintf(pb, sizeof pb, "%s/sp_8y", c->w8); if (b->has_w8 == 2 && access(pb, R_OK) == 0 && (c->p[K_8Y] = g6_load(c->d, pb)) && (c->g8x[5] = g6_bind(c->d, c->p[K_8Y], NULL))) b->has_w8 = 3; snprintf(pb, sizeof pb, "%s/sp_8pick", c->w8); if (b->has_w8 == 3 && access(pb, R_OK) == 0 && (c->p[K_8PICK] = g6_load(c->d, pb)) && (c->g8x[6] = g6_bind_buf(c->d, c->p[K_8PICK], c->op_w))) b->has_w8 = 4; }      /* 2: it also stores the new words in the attention caches */
                const char * pr = getenv("Q4PREP_PROG");
                if (!pr || !*pr) { snprintf(pb, sizeof pb, "%s/sp_q4prep", base); pr = pb; }
                if (access(pr, R_OK) == 0 && (c->p[K_PREP] = g6_load(c->d, pr)) && (c->gprep = g6_bind_buf(c->d, c->p[K_PREP], c->op_w))) {
                    b->has_prep = 1;
                    if (g6_in_size(c->gprep, 0) > b->op_min_in0) b->op_min_in0 = g6_in_size(c->gprep, 0);
                    if (g6_in_size(c->gprep, 1) > b->op_min_in1) b->op_min_in1 = g6_in_size(c->gprep, 1);
                    if (g6_out_size(c->gprep, 0) > b->op_min_out) b->op_min_out = g6_out_size(c->gprep, 0);
                    fprintf(stderr, "[npu_ops] bound sp_q4prep (%s)\n", pr);
                }
            }
        }
    }
    return b; }
void q4npu_wake(q4be * b, int on) { ctx * c = b->ctx; g6_wake(c->d, on); }
