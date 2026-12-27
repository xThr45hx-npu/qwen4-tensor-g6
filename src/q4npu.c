/* q4npu.c: see q4npu.h. Run as root in the cpuset /top-app, environment G6_TRANSPORT=direct G6_MPS=6 G6_WL_MEM=6 (test/npu.sh) */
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
typedef struct { g6_dev * d; g6_prog * p[K_N]; void * g[N_IX], * g16[NL + 1], * ga[5][NL + 1], * gchain[NL + 1], * gchain64[NL + 1], * gdnex[NL], * loop, * loop16; g6_buf * w[N_IX]; q4npu_opts o; double soft_ms; } ctx;      /* [l][1]: the n-gram block of layer 1 */
static void * n_p1_host(q4be * b, int l) { ctx * c = b->ctx; return (l >= 0 && l < N_IX && c->w[l]) ? c->w[l]->host : NULL; }
#define G(b) ((g6_buf *) (b)->h)
static void cvac(q4be * b, const void * p, size_t n) { (void) b; for (uintptr_t a = (uintptr_t) p & ~63ul; a < (uintptr_t) p + n; a += 64) __asm__ volatile("dc cvac, %0" : : "r"(a)); __asm__ volatile("dsb ish"); }
static void civac(q4be * b, const void * p, size_t n) { (void) b; __asm__ volatile("dsb ish"); for (uintptr_t a = (uintptr_t) p & ~63ul; a < (uintptr_t) p + n; a += 64) __asm__ volatile("dc civac, %0" : : "r"(a)); __asm__ volatile("dsb ish"); }
static q4buf * wrap(g6_buf * g) { if (!g) return NULL; q4buf * x = calloc(1, sizeof *x); x->host = g->host; x->size = g->size; x->h = g; return x; }
static q4buf * n_alloc(q4be * b, size_t n) { ctx * c = b->ctx; g6_buf * g = g6_alloc(c->d, (n + 4095) & ~(size_t) 4095); if (!g) return NULL; memset(g->host, 0, g->size); if (g6_flush(g)) return NULL; asked += (double) g->size; return wrap(g); }
static q4buf * n_view(q4be * b, q4buf * p, size_t o, size_t n) { ctx * c = b->ctx; return wrap(g6_view(c->d, G(p), o, n)); }
static void n_release(q4be * b, q4buf * x) { (void) b; free(x); }
static int is_soft(const ctx * c, int k) { return c->o.soft_kinds >> k & 1; }
/* Q4_GAPS=<file>: every call with its times (ms): submitted (host clock), done (driver), firmware, work: test/gaps.py finds the gaps in which the NPU has nothing to do */
typedef struct { void * r; int kind, l, words; double at, t[3]; } gap; static gap * GP; static int gn, gmost = 400000; static double gnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void gap_end(void) { FILE * f = fopen(getenv("Q4_GAPS"), "w"); for (int i = 0; f && i < gn; ++i) fprintf(f, "%d %d %d %.4f %.4f %.4f %.4f\n", GP[i].kind, GP[i].l, GP[i].words, GP[i].at, GP[i].t[0], GP[i].t[1], GP[i].t[2]); if (f) fclose(f); }
static void gap_in(void * r, int kind, int l, int words) { if (!GP || !r || gn >= gmost) return; GP[gn++] = (gap) { r, kind, l, words, gnow(), { -1, -1, -1 } }; }
static void gap_out(const void * r, const double * t) { if (!GP) return; for (int i = gn - 1; i >= 0 && i > gn - 5000; --i) if (GP[i].r == r) { memcpy(GP[i].t, t, sizeof GP[i].t); GP[i].r = NULL; return; } }
static void * n_submit(q4be * b, int kind, int l, q4buf ** in, int ni, q4buf ** out, int no, int words) { ctx * c = b->ctx; if (is_soft(c, kind)) { for (int i = 0; i < ni; ++i) civac(b, in[i]->host, in[i]->size); double ms = 0; if (kind == K_EX) q4sw_ex(b->slots->host, in[0]->host, out[0]->host); else { void * r = c->o.soft->submit(c->o.soft, kind, l, in, ni, out, no, words); if (!r) return NULL; c->o.soft->wait(c->o.soft, r, &ms); } for (int i = 0; i < no; ++i) civac(b, out[i]->host, out[i]->size); c->soft_ms = ms; return &c->soft_ms; }
    g6_buf * gi[16], * go[16]; for (int i = 0; i < ni; ++i) gi[i] = G(in[i]); for (int i = 0; i < no; ++i) go[i] = G(out[i]); void * g = kind == K_DNEX ? c->gdnex[l] : kind == K_ATCHAIN64 ? c->gchain64[l] : kind == K_ATCHAIN ? c->gchain[l] : kind >= K_APRE && kind <= K_APOST16S ? c->ga[kind - K_APRE][l] : kind == K_EX ? c->loop : kind == K_EX16 ? c->loop16 : kind == K_DN16 || kind == K_AT16 ? c->g16[l] : c->g[ix(kind, l)]; void * r = g ? g6_submit(c->d, g, gi, ni, go, no) : NULL; gap_in(r, kind, l, words); return r; }
static int n_wait(q4be * b, void * r, double * ms) { ctx * c = b->ctx; if (r == &c->soft_ms) return 0; double t[3] = { 0 }; const void * key = r; const int e = g6_wait_timing(r, t); gap_out(key, t); if (ms) *ms += t[2]; return e; }
static void n_places(q4be * b, int l, int big, const int * pl, const uint8_t * const * pool, int n) { ctx * c = b->ctx; if (is_soft(c, K_AT) || is_soft(c, K_APOST)) c->o.soft->places(c->o.soft, l, big, pl, pool, n); if (c->w[l]) q4c_place((uint8_t *) c->w[l]->host + (big ? c->o.split_bytes : 0), big, pl, pool, n); }
int q4npu_crash(void) { int s = 0; static const char * F[2] = { "firmware_crash_count", "watchdog_timeout_count" }; for (int i = 0; i < 2; ++i) { char p[120]; snprintf(p, sizeof p, "/sys/class/edgetpu/santafe/device/%s", F[i]); FILE * f = fopen(p, "r"); int v; if (!f || fscanf(f, "%d", &v) != 1) { if (f) fclose(f); return -1; } fclose(f); s += v; } return s; }
/* Q4_MEM=1: free memory of the phone after every step of the start, against what we have asked for ourselves; the rest is what the driver takes (working memory of every bound program) */
static void mem(const char * w) { static double last; if (!getenv("Q4_MEM")) return; FILE * f = fopen("/proc/meminfo", "r"); char l[128]; double a = 0; while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %lf", &a) == 1) break; if (f) fclose(f); a /= 1024; printf("memory: %-34s free %6.0f MB (%+6.0f), own buffers so far %6.0f MB\n", w, a, last ? a - last : 0, asked / 1048576); fflush(stdout); last = a; }
void q4npu_mem(const char * w) { mem(w); }
/* more: so many bytes 0x88 (empty cells) behind the file */
static g6_buf * file(g6_dev * d, const char * p, size_t more) { struct stat st; FILE * f = fopen(p, "rb"); if (!f || fstat(fileno(f), &st)) { if (f) fclose(f); return NULL; } g6_buf * b = g6_alloc(d, (((size_t) st.st_size + 4095) & ~(size_t) 4095) + more); if (b && more) memset(b->host + (((size_t) st.st_size + 4095) & ~(size_t) 4095), 0x88, more); if (b && (fread(b->host, 1, (size_t) st.st_size, f) != (size_t) st.st_size || g6_flush(b))) b = NULL; if (b) asked += (double) b->size; fclose(f); return b; }
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); return NULL; } while (0)
q4be * q4npu_open(const q4npu_opts * o, char * err, size_t errn) { ctx * c = calloc(1, sizeof *c); c->o = *o; mem("before"); if (getenv("Q4_GAPS") && !GP && (GP = malloc((size_t) gmost * sizeof *GP))) atexit(gap_end); if (!(c->d = g6_open(o->power))) FAIL("the NPU does not open"); q4be * b = calloc(1, sizeof *b); *b = (q4be) { "NPU", 2, n_alloc, n_view, n_release, cvac, civac, n_submit, n_wait, n_places, NULL, SLOT, c, 1, c->d, 0, n_p1_host }; char p[600];
    const char * env_ac = getenv("QWEN_ATCHAIN");
    const int use_atchain = o->split && (!env_ac || atoi(env_ac) != 0);
    for (int i = 0; i < N_IX; ++i) { int k = i < NL ? (IS_AT(i) ? K_AT : K_DN) : -1; const char * n = NULL; if (i < NL) { if (i < o->first || i > o->last) continue; n = k == K_AT ? "sp_at" : "sp_dn"; } else switch (i) { case MTP: if (!o->mtp) continue; k = K_AT; n = "sp_at"; break; case I_HD: continue; /* the old single program */ case I_PLE: if (o->first > 1 || o->last < 1) continue; k = K_PLE; n = "sp_ple"; break; case I_MF: if (!o->mtp) continue; k = K_MF; n = "sp_mtp"; break; case I_HM: case I_HMM: if (i == I_HM ? !o->head : !o->mtp) continue; k = K_HM; n = "sp_hm"; break; case I_HO: if (!o->head) continue; k = K_HO; n = "sp_ho"; break; }
        if (is_soft(c, k)) continue; snprintf(p, sizeof p, "%s/%s", o->dir, n); if (!c->p[k] && !(c->p[k] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); if (i <= MTP) snprintf(p, sizeof p, "%s/L%02d.p1", o->p1, i); else snprintf(p, sizeof p, "%s/%s/p1.bin", o->dir, i == I_HMM ? "sp_hmm" : n);
        size_t more = 0;
        if (use_atchain && i <= MTP && k == K_AT) more = ATC_P1_TOTAL - ATC_SPLIT_BYTES;
        else if (o->split && o->prompts && i < NL && k == K_AT) more = BIGB;
        if (!(c->w[i] = file(c->d, p, more))) FAIL("cannot load the weights %s", p);
        if (use_atchain && i <= MTP && k == K_AT && c->w[i]->size >= ATC_P1_TOTAL) { memset((uint8_t *) c->w[i]->host + ATC_QN_OFF, 0, ATC_P1_TOTAL - ATC_QN_OFF); g6_flush(c->w[i]); }
        if (!(c->g[i] = g6_bind_buf(c->d, c->p[k], c->w[i]))) FAIL("the program does not take the weights %s", p); if (i < 4 || i % 8 == 7 || i >= NL) { char t[40]; snprintf(t, sizeof t, i < NL ? "layer %d bound" : "single program %d bound", i); mem(t); } }
    if (o->split) for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) { if ((l > o->last && l != MTP) || !IS_AT(l)) continue; static const char * const N[5] = { "sp_a2s", "sp_p2s", "sp_a16s", "sp_r16s", "sp_p16s" }; for (int i = 0; i < (o->prompts ? 5 : 2); ++i) { if (i >= 3 && l == MTP) continue; /* the drafter only needs its keys and values */ const int k = K_APRE + i; if (is_soft(c, k)) continue; snprintf(p, sizeof p, "%s/%s", o->split, N[i]); if (!c->p[k] && !(c->p[k] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); if (c->w[l]->size < o->split_bytes) FAIL("layer %d has no weights for the two attention programs", l); if (!(c->ga[i][l] = g6_bind_buf(c->d, c->p[k], c->w[l]))) FAIL("the program %s does not take the weights of layer %d", p, l); } }
    if (use_atchain && !is_soft(c, K_AT)) {
        char cp[600]; const char * env_p = getenv("ATCHAIN_PROG");
        if (env_p && *env_p) snprintf(cp, sizeof cp, "%s", env_p);
        else {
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
        /* Also bind optional 64k skip-WK1 program (prefer sp_at_chain_64k_fast) to the exact same c->w[l] */
        char cp64[600]; const char * env_p64 = getenv("ATCHAIN64_PROG");
        if (env_p64 && *env_p64) snprintf(cp64, sizeof cp64, "%s", env_p64);
        else {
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
    const int ft_ex = (o->loop && strstr(o->loop, "sp_ft_") != NULL) || (getenv("QWEN_FT_EXPERTS") && atoi(getenv("QWEN_FT_EXPERTS")) != 0);
    const size_t slot_b = ft_ex ? (size_t) Q4_FT_SLOT : (size_t) SLOT;
    b->expert = slot_b;
    b->h256_off = ft_ex ? (uint64_t) o->slots * (uint64_t) slot_b : 0ULL;
    const size_t slots_bytes = (size_t) o->slots * slot_b + (ft_ex ? (size_t) Q4_H256_BYTES : 0u);
    if (!(b->slots = n_alloc(b, slots_bytes))) FAIL("no memory for %d experts (%zu B)", o->slots, slots_bytes);
    if (ft_ex) {
        q4_ft_make_h256((uint8_t *) b->slots->host + b->h256_off);
        cvac(b, (uint8_t *) b->slots->host + b->h256_off, Q4_H256_BYTES);
        fprintf(stderr, "[ft_experts] enabled FreeTPU experts (slot=%zu B, h256_off=%llu)\n", slot_b, (unsigned long long) b->h256_off);
    }
    if (!is_soft(c, K_EX)) { if (!(c->p[K_EX] = g6_load(c->d, o->loop))) FAIL("cannot load the program %s", o->loop); if (!(c->loop = g6_bind_buf(c->d, c->p[K_EX], G(b->slots)))) FAIL("the expert loop does not take its memory"); } mem("memory of the experts, loop bound");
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
                    if (!(c->gdnex[l] = g6_bind_buf(c->d, c->p[K_DNEX], c->w[l])) || g6_set_param(c->gdnex[l], 2, G(b->slots))) { ok_dx = 0; break; }
                    ++nbound;
                }
                if (ok_dx && nbound > 0) {
                    b->has_dnex = 1;
                    fprintf(stderr, "[dnex] bound K_DNEX (%s) to %d DeltaNet layers (bp[2]=slots)\n", dxp, nbound);
                }
            }
        }
    }
    if (o->prompts) { for (int l = o->first; l <= (o->mtp ? MTP : o->last); ++l) { if (l > o->last && l != MTP) continue; const int k = IS_AT(l) ? K_AT16 : K_DN16; const size_t want = k == K_AT16 ? 28872704 : 30224384; if (c->w[l]->size < want) FAIL("layer %d has no weights for prompts (qwen4_ref/tools/addprompt.sh)", l); snprintf(p, sizeof p, "%s/%s", o->dir, k == K_AT16 ? "sp_b16s" : "sp_p16s"); if (!c->p[k] && !(c->p[k] = g6_load(c->d, p))) FAIL("cannot load the program %s", p); if (!(c->g16[l] = g6_bind_buf(c->d, c->p[k], c->w[l]))) FAIL("the prompt program does not take the weights of layer %d", l); }
        if (!(c->p[K_EX16] = g6_load(c->d, o->loop16)) || !(c->loop16 = g6_bind_buf(c->d, c->p[K_EX16], G(b->slots)))) FAIL("cannot load the program %s", o->loop16); mem("programs for prompts"); } return b; }
void q4npu_wake(q4be * b, int on) { ctx * c = b->ctx; g6_wake(c->d, on); }
