/* XPv4 D=128 exact vector engine: exact Top-K token search.
   N=2^20 database vectors in pages of 256 / chunks of 16, D=128. The query
   ranks tokens by <q,K_t>. A page/chunk is pruned with
       UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
   both provably >= max_t <Q,K_t>, so scanning blocks by decreasing UB and
   stopping once UB < the K-th best exact score returns exactly the brute-force
   Top-K (100% recall). Checked against an exhaustive FP32 oracle. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)
#define KTOP 10

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *K;
static float  Q[D], Qn;

typedef struct { float L[D], U[D]; float mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_score(uint32_t t) { return dot128(Q, K + (size_t)t * D); }
static inline float block_ub(const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return (box < ball ? box : ball);
}

static float sel_s[KTOP];
static uint32_t sel_t[KTOP];
static int sel_cnt;
static float thr;
static void sel_reset(void) { sel_cnt = 0; thr = -1e30f; for (int i = 0; i < KTOP; i++) { sel_s[i] = -1e30f; sel_t[i] = 0; } }
static void sel_consider(uint32_t t, float s) {
    int pos;
    if (sel_cnt < KTOP) {
        pos = sel_cnt++;
    } else {
        if (s < sel_s[KTOP - 1] || (s == sel_s[KTOP - 1] && t >= sel_t[KTOP - 1])) return;
        pos = KTOP - 1;
    }
    while (pos > 0 && (s > sel_s[pos - 1] || (s == sel_s[pos - 1] && t < sel_t[pos - 1]))) {
        sel_s[pos] = sel_s[pos - 1]; sel_t[pos] = sel_t[pos - 1]; pos--;
    }
    sel_s[pos] = s; sel_t[pos] = t;
    if (sel_cnt == KTOP) thr = sel_s[KTOP - 1];
}

typedef struct { float s; uint32_t p; } SP;
static int cmp_sp(const void *a, const void *b) {
    const SP *x = a, *y = b;
    if (x->s > y->s) return -1;
    if (x->s < y->s) return 1;
    return (x->p < y->p) ? -1 : (x->p > y->p ? 1 : 0);
}
static int cmp_u32(const void *a, const void *b) { uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return (x > y) - (x < y); }

int main(void) {
    double sigma = 0.1;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));

    K = malloc((size_t)N_TOK * D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    for (int d = 0; d < D; d++) Q[d] = nrand();
    Qn = sqrtf(dot128(Q, Q));
    float proto[D];
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int d = 0; d < D; d++) proto[d] = nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i; float *k = K + (size_t)t * D;
            for (int d = 0; d < D; d++) k[d] = proto[d] + (float)sigma * nrand();
        }
    }
    /* KTOP planted high-score tokens in distinct pages, distinct strengths */
    for (int j = 0; j < KTOP; j++) {
        uint32_t p = (uint32_t)((j + 1) * (N_PAGES / (KTOP + 1)));
        uint32_t t = p * PAGE + 5;
        float c = 1.5f + 0.02f * (float)j;
        float *k = K + (size_t)t * D;
        for (int d = 0; d < D; d++) k[d] = c * Q[d];
    }

    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        Block *b = &chunks[g]; uint32_t first = g * CHUNK;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= CHUNK;
        float r2 = 0;
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        Block *b = &pages[p]; uint32_t first = p * PAGE;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= PAGE;
        float r2 = 0;
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    double dtb = now_ms() - tb;

    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) if (exact_score(p * PAGE + i) > ub + 1e-3f) viol++; }
    for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) if (exact_score(g * CHUNK + i) > ub + 1e-3f) viol++; }

    /* brute-force Top-K */
    double t0 = now_ms();
    sel_reset();
    for (uint32_t t = 0; t < N_TOK; t++) sel_consider(t, exact_score(t));
    uint32_t bf[KTOP]; memcpy(bf, sel_t, sizeof(bf)); qsort(bf, KTOP, sizeof(uint32_t), cmp_u32);
    double dtbf = now_ms() - t0;

    /* XPv4 */
    t0 = now_ms();
    SP *ord = malloc((size_t)N_PAGES * sizeof(SP));
    for (uint32_t p = 0; p < N_PAGES; p++) { ord[p].p = p; ord[p].s = block_ub(&pages[p]); }
    qsort(ord, N_PAGES, sizeof(SP), cmp_sp);
    sel_reset();
    uint64_t op_pages = 0, op_chunks = 0, scanned = 0;
    for (uint32_t j = 0; j < N_PAGES; j++) {
        if (sel_cnt >= KTOP && ord[j].s < thr - 1e-4f) break;
        uint32_t p = ord[j].p; op_pages++;
        for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
            uint32_t g = p * (PAGE / CHUNK) + c; float cub = block_ub(&chunks[g]);
            if (sel_cnt >= KTOP && cub < thr - 1e-4f) continue;
            op_chunks++;
            for (uint32_t i = 0; i < CHUNK; i++) { uint32_t t = g * CHUNK + i; scanned++; sel_consider(t, exact_score(t)); }
        }
    }
    uint32_t xp[KTOP]; memcpy(xp, sel_t, sizeof(xp)); qsort(xp, KTOP, sizeof(uint32_t), cmp_u32);
    double dtxp = now_ms() - t0;

    int same = memcmp(bf, xp, sizeof(bf)) == 0;
    printf("Build+index: %.1f ms (D=%d, N=%u, pages=%d, chunks=%d, K=%d, sigma=%.3f)\n", dtb, D, N_TOK, N_PAGES, N_CHUNKS, KTOP, sigma);
    printf("Brute force Top-%d: %.1f ms | tokens:", KTOP, dtbf); for (int k = 0; k < KTOP; k++) printf(" %u", bf[k]); printf("\n");
    printf("XPv4 Top-%d: %.1f ms | tokens:", KTOP, dtxp); for (int k = 0; k < KTOP; k++) printf(" %u", xp[k]);
    printf(" | pages %llu/%d, chunks %llu/%d, tokens %llu/%d | same_set=%d | bounds %ld viol\n",
           (unsigned long long)op_pages, N_PAGES, (unsigned long long)op_chunks, N_CHUNKS,
           (unsigned long long)scanned, N_TOK, same, viol);
    printf("Recall@%d: %s\n", KTOP, same ? "100%" : "NOT 100%");
    free(ord);
    return (viol == 0 && same) ? 0 : 1;
}
