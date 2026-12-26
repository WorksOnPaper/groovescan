/* Fast kernel, 8 pixels at a time (AVX2 + FMA).
   Built automatically by native/__init__.py. Threads live outside: every function handles its own chunk. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef __m256 V;
typedef __m256i I;
#define S1(x) _mm256_set1_ps(x)
#define LD(p) _mm256_loadu_ps(p)
#define ST(p, v) _mm256_storeu_ps(p, v)
#define MUL _mm256_mul_ps
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define AND _mm256_and_ps
#define FMA _mm256_fmadd_ps
#define FNMA _mm256_fnmadd_ps

/* per-thread scratch memory, allocated once: frequent large allocations stall every thread on Windows */
static void *scratch(int slot, size_t n) {
    static _Thread_local void *p[4];
    static _Thread_local size_t have[4];
    if (have[slot] < n) {
        if (p[slot]) _mm_free(p[slot]);
        p[slot] = _mm_malloc(n + 4096, 64);
        have[slot] = n;
    }
    return p[slot];
}

static inline float hsum(V v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

/* bilinear sampling; iy, ix and the fractions are already safe */
static inline V bil(const uint8_t *im, int W, V y, V x) {
    I iy = _mm256_cvttps_epi32(y), ix = _mm256_cvttps_epi32(x);
    V ty = SUB(y, _mm256_cvtepi32_ps(iy)), tx = SUB(x, _mm256_cvtepi32_ps(ix));
    I k = _mm256_add_epi32(_mm256_mullo_epi32(iy, _mm256_set1_epi32(W)), ix), b = _mm256_set1_epi32(255);
    I g0 = _mm256_i32gather_epi32((const int *)im, k, 1), g1 = _mm256_i32gather_epi32((const int *)(im + W), k, 1);
    V p = _mm256_cvtepi32_ps(_mm256_and_si256(g0, b)), q = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g0, 8), b));
    V r = _mm256_cvtepi32_ps(_mm256_and_si256(g1, b)), s = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g1, 8), b));
    p = FMA(tx, SUB(q, p), p);
    r = FMA(tx, SUB(s, r), r);
    return FMA(ty, SUB(r, p), p);
}

typedef struct {
    const float *FY, *FX, *B, *G, *Vw;
    int L, C, H, W;
} Geo;
typedef struct {
    V val, b, g, v, ok;
    int a;
} Px;

/* row i, columns c..c+7 of a frame: pixel value and the static maps at that place */
static inline int fetch(const Geo *z, const uint8_t *im, V q0, V p1, V x0, V p4, int c, V r, Px *o) {
    const int C = z->C;
    V q = FNMA(p1, r, q0);
    V ok = AND(_mm256_cmp_ps(q, S1(0), _CMP_GE_OQ), _mm256_cmp_ps(q, S1(z->L - 1.001f), _CMP_LE_OQ));
    if (!_mm256_movemask_ps(ok)) return 0;
    q = AND(q, ok);
    I a = _mm256_cvttps_epi32(q);
    V f = SUB(q, _mm256_cvtepi32_ps(a)), ya, yb, xa, xb;
    int a0 = _mm256_extract_epi32(a, 3), same = _mm256_movemask_epi8(_mm256_cmpeq_epi32(a, _mm256_set1_epi32(a0))) == -1;
    I k = _mm256_setzero_si256();
    size_t j = (size_t)a0 * C + c;
    if (same) {
        ya = LD(z->FY + j); yb = LD(z->FY + j + C); xa = LD(z->FX + j); xb = LD(z->FX + j + C);
    } else {
        k = _mm256_add_epi32(_mm256_mullo_epi32(a, _mm256_set1_epi32(C)), _mm256_add_epi32(_mm256_set1_epi32(c), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
        ya = _mm256_i32gather_ps(z->FY, k, 4); yb = _mm256_i32gather_ps(z->FY + C, k, 4);
        xa = _mm256_i32gather_ps(z->FX, k, 4); xb = _mm256_i32gather_ps(z->FX + C, k, 4);
    }
    V y = FMA(f, SUB(yb, ya), ya), x = ADD(FMA(f, SUB(xb, xa), xa), FMA(p4, r, x0));
    ok = AND(ok, AND(_mm256_cmp_ps(x, S1(0), _CMP_GE_OQ), _mm256_cmp_ps(x, S1(z->W - 4), _CMP_LE_OQ)));
    ok = AND(ok, AND(_mm256_cmp_ps(y, S1(0), _CMP_GE_OQ), _mm256_cmp_ps(y, S1(z->H - 2), _CMP_LE_OQ)));
    if (!_mm256_movemask_ps(ok)) return 0;
    o->val = bil(im, z->W, AND(y, ok), AND(x, ok));
    if (same) {
        o->b = LD(z->B + j); o->g = LD(z->G + j); o->v = LD(z->Vw + j);
    } else {
        o->b = _mm256_i32gather_ps(z->B, k, 4); o->g = _mm256_i32gather_ps(z->G, k, 4); o->v = _mm256_i32gather_ps(z->Vw, k, 4);
    }
    o->ok = ok;
    o->a = a0;
    return 1;
}

static const float LANE[8] = {0, 1, 2, 3, 4, 5, 6, 7};
static inline V rvec(int c, int C) { return MUL(ADD(S1(c - C * .5f), LD(LANE)), S1(2.f / C)); }

/* Accumulates a group of neighbouring frames into the mosaic. acc: a row of sums then a row of weights (N*2*C, integers,
   so thread order does not change the result). One lock per LB mosaic rows. */
#define LB 32
#define TB 16
API void deposit(const uint8_t *im0, const int64_t *idx, int K, const double *t, const double *P6, const Geo *z,
                 int N, int32_t *acc, int32_t *locks, float sn, float sd) {
    const int L = z->L, C = z->C, C8 = C / 8 * 8;
    const V eps = S1(1e-6f), vn = S1(sn), vd = S1(sd);
    for (int ib = 0; ib < L; ib += TB)
        for (int k = 0; k < K; k++) {
            const uint8_t *im = im0 + idx[k] * z->H * z->W;
            const double *P = P6 + 6 * idx[k];
            double fl = floor(t[idx[k]]);
            float tf = (float)(t[idx[k]] - fl);
            int64_t m = ((int64_t)fl + ib - L / 2) % N;
            if (m < 0) m += N;
            int held = -1;
            for (int i = ib; i < ib + TB && i < L; i++, m = m + 1 == N ? 0 : m + 1) {
                if (m / LB != held) {
                    if (held >= 0) __atomic_store_n(locks + held * 16, 0, __ATOMIC_RELEASE);
                    held = m / LB;
                    while (__atomic_exchange_n(locks + held * 16, 1, __ATOMIC_ACQUIRE)) _mm_pause();
                }
                float s = (i - L * .5f) / (L * .5f);
                V q0 = S1(i - tf - (float)P[2] * s), p1 = S1((float)P[1]), x0 = S1((float)(P[3] + P[5] * s)), p4 = S1((float)P[4]);
                I *n = (I *)(acc + 2 * m * C), *d = (I *)(acc + (2 * m + 1) * C);
                for (int c = 0; c < C8; c += 8, n++, d++) {
                    Px o;
                    if (!fetch(z, im, q0, p1, x0, p4, c, rvec(c, C), &o)) continue;
                    V gv = MUL(o.g, o.v), w = MUL(o.g, gv), ok = AND(o.ok, _mm256_cmp_ps(w, eps, _CMP_GE_OQ));
                    gv = AND(gv, ok); w = AND(w, ok);
                    _mm256_storeu_si256(n, _mm256_add_epi32(_mm256_loadu_si256(n), _mm256_cvtps_epi32(MUL(vn, MUL(gv, SUB(o.val, o.b))))));
                    _mm256_storeu_si256(d, _mm256_add_epi32(_mm256_loadu_si256(d), _mm256_cvtps_epi32(MUL(vd, w))));
                }
            }
            if (held >= 0) __atomic_store_n(locks + held * 16, 0, __ATOMIC_RELEASE);
        }
}

/* Lucas-Kanade for K frames. M has 8 extra columns on both sides (row stride C+16).
   out: 27 sums per frame; S: nq*nr*9 per frame. */
#define CQ 16
#define CR 24
API void lk(const uint8_t *im0, const int64_t *idx, int K, const double *t, const double *P6, const Geo *z,
            int N, const float *M, double *out, double *S, int odd, int mask) {
    const int L = z->L, C = z->C, C8 = C / 8 * 8, str = C + 16, nr = C / CR + 1;
    const V eps = S1(1e-6f), half = S1(.5f);
    V *acc = scratch(0, sizeof(V) * 9 * nr);
    for (int ib = 0; ib < L; ib += CQ)  /* block of rows: the static maps stay in cache for all K frames */
        for (int k = 0; k < K; k++) {
            if (odd >= 0 && ((ib / CQ + idx[k] + odd) & mask)) continue; /* intermediate passes: only some row blocks */
            const uint8_t *im = im0 + idx[k] * z->H * z->W;
            const double *P = P6 + 6 * idx[k];
            double fl = floor(t[idx[k]]), *O = out + 27 * k;
            float tf = (float)(t[idx[k]] - fl);
            int64_t m0 = ((int64_t)fl + ib - L / 2) % N;
            if (m0 < 0) m0 += N;
            int cell = -1;
            for (int i = ib; i < ib + CQ && i < L; i++) {
                int64_t m = m0 + i - ib;
                if (m >= N) m -= N;
                const float *Mm = M + 8 + m * str, *Mp = M + 8 + (m ? m - 1 : N - 1) * str, *Mn = M + 8 + (m + 1 < N ? m + 1 : 0) * str;
                float s = (i - L * .5f) / (L * .5f);
                V q0 = S1(i - tf - (float)P[2] * s), p1 = S1((float)P[1]), x0 = S1((float)(P[3] + P[5] * s)), p4 = S1((float)P[4]);
                int cl = (int)(i - tf < 0 ? 0 : i - tf) / CQ;
                if (cl != cell) {
                    if (cell >= 0)
                        for (int j = 0; j < nr * 9; j++) S[((size_t)k * (L / CQ + 1) + cell) * nr * 9 + j] += hsum(acc[j]);
                    memset(acc, 0, sizeof(V) * 9 * nr);
                    cell = cl;
                }
                V r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, x_0 = r0, x_1 = r0, x_2 = r0, y0 = r0, y1 = r0, y2 = r0;
                V b0 = r0, b1 = r0, d0 = r0, d1 = r0, c0 = r0, c1 = r0, c2 = r0;
                for (int c = 0; c < C8; c += 8) {
                    Px o;
                    V r = rvec(c, C);
                    if (!fetch(z, im, q0, p1, x0, p4, c, r, &o)) continue;
                    V e0 = AND(SUB(o.val, o.b), o.ok), mm = AND(LD(Mm + c), o.ok);
                    V mq = AND(MUL(half, SUB(LD(Mn + c), LD(Mp + c))), o.ok), mr = AND(MUL(half, SUB(LD(Mm + c + 1), LD(Mm + c - 1))), o.ok);
                    V *u = acc + 9 * (c / CR);
                    u[0] = ADD(u[0], AND(S1(1), o.ok));
                    u[1] = FMA(e0, e0, u[1]);
                    u[2] = FMA(e0, mm, u[2]);
                    u[3] = FMA(mm, mm, u[3]);
                    u[4] = FMA(e0, mq, u[4]);
                    u[5] = FMA(e0, mr, u[5]);
                    u[6] = FMA(mq, mq, u[6]);
                    u[7] = FMA(mr, mr, u[7]);
                    u[8] = FMA(mq, mr, u[8]);
                    V v = AND(o.v, _mm256_cmp_ps(MUL(MUL(o.g, o.g), o.v), eps, _CMP_GE_OQ));
                    V gm = MUL(o.g, mm), e = SUB(e0, gm), J0 = MUL(o.g, mq), J3 = MUL(o.g, mr), w0 = MUL(v, J0), w3 = MUL(v, J3);
                    V a = MUL(w0, J0), x = MUL(w0, J3), y = MUL(w3, J3), b = MUL(w0, e), d = MUL(w3, e), rr = MUL(r, r), ve = MUL(v, e0);
                    r0 = ADD(r0, a); r1 = FMA(a, r, r1); r2 = FMA(a, rr, r2);
                    x_0 = ADD(x_0, x); x_1 = FMA(x, r, x_1); x_2 = FMA(x, rr, x_2);
                    y0 = ADD(y0, y); y1 = FMA(y, r, y1); y2 = FMA(y, rr, y2);
                    b0 = ADD(b0, b); b1 = FMA(b, r, b1);
                    d0 = ADD(d0, d); d1 = FMA(d, r, d1);
                    c0 = FMA(ve, gm, c0); c1 = FMA(ve, e0, c1); c2 = FMA(MUL(v, gm), gm, c2);
                }
                double A[3][3] = {{hsum(r0), hsum(r1), hsum(r2)}, {hsum(x_0), hsum(x_1), hsum(x_2)}, {hsum(y0), hsum(y1), hsum(y2)}};
                for (int j = 0; j < 3; j++) { /* moments 1, r, s, r^2, rs, s^2 */
                    double *q = O + 6 * j;
                    q[0] += A[j][0]; q[1] += A[j][1]; q[2] += A[j][0] * s;
                    q[3] += A[j][2]; q[4] += A[j][1] * s; q[5] += A[j][0] * s * s;
                }
                double B0 = hsum(b0), D0 = hsum(d0);
                O[18] += B0; O[19] += hsum(b1); O[20] += B0 * s;
                O[21] += D0; O[22] += hsum(d1); O[23] += D0 * s;
                O[24] += hsum(c0); O[25] += hsum(c1); O[26] += hsum(c2);
            }
            if (cell >= 0)
                for (int j = 0; j < nr * 9; j++) S[((size_t)k * (L / CQ + 1) + cell) * nr * 9 + j] += hsum(acc[j]);
        }
}

static inline V clampv(V x, float hi) { return _mm256_min_ps(_mm256_max_ps(x, S1(0)), S1(hi)); }
static inline void strip_row(const Geo *z, const uint8_t *im, int i, int c0, int c1, float *o) {
    float ty[8], tx[8], tv[8];
    for (int c = c0; c < c1; c += 8) {
        size_t j = (size_t)i * z->C + c;
        if (c + 8 <= z->C) ST(o + c - c0, bil(im, z->W, clampv(LD(z->FY + j), z->H - 1.001f), clampv(LD(z->FX + j), z->W - 4)));
        else {
            for (int l = 0; l < 8; l++) { int q = c + l < z->C ? l : z->C - 1 - c; ty[l] = z->FY[j + q]; tx[l] = z->FX[j + q]; }
            ST(tv, bil(im, z->W, clampv(LD(ty), z->H - 1.001f), clampv(LD(tx), z->W - 4)));
            for (int l = 0; c + l < c1; l++) o[c + l - c0] = tv[l];
        }
    }
}

/* sum of K rectified strips: out L*C, plus the sum of squared deviations from B if sq */
API void strip_sum(const uint8_t *im0, const int64_t *idx, int K, const Geo *z, float *out, float *sq) {
    float *row = scratch(0, (z->C + 16) * 4);
    for (int k = 0; k < K; k++)
        for (int i = 0; i < z->L; i++) {
            strip_row(z, im0 + idx[k] * z->H * z->W, i, 0, z->C, row);
            float *o = out + (size_t)i * z->C;
            const float *b = z->B + (size_t)i * z->C;
            for (int c = 0; c < z->C; c++) o[c] += row[c];
            if (sq) for (int c = 0; c < z->C; c++) sq[(size_t)i * z->C + c] += (row[c] - b[c]) * (row[c] - b[c]);
        }
}

static inline int refl(int i, int n) { while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i; return i; }

/* strip minus B: Gaussian (1.5, .7), minus a double 41-row box along the groove, times wt.
   mode 0: float, all rows; 1: only (q - Gaussian), float; 2: int8, every second row, x32 */
API void strip_hp(const uint8_t *im, const Geo *z, const float *wt, const float *kq, int rq, const float *kr, int rr,
                  int mode, int c0, int c1, void *out) {
    enum { T = 192 };
    const int L = z->L, C = z->C, WT = T + 32, box = 41, hb = 20;
    float *a = scratch(0, (size_t)L * WT * 4 * 4), *g = a + (size_t)L * WT, *b1 = g + (size_t)L * WT, *b2 = b1 + (size_t)L * WT;
    float *tmp = scratch(1, (WT + 32) * 4 * 2);
    for (int ca = c0; ca < c1; ca += T) {
        int cb = ca + T < c1 ? ca + T : c1, la = ca - 8 < 0 ? 0 : ca - 8, lb = cb + 8 > C ? C : cb + 8, w = lb - la;
        for (int i = 0; i < L; i++) {
            float *o = a + (size_t)i * WT;
            const float *b = z->B + (size_t)i * C + la;
            strip_row(z, im, i, la, lb, o);
            for (int c = 0; c < w; c++) o[c] -= b[c];
        }
        for (int i = 0; i < L; i++) {
            float *o = g + (size_t)i * WT, *p = tmp + 16;
            const float *x = a + (size_t)i * WT;
            for (int c = 0; c < w; c++) p[c] = kq[0] * x[c];
            for (int d = 1; d <= rq; d++) {
                const float *u = a + (size_t)refl(i - d, L) * WT, *v = a + (size_t)refl(i + d, L) * WT;
                for (int c = 0; c < w; c++) p[c] += kq[d] * (u[c] + v[c]);
            }
            for (int d = 0; d < rr; d++) p[-1 - d] = p[d], p[w + d] = p[w - 1 - d];
            for (int c = 0; c < w; c++) o[c] = kr[0] * p[c];
            for (int d = 1; d <= rr; d++) for (int c = 0; c < w; c++) o[c] += kr[d] * (p[c - d] + p[c + d]);
        }
        int off = ca - la, n = cb - ca;
        if (mode == 1) {
            for (int i = 0; i < L; i++) for (int c = 0; c < n; c++)
                ((float *)out)[(size_t)i * (c1 - c0) + ca - c0 + c] = a[(size_t)i * WT + off + c] - g[(size_t)i * WT + off + c];
            continue;
        }
        for (int pass = 0; pass < 2; pass++) {
            const float *x = pass ? b1 : g;
            float *o = pass ? b2 : b1, *s = tmp;
            memset(s, 0, w * 4);
            for (int d = -hb; d <= hb; d++) { const float *u = x + (size_t)refl(d, L) * WT; for (int c = 0; c < w; c++) s[c] += u[c]; }
            for (int i = 0; i < L; i++) {
                float *q = o + (size_t)i * WT;
                const float *u = x + (size_t)refl(i + hb + 1, L) * WT, *v = x + (size_t)refl(i - hb, L) * WT;
                for (int c = 0; c < w; c++) { q[c] = s[c] * (1.f / box); s[c] += u[c] - v[c]; }
            }
        }
        for (int i = 0; i < L; i += mode == 2 ? 2 : 1) {
            const float *x = g + (size_t)i * WT + off, *y = b2 + (size_t)i * WT + off, *w_ = wt + (size_t)i * C + ca;
            if (mode == 0) {
                float *o = (float *)out + (size_t)i * (c1 - c0) + ca - c0;
                for (int c = 0; c < n; c++) o[c] = (x[c] - y[c]) * w_[c];
            } else {
                int8_t *o = (int8_t *)out + (size_t)(i / 2) * (c1 - c0) + ca - c0;
                for (int c = 0; c < n; c++) { float q = (x[c] - y[c]) * w_[c] * 32; o[c] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q); }
            }
        }
    }
}

/* Gaussian of the mosaic: rows wrap, columns repeat the edge; rows m0..m1, output padded by 8 */
API void smooth(const float *M, int N, int C, const float *kq, int rq, const float *kr, int rr, float *out, int m0, int m1) {
    float *p = (float *)scratch(0, (C + 32) * 4) + 16;
    for (int m = m0; m < m1; m++) {
        const float *x = M + (size_t)m * C;
        for (int c = 0; c < C; c++) p[c] = kq[0] * x[c];
        for (int d = 1; d <= rq; d++) {
            const float *u = M + (size_t)((m - d + N) % N) * C, *v = M + (size_t)((m + d) % N) * C;
            for (int c = 0; c < C; c++) p[c] += kq[d] * (u[c] + v[c]);
        }
        for (int d = 0; d < rr; d++) p[-1 - d] = p[0], p[C + d] = p[C - 1];
        float *o = out + (size_t)m * (C + 16) + 8;
        for (int c = 0; c < C; c++) o[c] = kr[0] * p[c];
        for (int d = 1; d <= rr; d++) for (int c = 0; c < C; c++) o[c] += kr[d] * (p[c - d] + p[c + d]);
        for (int d = 0; d < 8; d++) o[-1 - d] = o[0], o[C + d] = o[C - 1];
    }
}

/* ------------------------------------------------ Fourier: powers of two, 8 series at once */
#define NTW 4096
static float TWR[NTW], TWI[NTW];
API void init(void) {
    for (int k = 0; k < NTW; k++) TWR[k] = (float)cos(2 * M_PI * k / NTW), TWI[k] = (float)-sin(2 * M_PI * k / NTW);
}
#define CM(ar, ai, wr, wi, r, i) r = FNMA(ai, wi, MUL(ar, wr)), i = FMA(ai, wr, MUL(ar, wi))
/* x (re, im) -> result in x; y is a spare buffer. Inverse: swap re and im. */
static void fftv(V *xr, V *xi, V *yr, V *yi, int n) {
    V *ar = xr, *ai = xi, *br = yr, *bi = yi, *t;
    int s = 1;
    for (int l = n; l > 1;) {
        int st = NTW / l;
        if (l % 4 == 0) {
            int m = l / 4;
            for (int p = 0; p < m; p++) {
                V w1r = S1(TWR[p * st]), w1i = S1(TWI[p * st]), w2r = S1(TWR[2 * p * st]), w2i = S1(TWI[2 * p * st]), w3r = S1(TWR[3 * p * st]), w3i = S1(TWI[3 * p * st]);
                for (int q = 0; q < s; q++) {
                    int a = q + s * p, b = a + s * m, c = b + s * m, d = c + s * m, o = q + 4 * s * p;
                    V pr = ADD(ar[a], ar[c]), pi = ADD(ai[a], ai[c]), mr = SUB(ar[a], ar[c]), mi = SUB(ai[a], ai[c]);
                    V qr = ADD(ar[b], ar[d]), qi = ADD(ai[b], ai[d]), nr = SUB(ar[b], ar[d]), ni = SUB(ai[b], ai[d]);
                    V r, i, ur, ui;
                    br[o] = ADD(pr, qr); bi[o] = ADD(pi, qi);
                    ur = ADD(mr, ni); ui = SUB(mi, nr); CM(ur, ui, w1r, w1i, r, i); br[o + s] = r; bi[o + s] = i;
                    ur = SUB(pr, qr); ui = SUB(pi, qi); CM(ur, ui, w2r, w2i, r, i); br[o + 2 * s] = r; bi[o + 2 * s] = i;
                    ur = SUB(mr, ni); ui = ADD(mi, nr); CM(ur, ui, w3r, w3i, r, i); br[o + 3 * s] = r; bi[o + 3 * s] = i;
                }
            }
            s *= 4; l /= 4;
        } else {
            int m = l / 2;
            for (int p = 0; p < m; p++) {
                V wr = S1(TWR[p * st]), wi = S1(TWI[p * st]);
                for (int q = 0; q < s; q++) {
                    int a = q + s * p, b = a + s * m, o = q + 2 * s * p;
                    V ur = SUB(ar[a], ar[b]), ui = SUB(ai[a], ai[b]), r, i;
                    br[o] = ADD(ar[a], ar[b]); bi[o] = ADD(ai[a], ai[b]);
                    CM(ur, ui, wr, wi, r, i); br[o + s] = r; bi[o + s] = i;
                }
            }
            s *= 2; l /= 2;
        }
        t = ar; ar = br; br = t; t = ai; ai = bi; bi = t;
    }
    if (ar != xr) memcpy(xr, ar, n * sizeof(V)), memcpy(xi, ai, n * sizeof(V));
}

/* Phase correlation of two n0*w patches. r(k) = sum a(q+k) b(q), k = -h2..h2-1 rows and -sr..sr-1 columns, added to out.
   bytes: int8 input, otherwise float. n, m: transform sizes (powers of 2); nk: number of cross-groove frequencies used. */
API void paircorr(int bytes, const void *a_, const void *b_, int str, int n0, int w, int n, int m, int nk, const float *wq, const float *wr,
                  int h2, int sr, float *out) {
    int N8 = (nk + 7) / 8 * 8;
    V *sc = scratch(2, sizeof(V) * (4 * (m > n ? m : n) + 8)), *xr = sc, *xi = xr + (m > n ? m : n), *yr = xi + (m > n ? m : n), *yi = yr + (m > n ? m : n);
    float *F = scratch(3, (size_t)n * N8 * 4 * 4), *Ar = F, *Ai = Ar + (size_t)n * N8, *Br = Ai + (size_t)n * N8, *Bi = Br + (size_t)n * N8;
    memset(F, 0, (size_t)n * N8 * 4 * 4);
    for (int i = 0; i < n0; i += 8) {
        float *R = (float *)xr, *J = (float *)xi;
        memset(xr, 0, sizeof(V) * m); memset(xi, 0, sizeof(V) * m);
        for (int l = 0; l < 8 && i + l < n0; l++) {
            float g = wq[i + l];
            if (bytes) {
                const int8_t *a = (const int8_t *)a_ + (size_t)(i + l) * str, *b = (const int8_t *)b_ + (size_t)(i + l) * str;
                for (int c = 0; c < w; c++) R[c * 8 + l] = a[c] * g, J[c * 8 + l] = b[c] * g;
            } else {
                const float *a = (const float *)a_ + (size_t)(i + l) * str, *b = (const float *)b_ + (size_t)(i + l) * str;
                for (int c = 0; c < w; c++) R[c * 8 + l] = a[c] * g * wr[c], J[c * 8 + l] = b[c] * g * wr[c];
            }
        }
        fftv(xr, xi, yr, yi, m); /* a + i*b together: two real signals in one transform */
        for (int l = 0; l < 8 && i + l < n0; l++)
            for (int k = 0; k < nk; k++) {
                int e = ((m - k) & (m - 1)) * 8 + l, f = k * 8 + l;
                size_t o = (size_t)(i + l) * N8 + k;
                Ar[o] = R[f] + R[e]; Ai[o] = J[f] - J[e]; Br[o] = J[f] + J[e]; Bi[o] = R[e] - R[f];
            }
    }
    double sum = 0;
    for (int k = 0; k < N8; k += 8) {
        for (int i = 0; i < n; i++) xr[i] = LD(Ar + (size_t)i * N8 + k), xi[i] = LD(Ai + (size_t)i * N8 + k);
        fftv(xr, xi, yr, yi, n);
        for (int i = 0; i < n; i++) ST(Ar + (size_t)i * N8 + k, xr[i]), ST(Ai + (size_t)i * N8 + k, xi[i]);
        for (int i = 0; i < n; i++) xr[i] = LD(Br + (size_t)i * N8 + k), xi[i] = LD(Bi + (size_t)i * N8 + k);
        fftv(xr, xi, yr, yi, n);
        V s = S1(0);
        for (int i = 0; i < n; i++) {
            V ar = LD(Ar + (size_t)i * N8 + k), ai = LD(Ai + (size_t)i * N8 + k);
            V r = FMA(ai, xi[i], MUL(ar, xr[i])), q = FNMA(ar, xi[i], MUL(ai, xr[i])), g = _mm256_sqrt_ps(FMA(r, r, MUL(q, q)));
            ST(Ar + (size_t)i * N8 + k, r); ST(Ai + (size_t)i * N8 + k, q); ST(Br + (size_t)i * N8 + k, g);
            s = ADD(s, g);
        }
        sum += hsum(s);
    }
    V mean = S1((float)(sum / ((double)n * nk)) + 1e-12f);
    float *cs = (float *)yr; /* factors only for the column shifts we need */
    for (int k = 0; k < N8; k += 8) {
        for (int i = 0; i < n; i++) {
            V g = _mm256_div_ps(S1(1), ADD(LD(Br + (size_t)i * N8 + k), mean));
            xi[i] = MUL(LD(Ar + (size_t)i * N8 + k), g); xr[i] = MUL(LD(Ai + (size_t)i * N8 + k), g); /* re<->im: inverse */
        }
        fftv(xr, xi, yr, yi, n);
        for (int i = -h2; i < h2; i++) ST(Ar + (size_t)(i + h2) * N8 + k, xi[(i + n) & (n - 1)]), ST(Ai + (size_t)(i + h2) * N8 + k, xr[(i + n) & (n - 1)]);
    }
    for (int j = -sr; j < sr; j++) {
        for (int k = 0; k < N8; k++) {
            int p = (int)(((int64_t)(j + m) * k * (NTW / m)) & (NTW - 1));
            float u = k == 0 ? 1.f : k < nk ? 2.f : 0.f;
            cs[k] = u * TWR[p] / ((float)n * m); cs[N8 + k] = u * TWI[p] / ((float)n * m); /* exp(+i): re = r*cos + im*TWI */
        }
        for (int i = 0; i < 2 * h2; i++) {
            V s = S1(0);
            const float *r = Ar + (size_t)i * N8, *q = Ai + (size_t)i * N8;
            for (int k = 0; k < N8; k += 8) s = FMA(LD(q + k), LD(cs + N8 + k), FMA(LD(r + k), LD(cs + k), s));
            out[(size_t)i * 2 * sr + j + sr] += hsum(s);
        }
    }
}

/* Gaussian of any width: along rows wrapping or repeating the edge, across always repeating the edge. */
API void gauss2(const float *M, int N, int C, const float *kq, int rq, const float *kr, int rr, int wrap, float *out, int m0, int m1) {
    float *p = (float *)scratch(0, (C + 2 * rr + 16) * 4) + rr;
    for (int ca = 0; ca < C; ca += 128) { /* narrow strips: the whole window stays in cache */
        int w = (C - ca < 128 ? C - ca : 128);
        for (int m = m0; m < m1; m++) {
            const float *x = M + (size_t)m * C + ca;
            float t[128];
            for (int c = 0; c < w; c++) t[c] = kq[0] * x[c];
            for (int d = 1; d <= rq; d++) {
                int a = m - d, b = m + d;
                if (wrap) a = ((a % N) + N) % N, b %= N; else a = a < 0 ? 0 : a, b = b >= N ? N - 1 : b;
                const float *u = M + (size_t)a * C + ca, *v = M + (size_t)b * C + ca;
                float k = kq[d];
                for (int c = 0; c < w; c++) t[c] += k * (u[c] + v[c]);
            }
            memcpy(out + (size_t)m * C + ca, t, w * 4);
        }
    }
    for (int m = m0; m < m1; m++) {
        float *o = out + (size_t)m * C;
        memcpy(p, o, C * 4);
        for (int d = 0; d < rr; d++) p[-1 - d] = p[0], p[C + d] = p[C - 1];
        for (int c = 0; c < C; c++) o[c] = kr[0] * p[c];
        for (int d = 1; d <= rr; d++) { float k = kr[d]; const float *u = p - d, *v = p + d; for (int c = 0; c < C; c++) o[c] += k * (u[c] + v[c]); }
    }
}
