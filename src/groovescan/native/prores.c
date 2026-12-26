/* Luma decoder for Apple ProRes 422 (progressive frames): only the slices covering the requested area.
   Output: 8 bits, transposed if needed. Bit order and tables follow SMPTE RDD 36. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
static const uint8_t SCAN[64] = {0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28, 29, 22, 15, 23, 30, 31,
                                 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58, 59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
static const uint8_t DCB[7] = {0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70};
static const uint8_t RCB[16] = {0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C};
static const uint8_t LCB[10] = {0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C};
static float COS[8][8];
API void prores_init(void) {
    for (int x = 0; x < 8; x++) for (int u = 0; u < 8; u++) COS[u][x] = (float)(cos((2 * x + 1) * u * M_PI / 16) * (u ? .5 : .5 / sqrt(2)));
}
static inline int be16(const uint8_t *p) { return p[0] << 8 | p[1]; }
typedef struct { const uint8_t *p; int64_t pos, end; } Bits;
static inline uint32_t peek(const Bits *b) { /* next 32 bits; zeros past the end */
    int64_t by = b->pos >> 3, last = b->end >> 3;
    uint64_t v = 0;
    if (by + 8 <= last) { memcpy(&v, b->p + by, 8); v = __builtin_bswap64(v); }
    else for (int i = 0; i < 8; i++) v = v << 8 | (by + i < last ? b->p[by + i] : 0);
    return (uint32_t)(v << (b->pos & 7) >> 32);
}
static inline int code(Bits *b, unsigned cb) {
    int sw = cb & 3, rice = cb >> 5, ex = cb >> 2 & 7;
    uint32_t v = peek(b);
    int q = v ? __builtin_clz(v) : 32;
    if (q > sw) {
        int n = ex - sw + (q << 1);
        if (n > 31) return -1;
        b->pos += n;
        return (int)(v >> (32 - n)) - (1 << ex) + ((sw + 1) << rice);
    }
    b->pos += q + 1 + rice;
    return rice ? (q << rice) + (int)(v << (q + 1) >> (32 - rice)) : q;
}

/* 8x8 block: coefficients -> pixels on the 10-bit scale */
static void idct(const float *in, float *out) {
    __m256 t[8], r[8];
    for (int v = 0; v < 8; v++) { /* rows: along x */
        __m256 s = _mm256_setzero_ps();
        for (int u = 0; u < 8; u++) if (in[v * 8 + u] != 0) s = _mm256_fmadd_ps(_mm256_set1_ps(in[v * 8 + u]), _mm256_loadu_ps(COS[u]), s);
        t[v] = s;
    }
    for (int y = 0; y < 8; y++) {
        __m256 s = _mm256_setzero_ps();
        for (int v = 0; v < 8; v++) s = _mm256_fmadd_ps(_mm256_set1_ps(COS[v][y]), t[v], s);
        r[y] = s;
        _mm256_storeu_ps(out + 8 * y, r[y]);
    }
}

/* Returns 0 on success. Pixel (x, y) of the area goes to out[x*stx + y*sty], which expresses rotation and transposition. lut: 1024 10-bit values -> 8 bits. */
API int prores_luma(const uint8_t *buf, int64_t size, int cx, int cy, int cw, int ch, int64_t stx, int64_t sty, const uint8_t *lut, uint8_t *out) {
    if (size < 40 || memcmp(buf + 4, "icpf", 4)) return -1;
    const uint8_t *h = buf + 8, *end = buf + size;
    int hs = be16(h), W = be16(h + 8), H = be16(h + 10);
    if ((h[12] >> 2 & 3) != 0) return -2; /* interlaced */
    float qm[64];
    for (int i = 0; i < 64; i++) qm[i] = h[19] & 2 ? h[20 + i] : 4;
    const uint8_t *p = h + hs;
    int ph = p[0] >> 3, lw = p[7] >> 4, mw = (W + 15) >> 4, mh = (H + 15) >> 4;
    if (p[7] & 15) return -3;
    int per = 0;
    for (int x = 0; x < mw;) { int n = 1 << lw; while (mw - x < n) n >>= 1; x += n; per++; }
    const uint8_t *ix = p + ph, *d = ix + 2 * (size_t)per * mh;
    for (int my = 0; my < mh; my++)
        for (int mx = 0; mx < mw;) {
            int n = 1 << lw;
            while (mw - mx < n) n >>= 1;
            int sz = be16(ix), x0 = mx * 16, y0 = my * 16;
            const uint8_t *s = d;
            ix += 2; d += sz; mx += n;
            if (d > end) return -4;
            if (y0 + 16 <= cy || y0 >= cy + ch || x0 + n * 16 <= cx || x0 >= cx + cw) continue;
            int sh = s[0] >> 3, q = s[1] < 1 ? 1 : s[1] > 224 ? 224 : s[1], nb = n * 4, lb = __builtin_ctz(nb);
            if (q > 128) q = (q - 96) << 2;
            _Alignas(32) float co[32][64];
            memset(co, 0, sizeof(float) * 64 * nb);
            Bits b = {s + sh, 0, (int64_t)be16(s + 2) * 8};
            int c = code(&b, 0xB8), dc = (c >> 1) ^ -(c & 1), sg = 0;
            co[0][0] = dc;
            c = 5;
            for (int i = 1; i < nb; i++) {
                c = code(&b, DCB[c < 6 ? c : 6]);
                if (c < 0) return -5;
                if (c) sg ^= -(c & 1); else sg = 0;
                dc += (((c + 1) >> 1) ^ sg) - sg;
                co[i][0] = dc;
            }
            int run = 4, lev = 2;
            for (int pos = nb - 1;;) {
                int64_t left = b.end - b.pos;
                if (left <= 0 || (left < 32 && !peek(&b))) break;
                run = code(&b, RCB[run < 15 ? run : 15]);
                if (run < 0) return -6;
                pos += run + 1;
                if (pos >= nb * 64) return -7;
                lev = code(&b, LCB[lev < 9 ? lev : 9]);
                if (lev < 0) return -8;
                lev++;
                int neg = peek(&b) >> 31;
                b.pos++;
                co[pos & (nb - 1)][SCAN[pos >> lb]] = neg ? -lev : lev;
            }
            for (int i = 0; i < nb; i++) {
                int bx = x0 + (i >> 2) * 16 + (i & 1) * 8, by = y0 + (i >> 1 & 1) * 8;
                if (bx + 8 <= cx || bx >= cx + cw || by + 8 <= cy || by >= cy + ch) continue;
                float px[64];
                for (int k = 0; k < 64; k++) co[i][k] *= qm[k] * q;
                idct(co[i], px);
                for (int y = 0; y < 8; y++) {
                    int oy = by + y - cy;
                    if (oy < 0 || oy >= ch) continue;
                    for (int x = 0; x < 8; x++) {
                        int ox = bx + x - cx;
                        if (ox < 0 || ox >= cw) continue;
                        float f = px[y * 8 + x] * (1.f / 4) + 512.5f;
                        int v = f < 4 ? 4 : f > 1019 ? 1019 : (int)f;
                        out[ox * stx + oy * sty] = lut[v];
                    }
                }
            }
        }
    return 0;
}
