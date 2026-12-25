/*
 * Matched 2x4 Register-Blocked NEON-Intrinsics C baseline for ivreg2-silicon.
 *
 * Implements the EXACT SAME micro-architecture as silicon/kernel_ivreg2.py:
 *   - 2x4 register-blocked 16-accumulator NEON FP64 SYRK kernel for Gram G = W'W and tiled HC meat
 *   - 4-column unrolled cluster score accumulation [L x G_cl]
 *   - Column-order NEON residuals (vfmsq_f64) for BOTH 2SLS and LIML
 *   - Aligned timer boundary: workspace allocation occurs BEFORE t_start (matching silicon_ivreg2)
 *   - Full input validation (fstat, overflow, alignment, cluster bounds, non-finite & singularity guards)
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach/mach_time.h>

#define MAGIC_U64 0x3130305649533243ULL /* "C2SIV001" little-endian */
#define TILE_B 512

/* Exact 95th percentiles of chi-square(df) for df = 1..64 (verified vs scipy.stats.chi2.ppf) */
static const double CHI2_95[65] = {
    0.0,
    3.8414588206941205,  5.9914645471079799,  7.8147279032511765,  9.4877290367811540,
    11.070497693516351,  12.591587243743977,  14.067140449340167,  15.507313055865453,
    16.918977604620444,  18.307038053275146,  19.675137572682495,  21.026069817483069,
    22.362032494826938,  23.684791304840580,  24.995790139728619,  26.296227604864242,
    27.587111638275328,  28.869299430392633,  30.143527205646144,  31.410432844230925,
    32.670573340917308,  33.924438471443807,  35.172461626908039,  36.415028501807299,
    37.652484133482766,  38.885138659830019,  40.113272069413625,  41.337138151427403,
    42.556967804292661,  43.772971825742161,  44.985343280365136,  46.194259520278486,
    47.399883919080906,  48.602367367294164,  49.801849568201831,  50.998460165710611,
    52.192319730102902,  53.383540622969313,  54.572227758941743,  55.758479278887023,
    56.942387146824089,  58.124037680868035,  59.303512026899796,  60.480886582336446,
    61.656233376279566,  62.829620411408158,  64.001111972218027,  65.170768903569822,
    66.338648862968796,  67.504806549541200,  68.669293912285781,  69.832160339848144,
    70.993452833782271,  72.153216167023089,  73.311493029083238,  74.468324159309361,
    75.623748469376054,  76.777803156061495,  77.930523805230422,  79.081944487848745,
    80.232097848762720,  81.381015188899113,  82.528726541471798,  83.675260742720965
};

/* Bit-exact IEEE-754 classification that remains active even under -ffast-math */
static inline uint64_t f64_to_bits(double x) {
    volatile double vx = x;
    double tmp = vx;
    uint64_t bits;
    memcpy(&bits, &tmp, sizeof(bits));
    return bits;
}

static inline int f64_is_finite(double x) {
    return ((f64_to_bits(x) >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline int f64_is_nan(double x) {
    uint64_t bits = f64_to_bits(x);
    return ((bits >> 52) & 0x7FFULL) == 0x7FFULL && (bits & 0x000FFFFFFFFFFFFFULL) != 0ULL;
}

static inline double f64_from_bits(uint64_t bits) {
    double x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

static inline int f64_is_neg(double x) {
    return (f64_to_bits(x) >> 63) != 0ULL;
}

static void print_kv_f64(const char *key, double val) {
    if (!f64_is_finite(val)) {
        if (f64_is_nan(val)) {
            printf("%s=nan\n", key);
        } else {
            printf("%s=%s\n", key, f64_is_neg(val) ? "-inf" : "inf");
        }
    } else {
        printf("%s=%.16e\n", key, val);
    }
}

static void print_vec_f64(const char *prefix, const double *v, uint64_t n) {
    for (uint64_t k = 0; k < n; k++) {
        if (!f64_is_finite(v[k])) {
            if (f64_is_nan(v[k])) {
                printf("%s_%llu=nan\n", prefix, (unsigned long long)k);
            } else {
                printf("%s_%llu=%s\n", prefix, (unsigned long long)k, f64_is_neg(v[k]) ? "-inf" : "inf");
            }
        } else {
            printf("%s_%llu=%.16e\n", prefix, (unsigned long long)k, v[k]);
        }
    }
}

static double safe_sqrt(double v) {
    if (!f64_is_finite(v) || v < 0.0) {
        exit(6);
    }
    return sqrt(v);
}

static double chi2_crit_95(uint64_t df) {
    if (df >= 1 && df <= 64) {
        return CHI2_95[df];
    }
    double d = (double)df;
    double c = 1.0 - 2.0 / (9.0 * d) + 1.6448536269514722 * sqrt(2.0 / (9.0 * d));
    return d * c * c * c;
}

static void mat_zero(double *a, size_t n) {
    memset(a, 0, n * sizeof(double));
}

/* 4-accumulator 8-double unrolled NEON FP64 dot product (matches _neon_dot4) */
static inline double neon_dot4(const double * restrict pa, const double * restrict pb, uint64_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(pa + i + 0), vld1q_f64(pb + i + 0));
        acc1 = vfmaq_f64(acc1, vld1q_f64(pa + i + 2), vld1q_f64(pb + i + 2));
        acc2 = vfmaq_f64(acc2, vld1q_f64(pa + i + 4), vld1q_f64(pb + i + 4));
        acc3 = vfmaq_f64(acc3, vld1q_f64(pa + i + 6), vld1q_f64(pb + i + 6));
    }
    if (i < n) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(pa + i + 0), vld1q_f64(pb + i + 0));
        acc1 = vfmaq_f64(acc1, vld1q_f64(pa + i + 2), vld1q_f64(pb + i + 2));
    }
    float64x2_t sum = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    return vaddvq_f64(sum);
}

/* 2x4 register-blocked 16-accumulator NEON FP64 symmetric Gram tile (matches _neon_syrk_tile) */
static void neon_syrk_tile(
    const double * restrict base,
    uint64_t col_stride,
    uint64_t M,
    uint64_t blen,
    double * restrict out
) {
    uint64_t a = 0;
    for (; a + 2 <= M; a += 2) {
        const double *pa0 = base + a * col_stride;
        const double *pa1 = pa0 + col_stride;
        double *row0 = out + a * M;
        double *row1 = row0 + M;

        /* 2x2 diagonal corner */
        row0[a]     += neon_dot4(pa0, pa0, blen);
        row0[a + 1] += neon_dot4(pa0, pa1, blen);
        row1[a + 1] += neon_dot4(pa1, pa1, blen);

        uint64_t b = a + 2;
        for (; b + 4 <= M; b += 4) {
            const double *pb0 = base + b * col_stride;
            const double *pb1 = pb0 + col_stride;
            const double *pb2 = pb1 + col_stride;
            const double *pb3 = pb2 + col_stride;

            float64x2_t c00_a = vdupq_n_f64(0.0), c00_b = vdupq_n_f64(0.0);
            float64x2_t c01_a = vdupq_n_f64(0.0), c01_b = vdupq_n_f64(0.0);
            float64x2_t c02_a = vdupq_n_f64(0.0), c02_b = vdupq_n_f64(0.0);
            float64x2_t c03_a = vdupq_n_f64(0.0), c03_b = vdupq_n_f64(0.0);
            float64x2_t c10_a = vdupq_n_f64(0.0), c10_b = vdupq_n_f64(0.0);
            float64x2_t c11_a = vdupq_n_f64(0.0), c11_b = vdupq_n_f64(0.0);
            float64x2_t c12_a = vdupq_n_f64(0.0), c12_b = vdupq_n_f64(0.0);
            float64x2_t c13_a = vdupq_n_f64(0.0), c13_b = vdupq_n_f64(0.0);

            for (uint64_t i = 0; i < blen; i += 4) {
                float64x2_t a0_lo = vld1q_f64(pa0 + i);
                float64x2_t a0_hi = vld1q_f64(pa0 + i + 2);
                float64x2_t a1_lo = vld1q_f64(pa1 + i);
                float64x2_t a1_hi = vld1q_f64(pa1 + i + 2);

                float64x2_t b0_lo = vld1q_f64(pb0 + i);
                float64x2_t b0_hi = vld1q_f64(pb0 + i + 2);
                c00_a = vfmaq_f64(c00_a, a0_lo, b0_lo);
                c00_b = vfmaq_f64(c00_b, a0_hi, b0_hi);
                c10_a = vfmaq_f64(c10_a, a1_lo, b0_lo);
                c10_b = vfmaq_f64(c10_b, a1_hi, b0_hi);

                float64x2_t b1_lo = vld1q_f64(pb1 + i);
                float64x2_t b1_hi = vld1q_f64(pb1 + i + 2);
                c01_a = vfmaq_f64(c01_a, a0_lo, b1_lo);
                c01_b = vfmaq_f64(c01_b, a0_hi, b1_hi);
                c11_a = vfmaq_f64(c11_a, a1_lo, b1_lo);
                c11_b = vfmaq_f64(c11_b, a1_hi, b1_hi);

                float64x2_t b2_lo = vld1q_f64(pb2 + i);
                float64x2_t b2_hi = vld1q_f64(pb2 + i + 2);
                c02_a = vfmaq_f64(c02_a, a0_lo, b2_lo);
                c02_b = vfmaq_f64(c02_b, a0_hi, b2_hi);
                c12_a = vfmaq_f64(c12_a, a1_lo, b2_lo);
                c12_b = vfmaq_f64(c12_b, a1_hi, b2_hi);

                float64x2_t b3_lo = vld1q_f64(pb3 + i);
                float64x2_t b3_hi = vld1q_f64(pb3 + i + 2);
                c03_a = vfmaq_f64(c03_a, a0_lo, b3_lo);
                c03_b = vfmaq_f64(c03_b, a0_hi, b3_hi);
                c13_a = vfmaq_f64(c13_a, a1_lo, b3_lo);
                c13_b = vfmaq_f64(c13_b, a1_hi, b3_hi);
            }

            row0[b + 0] += vaddvq_f64(vaddq_f64(c00_a, c00_b));
            row0[b + 1] += vaddvq_f64(vaddq_f64(c01_a, c01_b));
            row0[b + 2] += vaddvq_f64(vaddq_f64(c02_a, c02_b));
            row0[b + 3] += vaddvq_f64(vaddq_f64(c03_a, c03_b));
            row1[b + 0] += vaddvq_f64(vaddq_f64(c10_a, c10_b));
            row1[b + 1] += vaddvq_f64(vaddq_f64(c11_a, c11_b));
            row1[b + 2] += vaddvq_f64(vaddq_f64(c12_a, c12_b));
            row1[b + 3] += vaddvq_f64(vaddq_f64(c13_a, c13_b));
        }

        for (; b < M; b++) {
            const double *pb = base + b * col_stride;
            row0[b] += neon_dot4(pa0, pb, blen);
            row1[b] += neon_dot4(pa1, pb, blen);
        }
    }
    if (a < M) {
        const double *pa0 = base + a * col_stride;
        out[a * M + a] += neon_dot4(pa0, pa0, blen);
    }
}

/* Column-order NEON residual u = y - sum_k beta[k] * X[k], returning RSS = u'u */
static double compute_residual_neon(
    const double * restrict y,
    const double * restrict X_base,
    const double * restrict beta,
    uint64_t K_cols,
    uint64_t N_stride,
    double * restrict u_out
) {
    for (uint64_t i = 0; i < N_stride; i += 4) {
        vst1q_f64(u_out + i,     vld1q_f64(y + i));
        vst1q_f64(u_out + i + 2, vld1q_f64(y + i + 2));
    }
    for (uint64_t k = 0; k < K_cols; k++) {
        float64x2_t bk = vdupq_n_f64(beta[k]);
        const double *xk = X_base + k * N_stride;
        for (uint64_t i = 0; i < N_stride; i += 4) {
            float64x2_t u0 = vld1q_f64(u_out + i);
            float64x2_t u1 = vld1q_f64(u_out + i + 2);
            u0 = vfmsq_f64(u0, vld1q_f64(xk + i), bk);
            u1 = vfmsq_f64(u1, vld1q_f64(xk + i + 2), bk);
            vst1q_f64(u_out + i,     u0);
            vst1q_f64(u_out + i + 2, u1);
        }
    }
    return neon_dot4(u_out, u_out, N_stride);
}

/* C(r x c) = A(r x m) * B(m x c) */
static void mat_mul(const double * restrict A, const double * restrict B, double * restrict C, uint64_t r, uint64_t m, uint64_t c) {
    for (uint64_t i = 0; i < r; i++) {
        for (uint64_t j = 0; j < c; j++) {
            double s = 0.0;
            for (uint64_t k = 0; k < m; k++) {
                s += A[i * m + k] * B[k * c + j];
            }
            C[i * c + j] = s;
        }
    }
}

/* C(r x c) = A'(r x m) * B(m x c) where A is (m x r) */
static void mat_tmul(const double * restrict A, const double * restrict B, double * restrict C, uint64_t m, uint64_t r, uint64_t c) {
    for (uint64_t i = 0; i < r; i++) {
        for (uint64_t j = 0; j < c; j++) {
            double s = 0.0;
            for (uint64_t k = 0; k < m; k++) {
                s += A[k * r + i] * B[k * c + j];
            }
            C[i * c + j] = s;
        }
    }
}

/* C(r x c) = A(r x m) * B'(m x c) where B is (c x m) */
static void mat_mult(const double * restrict A, const double * restrict B, double * restrict C, uint64_t r, uint64_t m, uint64_t c) {
    for (uint64_t i = 0; i < r; i++) {
        for (uint64_t j = 0; j < c; j++) {
            double s = 0.0;
            for (uint64_t k = 0; k < m; k++) {
                s += A[i * m + k] * B[j * m + k];
            }
            C[i * c + j] = s;
        }
    }
}

/* y(r) = A(r x c) * x(c) */
static void mat_vec(const double * restrict A, const double * restrict x, double * restrict y, uint64_t r, uint64_t c) {
    for (uint64_t i = 0; i < r; i++) {
        double s = 0.0;
        for (uint64_t j = 0; j < c; j++) {
            s += A[i * c + j] * x[j];
        }
        y[i] = s;
    }
}

/* Invert dense n x n matrix A into Ainv via Gauss-Jordan with partial pivoting & scale-aware threshold */
static int mat_inv(const double *A, double *Ainv, uint64_t n, double *aug) {
    uint64_t w = 2 * n;
    double max_abs = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = 0; j < n; j++) {
            double aij = A[i * n + j];
            if (!f64_is_finite(aij)) return -1;
            double v = fabs(aij);
            if (v > max_abs) max_abs = v;
            aug[i * w + j] = aij;
            aug[i * w + n + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    if (!f64_is_finite(max_abs) || max_abs <= 1e-300) {
        return -1;
    }
    double piv_thresh = max_abs * 1e-12;
    for (uint64_t col = 0; col < n; col++) {
        uint64_t piv = col;
        double maxv = fabs(aug[col * w + col]);
        for (uint64_t r = col + 1; r < n; r++) {
            double v = fabs(aug[r * w + col]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (!f64_is_finite(maxv) || maxv < piv_thresh) {
            return -1;
        }
        if (piv != col) {
            for (uint64_t j = 0; j < w; j++) {
                double tmp = aug[col * w + j];
                aug[col * w + j] = aug[piv * w + j];
                aug[piv * w + j] = tmp;
            }
        }
        double inv_p = 1.0 / aug[col * w + col];
        for (uint64_t j = col; j < w; j++) {
            aug[col * w + j] *= inv_p;
        }
        for (uint64_t r = 0; r < n; r++) {
            if (r == col) continue;
            double f = aug[r * w + col];
            if (f == 0.0) continue;
            for (uint64_t j = col; j < w; j++) {
                aug[r * w + j] -= f * aug[col * w + j];
            }
        }
    }
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = 0; j < n; j++) {
            Ainv[i * n + j] = aug[i * w + n + j];
        }
    }
    return 0;
}

/* Cholesky factorization E = L * L' (lower triangular L, n x n) */
static int cholesky_lower(const double *E, double *L, uint64_t n) {
    mat_zero(L, n * n);
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = 0; j <= i; j++) {
            double s = E[i * n + j];
            for (uint64_t k = 0; k < j; k++) {
                s -= L[i * n + k] * L[j * n + k];
            }
            if (i == j) {
                if (!f64_is_finite(s) || s <= 0.0) return -1;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return 0;
}

/* Smallest generalized eigenvalue of E0 v = lam E1 v (E0, E1 symmetric n x n, E1 SPD) */
static int smallest_gen_eig(const double *E0, const double *E1, uint64_t n, double *scratch, double *out_lam) {
    double *L1 = scratch;
    double *L1inv = L1 + n * n;
    double *tmp = L1inv + n * n;
    double *C = tmp + n * n;
    double *aug = C + n * n;

    if (cholesky_lower(E1, L1, n) != 0) return -1;
    if (mat_inv(L1, L1inv, n, aug) != 0) return -1;
    mat_mul(L1inv, E0, tmp, n, n, n);
    mat_mult(tmp, L1inv, C, n, n, n);
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = i + 1; j < n; j++) {
            double m = 0.5 * (C[i * n + j] + C[j * n + i]);
            C[i * n + j] = m;
            C[j * n + i] = m;
        }
    }
    if (n == 1) {
        *out_lam = C[0];
        return 0;
    }
    if (n == 2) {
        double a = C[0], b = C[1], d = C[3];
        double diff = a - d;
        *out_lam = 0.5 * ((a + d) - sqrt(diff * diff + 4.0 * b * b));
        return 0;
    }
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        for (uint64_t p = 0; p < n; p++) {
            for (uint64_t q = p + 1; q < n; q++) {
                off += C[p * n + q] * C[p * n + q];
            }
        }
        if (off < 1e-30) break;
        for (uint64_t p = 0; p < n; p++) {
            for (uint64_t q = p + 1; q < n; q++) {
                double apq = C[p * n + q];
                if (fabs(apq) < 1e-16) continue;
                double app = C[p * n + p];
                double aqq = C[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? 1.0 / (tau + sqrt(1.0 + tau * tau))
                    : -1.0 / (-tau + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                C[p * n + p] = app - t * apq;
                C[q * n + q] = aqq + t * apq;
                C[p * n + q] = 0.0;
                C[q * n + p] = 0.0;
                for (uint64_t r = 0; r < n; r++) {
                    if (r == p || r == q) continue;
                    double arp = C[r * n + p];
                    double arq = C[r * n + q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    C[r * n + p] = nrp;
                    C[p * n + r] = nrp;
                    C[r * n + q] = nrq;
                    C[q * n + r] = nrq;
                }
            }
        }
    }
    double lam = C[0];
    for (uint64_t i = 1; i < n; i++) {
        if (C[i * n + i] < lam) lam = C[i * n + i];
    }
    *out_lam = lam;
    return 0;
}

/* Tiled L1-resident UZ_tile[L x TILE_B] + 2x4 NEON SYRK (matches _compute_hc_meat) */
static void compute_hc_meat_neon(
    const double * restrict u,
    const double * restrict Z_base,
    uint64_t N_stride,
    uint64_t L,
    double * restrict UZ_tile,
    double * restrict S_hc
) {
    mat_zero(S_hc, L * L);
    for (uint64_t blk = 0; blk < N_stride; blk += TILE_B) {
        uint64_t blen = (blk + TILE_B <= N_stride) ? TILE_B : (N_stride - blk);
        const double *ub = u + blk;
        for (uint64_t a = 0; a < L; a++) {
            const double *za = Z_base + a * N_stride + blk;
            double *dst = UZ_tile + a * TILE_B;
            for (uint64_t i = 0; i < blen; i += 4) {
                vst1q_f64(dst + i,     vmulq_f64(vld1q_f64(ub + i),     vld1q_f64(za + i)));
                vst1q_f64(dst + i + 2, vmulq_f64(vld1q_f64(ub + i + 2), vld1q_f64(za + i + 2)));
            }
        }
        neon_syrk_tile(UZ_tile, TILE_B, L, blen, S_hc);
    }
    for (uint64_t a = 0; a < L; a++) {
        for (uint64_t b = a + 1; b < L; b++) {
            S_hc[b * L + a] = S_hc[a * L + b];
        }
    }
}

/* 4-column unrolled cluster meat [L x G_cl] (matches _compute_cl_meat) */
static int compute_cl_meat_4col(
    const double * restrict u,
    const double * restrict Z_base,
    const uint32_t * restrict cl,
    uint64_t N,
    uint64_t N_stride,
    uint64_t L,
    uint64_t G_cl,
    double * restrict scores,
    double * restrict S_cl
) {
    mat_zero(scores, L * G_cl);
    uint64_t a = 0;
    for (; a + 4 <= L; a += 4) {
        const double * restrict za0 = Z_base + (a + 0) * N_stride;
        const double * restrict za1 = Z_base + (a + 1) * N_stride;
        const double * restrict za2 = Z_base + (a + 2) * N_stride;
        const double * restrict za3 = Z_base + (a + 3) * N_stride;
        double * restrict sc0 = scores + (a + 0) * G_cl;
        double * restrict sc1 = scores + (a + 1) * G_cl;
        double * restrict sc2 = scores + (a + 2) * G_cl;
        double * restrict sc3 = scores + (a + 3) * G_cl;
        for (uint64_t i = 0; i < N; i++) {
            uint32_t g = cl[i];
            if ((uint64_t)g >= G_cl) return -1;
            double ui = u[i];
            sc0[g] += ui * za0[i];
            sc1[g] += ui * za1[i];
            sc2[g] += ui * za2[i];
            sc3[g] += ui * za3[i];
        }
    }
    for (; a < L; a++) {
        const double *za = Z_base + a * N_stride;
        double *sc = scores + a * G_cl;
        for (uint64_t i = 0; i < N; i++) {
            uint32_t g = cl[i];
            if ((uint64_t)g >= G_cl) return -1;
            sc[g] += u[i] * za[i];
        }
    }
    for (uint64_t i = 0; i < L; i++) {
        const double *si = scores + i * G_cl;
        for (uint64_t j = i; j < L; j++) {
            const double *sj = scores + j * G_cl;
            double s = 0.0;
            for (uint64_t g = 0; g < G_cl; g++) {
                s += si[g] * sj[g];
            }
            S_cl[i * L + j] = s;
            S_cl[j * L + i] = s;
        }
    }
    return 0;
}

static int compute_excl_wald_f(
    const double *coef_full,
    const double *ZtZ_inv,
    const double *S_mat,
    double scale,
    uint64_t K_exog,
    uint64_t L_excl,
    uint64_t L,
    double *tmpLL,
    double *Vfull,
    double *Vexcl,
    double *Vexcl_inv,
    double *aug,
    double *out_f
) {
    mat_mul(ZtZ_inv, S_mat, tmpLL, L, L, L);
    mat_mul(tmpLL, ZtZ_inv, Vfull, L, L, L);
    for (uint64_t i = 0; i < L_excl; i++) {
        for (uint64_t j = 0; j < L_excl; j++) {
            Vexcl[i * L_excl + j] = scale * Vfull[(K_exog + i) * L + (K_exog + j)];
        }
    }
    if (mat_inv(Vexcl, Vexcl_inv, L_excl, aug) != 0) return -1;
    double quad = 0.0;
    for (uint64_t i = 0; i < L_excl; i++) {
        double s = 0.0;
        for (uint64_t j = 0; j < L_excl; j++) {
            s += Vexcl_inv[i * L_excl + j] * coef_full[K_exog + j];
        }
        quad += coef_full[K_exog + i] * s;
    }
    *out_f = quad / (double)L_excl;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dataset.bin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return 2;
    }
    if (st.st_size < 64) {
        close(fd);
        return 3;
    }

    uint64_t hdr[8];
    if (read(fd, hdr, 64) != 64) {
        close(fd);
        return 3;
    }
    if (hdr[0] != MAGIC_U64) {
        close(fd);
        return 4;
    }

    uint64_t N = hdr[1];
    uint64_t K_endog = hdr[2];
    uint64_t K_exog = hdr[3];
    uint64_t L_excl = hdr[4];
    uint64_t G_cl = hdr[5];
    uint64_t N_stride = hdr[6];

    if (N < 1 || N > 100000000ULL ||
        K_endog < 1 || K_endog > 4095ULL ||
        K_exog < 1 || K_exog > 4095ULL ||
        L_excl < K_endog || L_excl > 4095ULL ||
        G_cl == 1 || (G_cl > 0 && (G_cl > N || G_cl > 10000000ULL)) ||
        N_stride < N || N_stride > 100000004ULL || (N_stride & 3ULL) != 0ULL) {
        close(fd);
        return 5;
    }

    uint64_t K = K_endog + K_exog;
    uint64_t L = K_exog + L_excl;
    uint64_t M = 1 + K + L_excl;
    uint64_t P = 1 + K_endog;
    if (M > 4095ULL || N <= K || N <= L || L * G_cl > 500000000ULL) {
        close(fd);
        return 5;
    }

    uint64_t min_size = 64ULL + M * N_stride * sizeof(double) + (G_cl > 0 ? N * sizeof(uint32_t) : 0ULL);
    if ((uint64_t)st.st_size < min_size) {
        close(fd);
        return 3;
    }

    uint8_t *buf = mmap(NULL, (size_t)min_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) return 3;

    const double *W = (const double *)(buf + 64);
    const double *y = W;
    const double *X_base = W + N_stride;
    const double *Z_base = W + (1 + K_endog) * N_stride;
    const uint32_t *cl = (G_cl > 0) ? (const uint32_t *)(W + M * N_stride) : NULL;

    if (G_cl > 0) {
        for (uint64_t i = 0; i < N; i++) {
            if ((uint64_t)cl[i] >= G_cl) {
                munmap(buf, (size_t)min_size);
                return 5;
            }
        }
    }

    /* Allocate workspace BEFORE starting timer (aligned with silicon_ivreg2) */
    uint64_t maxML = (L > M) ? L : M;
    double *G = (double *)calloc(M * M, sizeof(double));
    double *ZtZ = (double *)malloc(L * L * sizeof(double));
    double *ZtZ_inv = (double *)malloc(L * L * sizeof(double));
    double *ZtX = (double *)malloc(L * K * sizeof(double));
    double *Zty = (double *)malloc(L * sizeof(double));
    double *Xtx = (double *)malloc(K * K * sizeof(double));
    double *Xty = (double *)malloc(K * sizeof(double));
    double *PZX = (double *)malloc(L * K * sizeof(double));
    double *PZy = (double *)malloc(L * sizeof(double));
    double *A_2sls = (double *)malloc(K * K * sizeof(double));
    double *A_2sls_inv = (double *)malloc(K * K * sizeof(double));
    double *rhs_2sls = (double *)malloc(K * sizeof(double));
    double *beta_2sls = (double *)malloc(K * sizeof(double));
    double *B_2sls = (double *)malloc(K * L * sizeof(double));
    double *u_vec = (double *)malloc(N_stride * sizeof(double));
    double *UZ_tile = (double *)malloc(L * TILE_B * sizeof(double));
    double *S_hc = (double *)malloc(L * L * sizeof(double));
    double *S_cl = (double *)malloc(L * L * sizeof(double));
    double *scores = (G_cl > 0) ? (double *)malloc(L * G_cl * sizeof(double)) : NULL;
    double *aug = (double *)malloc(2 * maxML * maxML * sizeof(double));
    double *tmp1 = (double *)malloc(L * L * sizeof(double));
    double *tmp2 = (double *)malloc(L * L * sizeof(double));
    double *V_K = (double *)malloc(K * K * sizeof(double));
    double *se_2sls_iid = (double *)malloc(K * sizeof(double));
    double *se_2sls_hc0 = (double *)malloc(K * sizeof(double));
    double *se_2sls_hc1 = (double *)malloc(K * sizeof(double));
    double *se_2sls_cl = (double *)calloc(K, sizeof(double));
    double *se_2sls_crv1 = (double *)calloc(K, sizeof(double));
    double *Xex_Xex = (double *)malloc(K_exog * K_exog * sizeof(double));
    double *Xex_inv = (double *)malloc(K_exog * K_exog * sizeof(double));
    double *W0_Xex = (double *)malloc(P * K_exog * sizeof(double));
    double *W0_Z = (double *)malloc(P * L * sizeof(double));
    double *E0 = (double *)malloc(P * P * sizeof(double));
    double *E1 = (double *)malloc(P * P * sizeof(double));
    double *eig_scratch = (double *)malloc(6 * P * P * sizeof(double));
    double *H_k = (double *)malloc(K * K * sizeof(double));
    double *H_kinv = (double *)malloc(K * K * sizeof(double));
    double *rhs_k = (double *)malloc(K * sizeof(double));
    double *beta_liml = (double *)malloc(K * sizeof(double));
    double *se_liml_iid = (double *)malloc(K * sizeof(double));
    double *beta_fuller1 = (double *)malloc(K * sizeof(double));
    double *W_opt = (double *)malloc(L * L * sizeof(double));
    double *A_gmm = (double *)malloc(K * K * sizeof(double));
    double *A_gmm_inv = (double *)malloc(K * K * sizeof(double));
    double *rhs_gmm = (double *)malloc(K * sizeof(double));
    double *beta_gmm_hc = (double *)malloc(K * sizeof(double));
    double *se_gmm_hc = (double *)malloc(K * sizeof(double));
    double *beta_gmm_cl = (double *)calloc(K, sizeof(double));
    double *se_gmm_cl = (double *)calloc(K, sizeof(double));
    double *m_vec = (double *)malloc(L * sizeof(double));
    double *wm_vec = (double *)malloc(L * sizeof(double));
    double *Vexcl = (double *)malloc(L_excl * L_excl * sizeof(double));
    double *Vexcl_inv = (double *)malloc(L_excl * L_excl * sizeof(double));
    double *Ed_xx = (K_endog > 1) ? (double *)malloc(K_endog * K_endog * sizeof(double)) : NULL;
    double *E1_xx = (K_endog > 1) ? (double *)malloc(K_endog * K_endog * sizeof(double)) : NULL;

    if (!G || !ZtZ || !ZtZ_inv || !ZtX || !Zty || !Xtx || !Xty || !PZX || !PZy ||
        !A_2sls || !A_2sls_inv || !rhs_2sls || !beta_2sls || !B_2sls || !u_vec ||
        !UZ_tile || !S_hc || !S_cl || (G_cl > 0 && !scores) || !aug || !tmp1 || !tmp2 ||
        !V_K || !se_2sls_iid || !se_2sls_hc0 || !se_2sls_hc1 || !se_2sls_cl || !se_2sls_crv1 ||
        !Xex_Xex || !Xex_inv || !W0_Xex || !W0_Z || !E0 || !E1 || !eig_scratch ||
        !H_k || !H_kinv || !rhs_k || !beta_liml || !se_liml_iid || !beta_fuller1 ||
        !W_opt || !A_gmm || !A_gmm_inv || !rhs_gmm || !beta_gmm_hc || !se_gmm_hc ||
        !beta_gmm_cl || !se_gmm_cl || !m_vec || !wm_vec || !Vexcl || !Vexcl_inv ||
        (K_endog > 1 && (!Ed_xx || !E1_xx))) {
        munmap(buf, (size_t)min_size);
        return 3;
    }

    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    uint64_t t_start = mach_absolute_time();

    /* Stage 1: Row-blocked 2x4 NEON SYRK Gram matrix G = W'W */
    for (uint64_t blk = 0; blk < N_stride; blk += TILE_B) {
        uint64_t blen = (blk + TILE_B <= N_stride) ? TILE_B : (N_stride - blk);
        neon_syrk_tile(W + blk, N_stride, M, blen, G);
    }
    for (uint64_t a = 0; a < M; a++) {
        if (!f64_is_finite(G[a * M + a])) return 5;
        for (uint64_t b = a + 1; b < M; b++) {
            G[b * M + a] = G[a * M + b];
        }
    }

    /* Extract subblocks */
    for (uint64_t i = 0; i < K; i++) {
        Xty[i] = G[(1 + i) * M + 0];
        for (uint64_t j = 0; j < K; j++) {
            Xtx[i * K + j] = G[(1 + i) * M + (1 + j)];
        }
    }
    for (uint64_t i = 0; i < L; i++) {
        Zty[i] = G[(1 + K_endog + i) * M + 0];
        for (uint64_t j = 0; j < L; j++) {
            ZtZ[i * L + j] = G[(1 + K_endog + i) * M + (1 + K_endog + j)];
        }
        for (uint64_t j = 0; j < K; j++) {
            ZtX[i * K + j] = G[(1 + K_endog + i) * M + (1 + j)];
        }
    }

    /* Stage 2: 2SLS */
    if (mat_inv(ZtZ, ZtZ_inv, L, aug) != 0) return 6;
    mat_mul(ZtZ_inv, ZtX, PZX, L, L, K);
    mat_vec(ZtZ_inv, Zty, PZy, L, L);
    mat_tmul(ZtX, PZX, A_2sls, L, K, K);
    mat_tmul(ZtX, PZy, rhs_2sls, L, K, 1);
    if (mat_inv(A_2sls, A_2sls_inv, K, aug) != 0) return 6;
    mat_vec(A_2sls_inv, rhs_2sls, beta_2sls, K, K);
    mat_mult(A_2sls_inv, PZX, B_2sls, K, K, L);

    /* Stage 3: 2SLS Residuals (column-order NEON) + IID, HC0, HC1, CRV1 SEs */
    double rss_2sls = compute_residual_neon(y, X_base, beta_2sls, K, N_stride, u_vec);
    for (uint64_t k = 0; k < K; k++) {
        se_2sls_iid[k] = safe_sqrt((rss_2sls / (double)N) * A_2sls_inv[k * K + k]);
    }

    compute_hc_meat_neon(u_vec, Z_base, N_stride, L, UZ_tile, S_hc);
    mat_mul(B_2sls, S_hc, tmp1, K, L, L);
    mat_mult(tmp1, B_2sls, V_K, K, L, K);
    double hc1_fac = (double)N / (double)(N - K);
    for (uint64_t k = 0; k < K; k++) {
        se_2sls_hc0[k] = safe_sqrt(V_K[k * K + k]);
        se_2sls_hc1[k] = safe_sqrt(hc1_fac * V_K[k * K + k]);
    }

    if (G_cl > 0) {
        if (compute_cl_meat_4col(u_vec, Z_base, cl, N, N_stride, L, G_cl, scores, S_cl) != 0) return 5;
        mat_mul(B_2sls, S_cl, tmp1, K, L, L);
        mat_mult(tmp1, B_2sls, V_K, K, L, K);
        double crv1_fac = ((double)G_cl / (double)(G_cl - 1)) * ((double)(N - 1) / (double)(N - K));
        for (uint64_t k = 0; k < K; k++) {
            se_2sls_cl[k] = safe_sqrt(V_K[k * K + k]);
            se_2sls_crv1[k] = safe_sqrt(crv1_fac * V_K[k * K + k]);
        }
    }

    /* Stage 4: LIML & Fuller(1) */
    for (uint64_t i = 0; i < K_exog; i++) {
        for (uint64_t j = 0; j < K_exog; j++) {
            Xex_Xex[i * K_exog + j] = G[(1 + K_endog + i) * M + (1 + K_endog + j)];
        }
    }
    if (mat_inv(Xex_Xex, Xex_inv, K_exog, aug) != 0) return 6;
    for (uint64_t i = 0; i < P; i++) {
        for (uint64_t j = 0; j < K_exog; j++) {
            W0_Xex[i * K_exog + j] = G[i * M + (1 + K_endog + j)];
        }
        for (uint64_t j = 0; j < L; j++) {
            W0_Z[i * L + j] = G[i * M + (1 + K_endog + j)];
        }
    }
    mat_mul(W0_Xex, Xex_inv, tmp1, P, K_exog, K_exog);
    mat_mult(tmp1, W0_Xex, tmp2, P, K_exog, P);
    for (uint64_t i = 0; i < P; i++) {
        for (uint64_t j = 0; j < P; j++) {
            E0[i * P + j] = G[i * M + j] - tmp2[i * P + j];
        }
    }
    mat_mul(W0_Z, ZtZ_inv, tmp1, P, L, L);
    mat_mult(tmp1, W0_Z, tmp2, P, L, P);
    for (uint64_t i = 0; i < P; i++) {
        for (uint64_t j = 0; j < P; j++) {
            E1[i * P + j] = G[i * M + j] - tmp2[i * P + j];
        }
    }

    double lambda_liml = 0.0;
    if (smallest_gen_eig(E0, E1, P, eig_scratch, &lambda_liml) != 0) return 6;

    for (uint64_t i = 0; i < K * K; i++) {
        H_k[i] = (1.0 - lambda_liml) * Xtx[i] + lambda_liml * A_2sls[i];
    }
    for (uint64_t i = 0; i < K; i++) {
        rhs_k[i] = (1.0 - lambda_liml) * Xty[i] + lambda_liml * rhs_2sls[i];
    }
    if (mat_inv(H_k, H_kinv, K, aug) != 0) return 6;
    mat_vec(H_kinv, rhs_k, beta_liml, K, K);

    /* LIML residuals in column-order NEON (matching silicon_ivreg2) */
    double rss_liml = compute_residual_neon(y, X_base, beta_liml, K, N_stride, u_vec);
    for (uint64_t k = 0; k < K; k++) {
        se_liml_iid[k] = safe_sqrt((rss_liml / (double)N) * H_kinv[k * K + k]);
    }

    double k_fuller = lambda_liml - 1.0 / (double)(N - L);
    for (uint64_t i = 0; i < K * K; i++) {
        H_k[i] = (1.0 - k_fuller) * Xtx[i] + k_fuller * A_2sls[i];
    }
    for (uint64_t i = 0; i < K; i++) {
        rhs_k[i] = (1.0 - k_fuller) * Xty[i] + k_fuller * rhs_2sls[i];
    }
    if (mat_inv(H_k, H_kinv, K, aug) != 0) return 6;
    mat_vec(H_kinv, rhs_k, beta_fuller1, K, K);

    /* Stage 5: Two-Step Efficient GMM & Hansen J (HC and Cluster, unscaled inverse optimal-weight SEs) */
    if (mat_inv(S_hc, W_opt, L, aug) != 0) return 6;
    mat_mul(W_opt, ZtX, tmp1, L, L, K);
    mat_tmul(ZtX, tmp1, A_gmm, L, K, K);
    mat_vec(W_opt, Zty, wm_vec, L, L);
    mat_tmul(ZtX, wm_vec, rhs_gmm, L, K, 1);
    if (mat_inv(A_gmm, A_gmm_inv, K, aug) != 0) return 6;
    mat_vec(A_gmm_inv, rhs_gmm, beta_gmm_hc, K, K);
    for (uint64_t k = 0; k < K; k++) {
        se_gmm_hc[k] = safe_sqrt(A_gmm_inv[k * K + k]);
    }
    mat_vec(ZtX, beta_gmm_hc, m_vec, L, K);
    for (uint64_t i = 0; i < L; i++) m_vec[i] = Zty[i] - m_vec[i];
    mat_vec(W_opt, m_vec, wm_vec, L, L);
    double hansen_j_hc = 0.0;
    for (uint64_t i = 0; i < L; i++) hansen_j_hc += m_vec[i] * wm_vec[i];

    double hansen_j_cl = 0.0;
    if (G_cl > 0) {
        if (mat_inv(S_cl, W_opt, L, aug) != 0) return 6;
        mat_mul(W_opt, ZtX, tmp1, L, L, K);
        mat_tmul(ZtX, tmp1, A_gmm, L, K, K);
        mat_vec(W_opt, Zty, wm_vec, L, L);
        mat_tmul(ZtX, wm_vec, rhs_gmm, L, K, 1);
        if (mat_inv(A_gmm, A_gmm_inv, K, aug) != 0) return 6;
        mat_vec(A_gmm_inv, rhs_gmm, beta_gmm_cl, K, K);
        for (uint64_t k = 0; k < K; k++) {
            se_gmm_cl[k] = safe_sqrt(A_gmm_inv[k * K + k]);
        }
        mat_vec(ZtX, beta_gmm_cl, m_vec, L, K);
        for (uint64_t i = 0; i < L; i++) m_vec[i] = Zty[i] - m_vec[i];
        mat_vec(W_opt, m_vec, wm_vec, L, L);
        for (uint64_t i = 0; i < L; i++) hansen_j_cl += m_vec[i] * wm_vec[i];
    }

    /* Stage 6: First-Stage F (Cragg-Donald & Kleibergen-Paap) + Closed-Form Asymptotic chi2 AR */
    if (!f64_is_finite(E1[0]) || E1[0] <= 0.0) return 6;
    double f_cd = 0.0;
    double f_kp_hc = 0.0;
    double f_kp_cl = 0.0;
    double ar_f_iid = ((E0[0] - E1[0]) / (double)L_excl) / (E1[0] / (double)(N - L));
    double ar_chi2_iid = ar_f_iid * (double)L_excl;
    int ar_ci_type = -1;
    double ar_ci_lo = 0.0;
    double ar_ci_hi = 0.0;
    double ar_f_hc = 0.0;
    double ar_f_cl = 0.0;

    if (K_endog == 1) {
        if (!f64_is_finite(E1[3]) || E1[3] <= 0.0) return 6;
        double ed00 = E0[0] - E1[0];
        double ed01 = E0[1] - E1[1];
        double ed11 = E0[3] - E1[3];
        f_cd = (ed11 / (double)L_excl) / (E1[3] / (double)(N - L));

        double c_crit = chi2_crit_95(L_excl);
        double alpha = c_crit / (double)(N - L);
        double qa = ed11 - alpha * E1[3];
        double qb = -2.0 * (ed01 - alpha * E1[1]);
        double qc = ed00 - alpha * E1[0];
        double qa_tol = 1e-13 * (fabs(qb) + fabs(qc) + 1e-300);
        if (fabs(qa) <= qa_tol) {
            double qb_tol = 1e-13 * (fabs(qc) + 1e-300);
            if (fabs(qb) <= qb_tol) {
                if (qc <= 0.0) {
                    ar_ci_type = 3;
                    ar_ci_lo = f64_from_bits(0xFFF0000000000000ULL);
                    ar_ci_hi = f64_from_bits(0x7FF0000000000000ULL);
                } else {
                    ar_ci_type = 2;
                    ar_ci_lo = 0.0;
                    ar_ci_hi = 0.0;
                }
            } else {
                double root = -qc / qb;
                if (qb > 0.0) {
                    ar_ci_type = 4;
                    ar_ci_lo = f64_from_bits(0xFFF0000000000000ULL);
                    ar_ci_hi = root;
                } else {
                    ar_ci_type = 5;
                    ar_ci_lo = root;
                    ar_ci_hi = f64_from_bits(0x7FF0000000000000ULL);
                }
            }
        } else {
            double disc = qb * qb - 4.0 * qa * qc;
            if (qa > 0.0) {
                if (disc >= 0.0) {
                    double sd = sqrt(disc);
                    ar_ci_type = 0;
                    ar_ci_lo = (-qb - sd) / (2.0 * qa);
                    ar_ci_hi = (-qb + sd) / (2.0 * qa);
                } else {
                    ar_ci_type = 2;
                }
            } else {
                if (disc > 0.0) {
                    double sd = sqrt(disc);
                    double r1 = (-qb + sd) / (2.0 * qa);
                    double r2 = (-qb - sd) / (2.0 * qa);
                    ar_ci_type = 1;
                    ar_ci_lo = (r1 < r2) ? r1 : r2;
                    ar_ci_hi = (r1 < r2) ? r2 : r1;
                } else {
                    ar_ci_type = 3;
                    ar_ci_lo = f64_from_bits(0xFFF0000000000000ULL);
                    ar_ci_hi = f64_from_bits(0x7FF0000000000000ULL);
                }
            }
        }

        /* First-stage OLS residual v_fs = x_endog - Z @ pi_full */
        double *pi_full = m_vec;
        for (uint64_t i = 0; i < L; i++) pi_full[i] = PZX[i * K + 0];
        compute_residual_neon(X_base, Z_base, pi_full, L, N_stride, u_vec);

        double hc_fs_scale = (double)N / (double)(N - L);
        compute_hc_meat_neon(u_vec, Z_base, N_stride, L, UZ_tile, S_hc);
        if (compute_excl_wald_f(
                pi_full, ZtZ_inv, S_hc, hc_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug, &f_kp_hc
            ) != 0) return 6;
        if (G_cl > 0) {
            double cl_fs_scale = ((double)G_cl / (double)(G_cl - 1)) * ((double)(N - 1) / (double)(N - L));
            if (compute_cl_meat_4col(u_vec, Z_base, cl, N, N_stride, L, G_cl, scores, S_cl) != 0) return 5;
            if (compute_excl_wald_f(
                    pi_full, ZtZ_inv, S_cl, cl_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug, &f_kp_cl
                ) != 0) return 6;
        }

        /* Reduced-form OLS residual v_rf = y - Z @ PZy */
        compute_residual_neon(y, Z_base, PZy, L, N_stride, u_vec);
        compute_hc_meat_neon(u_vec, Z_base, N_stride, L, UZ_tile, S_hc);
        if (compute_excl_wald_f(
                PZy, ZtZ_inv, S_hc, hc_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug, &ar_f_hc
            ) != 0) return 6;
        if (G_cl > 0) {
            double cl_fs_scale = ((double)G_cl / (double)(G_cl - 1)) * ((double)(N - 1) / (double)(N - L));
            if (compute_cl_meat_4col(u_vec, Z_base, cl, N, N_stride, L, G_cl, scores, S_cl) != 0) return 5;
            if (compute_excl_wald_f(
                    PZy, ZtZ_inv, S_cl, cl_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug, &ar_f_cl
                ) != 0) return 6;
        }
    } else {
        for (uint64_t i = 0; i < K_endog; i++) {
            for (uint64_t j = 0; j < K_endog; j++) {
                Ed_xx[i * K_endog + j] = E0[(1 + i) * P + (1 + j)] - E1[(1 + i) * P + (1 + j)];
                E1_xx[i * K_endog + j] = E1[(1 + i) * P + (1 + j)];
            }
        }
        double mineig = 0.0;
        if (smallest_gen_eig(Ed_xx, E1_xx, K_endog, eig_scratch, &mineig) != 0) return 6;
        f_cd = ((double)(N - L) / (double)L_excl) * mineig;
    }

    uint64_t t_end = mach_absolute_time();
    double compute_ms = ((double)(t_end - t_start) * (double)tb.numer / (double)tb.denom) / 1e6;

    printf("N=%llu\n", (unsigned long long)N);
    printf("K_ENDOG=%llu\n", (unsigned long long)K_endog);
    printf("K_EXOG=%llu\n", (unsigned long long)K_exog);
    printf("L_EXCL=%llu\n", (unsigned long long)L_excl);
    printf("G_CL=%llu\n", (unsigned long long)G_cl);
    print_vec_f64("BETA_2SLS", beta_2sls, K);
    print_vec_f64("SE_2SLS_IID", se_2sls_iid, K);
    print_vec_f64("SE_2SLS_HC0", se_2sls_hc0, K);
    print_vec_f64("SE_2SLS_HC1", se_2sls_hc1, K);
    if (G_cl > 0) {
        print_vec_f64("SE_2SLS_CL", se_2sls_cl, K);
        print_vec_f64("SE_2SLS_CRV1", se_2sls_crv1, K);
    }
    print_kv_f64("LAMBDA_LIML", lambda_liml);
    print_vec_f64("BETA_LIML", beta_liml, K);
    print_vec_f64("SE_LIML_IID", se_liml_iid, K);
    print_vec_f64("BETA_FULLER1", beta_fuller1, K);
    print_vec_f64("BETA_GMM_HC", beta_gmm_hc, K);
    print_vec_f64("SE_GMM_HC", se_gmm_hc, K);
    print_kv_f64("HANSEN_J_HC", hansen_j_hc);
    if (G_cl > 0) {
        print_vec_f64("BETA_GMM_CL", beta_gmm_cl, K);
        print_vec_f64("SE_GMM_CL", se_gmm_cl, K);
        print_kv_f64("HANSEN_J_CL", hansen_j_cl);
    }
    print_kv_f64("FIRST_STAGE_F", f_cd);
    if (K_endog == 1) {
        print_kv_f64("KP_F_HC", f_kp_hc);
        if (G_cl > 0) print_kv_f64("KP_F_CL", f_kp_cl);
    }
    print_kv_f64("AR_STAT_IID", ar_f_iid);
    print_kv_f64("AR_CHI2_IID", ar_chi2_iid);
    if (K_endog == 1) {
        printf("AR_CI_TYPE=%d\n", ar_ci_type);
        print_kv_f64("AR_CI_LO", ar_ci_lo);
        print_kv_f64("AR_CI_HI", ar_ci_hi);
        print_kv_f64("AR_STAT_HC", ar_f_hc);
        if (G_cl > 0) print_kv_f64("AR_STAT_CL", ar_f_cl);
    }
    print_kv_f64("COMPUTE_MS", compute_ms);

    munmap(buf, (size_t)min_size);
    return 0;
}
