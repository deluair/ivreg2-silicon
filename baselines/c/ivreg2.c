/*
 * Matched clang -O3 -mcpu=native C baseline for ivreg2-silicon.
 *
 * Implements the exact same algorithm and C2SIV001 binary layout as silicon/kernel_ivreg2.py:
 *   1. mmap(PROT_READ) of C2SIV001 binary file
 *   2. Row-blocked (B = 512) symmetric Gram matrix G = W'W (O(N M^2))
 *   3. 2SLS point estimates + IID / HC0 / HC1 / CRV1 clustered SEs
 *   4. LIML (exact 2x2 closed-form for K_endog=1, symmetric Jacobi for K_endog>1) + Fuller(1)
 *   5. Two-Step Efficient GMM (HC & Cluster) + Hansen J Overidentification Test
 *   6. Cragg-Donald / Kleibergen-Paap First-Stage F (IID, HC, Cluster)
 *   7. Exact Anderson-Rubin Weak-IV Test (IID, HC, Cluster) + Closed-Form 95% AR Confidence Set
 */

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

/* Exact 95th percentiles of chi-square(df) for df = 1..64 (17-digit IEEE-754) */
static const double CHI2_95[65] = {
    0.0,
    3.8414588206941240,  5.9914645471079799,  7.8147279032511765,  9.4877290367811540,
    11.070497693516351,  12.591587243743977,  14.067140449340169,  15.507313055865450,
    16.918977604620448,  18.307038053275146,  19.675137572682491,  21.026069817483070,
    22.362032494826934,  23.684791304840576,  24.995790139728616,  26.296227604864234,
    27.587111638275340,  28.869299430392623,  30.143527205646161,  31.410432844230918,
    32.670573340917315,  33.924438471443812,  35.172461626908060,  36.415028501807313,
    37.652484133482770,  38.885138659830055,  40.113272069413625,  41.337138151427391,
    42.556967804292686,  43.772971825742188,  44.985343280365132,  46.194259520278470,
    47.399883919080929,  48.602367367294164,  49.801849568201836,  50.998460165710649,
    52.192319730009042,  53.383540622969354,  54.572227758941736,  55.758479278887020,
    56.942387146666424,  58.124037680868030,  59.303512026971397,  60.480886582336455,
    61.656233376279554,  62.829620410996809,  64.001111969738725,  65.170768903569799,
    66.338648881642159,  67.504806549541201,  68.669293769049707,  69.832159840499278,
    70.993451709622706,  72.153214159482725,  73.311489989962297,  74.468320185645562,
    75.623744074848625,  76.777799479088875,  77.930522854087272,  79.081944487848766,
    80.232095679565564,  81.381006825902937,  82.528707447593372,  83.675260742720969
};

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

/* C(r x c) = A(r x m) * B(m x c) */
static void mat_mul(const double *A, const double *B, double *C, uint64_t r, uint64_t m, uint64_t c) {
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
static void mat_tmul(const double *A, const double *B, double *C, uint64_t m, uint64_t r, uint64_t c) {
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
static void mat_mult(const double *A, const double *B, double *C, uint64_t r, uint64_t m, uint64_t c) {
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
static void mat_vec(const double *A, const double *x, double *y, uint64_t r, uint64_t c) {
    for (uint64_t i = 0; i < r; i++) {
        double s = 0.0;
        for (uint64_t j = 0; j < c; j++) {
            s += A[i * c + j] * x[j];
        }
        y[i] = s;
    }
}

/* Invert dense n x n matrix A into Ainv via Gauss-Jordan with partial pivoting */
static int mat_inv(const double *A, double *Ainv, uint64_t n, double *aug) {
    uint64_t w = 2 * n;
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = 0; j < n; j++) {
            aug[i * w + j] = A[i * n + j];
            aug[i * w + n + j] = (i == j) ? 1.0 : 0.0;
        }
    }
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
        if (maxv < 1e-300) {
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
                if (s <= 0.0) return -1;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return 0;
}

/* Smallest generalized eigenvalue of E0 v = lam E1 v (E0, E1 symmetric n x n, E1 SPD) */
static double smallest_gen_eig(const double *E0, const double *E1, uint64_t n, double *scratch) {
    double *L1 = scratch;
    double *L1inv = L1 + n * n;
    double *tmp = L1inv + n * n;
    double *C = tmp + n * n;
    double *aug = C + n * n;

    cholesky_lower(E1, L1, n);
    mat_inv(L1, L1inv, n, aug);
    mat_mul(L1inv, E0, tmp, n, n, n);
    mat_mult(tmp, L1inv, C, n, n, n);
    /* Symmetrize */
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = i + 1; j < n; j++) {
            double m = 0.5 * (C[i * n + j] + C[j * n + i]);
            C[i * n + j] = m;
            C[j * n + i] = m;
        }
    }
    if (n == 1) {
        return C[0];
    }
    if (n == 2) {
        double a = C[0], b = C[1], d = C[3];
        double diff = a - d;
        return 0.5 * ((a + d) - sqrt(diff * diff + 4.0 * b * b));
    }
    /* Cyclic symmetric Jacobi diagonalization for n >= 3 */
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
    return lam;
}

/* Tiled HC meat S_hc = sum_i (u_i z_i)(u_i z_i)' using L1-resident UZ_tile[L x TILE_B] */
static void compute_hc_meat(
    const double *u,
    const double *Z_base,
    uint64_t N_stride,
    uint64_t L,
    double *UZ_tile,
    double *S_hc
) {
    mat_zero(S_hc, L * L);
    for (uint64_t blk = 0; blk < N_stride; blk += TILE_B) {
        uint64_t blen = (blk + TILE_B <= N_stride) ? TILE_B : (N_stride - blk);
        const double *ub = u + blk;
        for (uint64_t a = 0; a < L; a++) {
            const double *za = Z_base + a * N_stride + blk;
            double *dst = UZ_tile + a * TILE_B;
            for (uint64_t i = 0; i < blen; i++) {
                dst[i] = ub[i] * za[i];
            }
        }
        for (uint64_t a = 0; a < L; a++) {
            const double *pa = UZ_tile + a * TILE_B;
            for (uint64_t b = a; b < L; b++) {
                const double *pb = UZ_tile + b * TILE_B;
                double s = 0.0;
                for (uint64_t i = 0; i < blen; i++) {
                    s += pa[i] * pb[i];
                }
                S_hc[a * L + b] += s;
            }
        }
    }
    for (uint64_t a = 0; a < L; a++) {
        for (uint64_t b = a + 1; b < L; b++) {
            S_hc[b * L + a] = S_hc[a * L + b];
        }
    }
}

/* Cluster meat S_cl = sum_{g=0}^{G-1} s_g s_g' with L1-friendly [L x G_cl] score layout */
static void compute_cl_meat(
    const double *u,
    const double *Z_base,
    const uint32_t *cl,
    uint64_t N,
    uint64_t N_stride,
    uint64_t L,
    uint64_t G_cl,
    double *scores,
    double *S_cl
) {
    mat_zero(scores, L * G_cl);
    for (uint64_t a = 0; a < L; a++) {
        const double *za = Z_base + a * N_stride;
        double *sc = scores + a * G_cl;
        for (uint64_t i = 0; i < N; i++) {
            sc[cl[i]] += u[i] * za[i];
        }
    }
    for (uint64_t a = 0; a < L; a++) {
        const double *sa = scores + a * G_cl;
        for (uint64_t b = a; b < L; b++) {
            const double *sb = scores + b * G_cl;
            double s = 0.0;
            for (uint64_t g = 0; g < G_cl; g++) {
                s += sa[g] * sb[g];
            }
            S_cl[a * L + b] = s;
            S_cl[b * L + a] = s;
        }
    }
}

/* Wald F = (coef_excl' * V_excl^{-1} * coef_excl) / L_excl where V_full = scale * ZtZ_inv * S * ZtZ_inv */
static double compute_excl_wald_f(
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
    double *aug
) {
    mat_mul(ZtZ_inv, S_mat, tmpLL, L, L, L);
    mat_mul(tmpLL, ZtZ_inv, Vfull, L, L, L);
    for (uint64_t i = 0; i < L_excl; i++) {
        for (uint64_t j = 0; j < L_excl; j++) {
            Vexcl[i * L_excl + j] = scale * Vfull[(K_exog + i) * L + (K_exog + j)];
        }
    }
    mat_inv(Vexcl, Vexcl_inv, L_excl, aug);
    double quad = 0.0;
    for (uint64_t i = 0; i < L_excl; i++) {
        double s = 0.0;
        for (uint64_t j = 0; j < L_excl; j++) {
            s += Vexcl_inv[i * L_excl + j] * coef_full[K_exog + j];
        }
        quad += coef_full[K_exog + i] * s;
    }
    return quad / (double)L_excl;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dataset.bin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0) return 2;
    uint8_t *buf = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) return 3;

    const uint64_t *hdr = (const uint64_t *)buf;
    if (hdr[0] != MAGIC_U64) return 4;
    uint64_t N = hdr[1];
    uint64_t K_endog = hdr[2];
    uint64_t K_exog = hdr[3];
    uint64_t L_excl = hdr[4];
    uint64_t G_cl = hdr[5];
    uint64_t N_stride = hdr[6];

    uint64_t K = K_endog + K_exog;
    uint64_t L = K_exog + L_excl;
    uint64_t M = 1 + K_endog + K_exog + L_excl;
    uint64_t P = 1 + K_endog;

    const double *W = (const double *)(buf + 64);
    const double *y = W;
    const double *X_base = W + N_stride;
    const double *Z_base = W + (1 + K_endog) * N_stride;
    const uint32_t *cl = (G_cl > 0) ? (const uint32_t *)(W + M * N_stride) : NULL;

    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    uint64_t t_start = mach_absolute_time();

    /* Allocate workspace */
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
    double *aug = (double *)malloc(2 * (L > M ? L : M) * (L > M ? L : M) * sizeof(double));
    double *tmp1 = (double *)malloc(L * L * sizeof(double));
    double *tmp2 = (double *)malloc(L * L * sizeof(double));
    double *V_K = (double *)malloc(K * K * sizeof(double));

    /* Stage 1: Row-blocked symmetric Gram matrix G = W'W */
    for (uint64_t blk = 0; blk < N_stride; blk += TILE_B) {
        uint64_t blen = (blk + TILE_B <= N_stride) ? TILE_B : (N_stride - blk);
        for (uint64_t a = 0; a < M; a++) {
            const double *pa = W + a * N_stride + blk;
            for (uint64_t b = a; b < M; b++) {
                const double *pb = W + b * N_stride + blk;
                double s = 0.0;
                for (uint64_t i = 0; i < blen; i++) {
                    s += pa[i] * pb[i];
                }
                G[a * M + b] += s;
            }
        }
    }
    for (uint64_t a = 0; a < M; a++) {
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
    mat_inv(ZtZ, ZtZ_inv, L, aug);
    mat_mul(ZtZ_inv, ZtX, PZX, L, L, K);
    mat_vec(ZtZ_inv, Zty, PZy, L, L);
    mat_tmul(ZtX, PZX, A_2sls, L, K, K);
    mat_tmul(ZtX, PZy, rhs_2sls, L, K, 1);
    mat_inv(A_2sls, A_2sls_inv, K, aug);
    mat_vec(A_2sls_inv, rhs_2sls, beta_2sls, K, K);
    mat_mult(A_2sls_inv, PZX, B_2sls, K, K, L);

    /* Stage 3: 2SLS Residuals + IID, HC0, HC1, CRV1 SEs */
    for (uint64_t i = 0; i < N_stride; i++) {
        u_vec[i] = y[i];
    }
    for (uint64_t k = 0; k < K; k++) {
        double bk = beta_2sls[k];
        const double *xk = X_base + k * N_stride;
        for (uint64_t i = 0; i < N_stride; i++) {
            u_vec[i] -= bk * xk[i];
        }
    }
    double rss_2sls = 0.0;
    for (uint64_t i = 0; i < N_stride; i++) {
        rss_2sls += u_vec[i] * u_vec[i];
    }
    double *se_2sls_iid = (double *)malloc(K * sizeof(double));
    double *se_2sls_hc0 = (double *)malloc(K * sizeof(double));
    double *se_2sls_hc1 = (double *)malloc(K * sizeof(double));
    double *se_2sls_cl = (double *)calloc(K, sizeof(double));
    double *se_2sls_crv1 = (double *)calloc(K, sizeof(double));

    for (uint64_t k = 0; k < K; k++) {
        se_2sls_iid[k] = sqrt((rss_2sls / (double)N) * A_2sls_inv[k * K + k]);
    }

    compute_hc_meat(u_vec, Z_base, N_stride, L, UZ_tile, S_hc);
    mat_mul(B_2sls, S_hc, tmp1, K, L, L);
    mat_mult(tmp1, B_2sls, V_K, K, L, K);
    double hc1_fac = (double)N / (double)(N - K);
    for (uint64_t k = 0; k < K; k++) {
        se_2sls_hc0[k] = sqrt(V_K[k * K + k]);
        se_2sls_hc1[k] = sqrt(hc1_fac * V_K[k * K + k]);
    }

    if (G_cl > 0) {
        compute_cl_meat(u_vec, Z_base, cl, N, N_stride, L, G_cl, scores, S_cl);
        mat_mul(B_2sls, S_cl, tmp1, K, L, L);
        mat_mult(tmp1, B_2sls, V_K, K, L, K);
        double crv1_fac = ((double)G_cl / (double)(G_cl - 1)) * ((double)(N - 1) / (double)(N - K));
        for (uint64_t k = 0; k < K; k++) {
            se_2sls_cl[k] = sqrt(V_K[k * K + k]);
            se_2sls_crv1[k] = sqrt(crv1_fac * V_K[k * K + k]);
        }
    }

    /* Stage 4: LIML & Fuller(1) */
    double *Xex_Xex = (double *)malloc(K_exog * K_exog * sizeof(double));
    double *Xex_inv = (double *)malloc(K_exog * K_exog * sizeof(double));
    double *W0_Xex = (double *)malloc(P * K_exog * sizeof(double));
    double *W0_Z = (double *)malloc(P * L * sizeof(double));
    double *E0 = (double *)malloc(P * P * sizeof(double));
    double *E1 = (double *)malloc(P * P * sizeof(double));

    for (uint64_t i = 0; i < K_exog; i++) {
        for (uint64_t j = 0; j < K_exog; j++) {
            Xex_Xex[i * K_exog + j] = G[(1 + K_endog + i) * M + (1 + K_endog + j)];
        }
    }
    mat_inv(Xex_Xex, Xex_inv, K_exog, aug);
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

    double *eig_scratch = (double *)malloc(6 * P * P * sizeof(double));
    double lambda_liml = smallest_gen_eig(E0, E1, P, eig_scratch);

    double *H_k = (double *)malloc(K * K * sizeof(double));
    double *H_kinv = (double *)malloc(K * K * sizeof(double));
    double *rhs_k = (double *)malloc(K * sizeof(double));
    double *beta_liml = (double *)malloc(K * sizeof(double));
    double *se_liml_iid = (double *)malloc(K * sizeof(double));
    double *beta_fuller1 = (double *)malloc(K * sizeof(double));

    for (uint64_t i = 0; i < K * K; i++) {
        H_k[i] = (1.0 - lambda_liml) * Xtx[i] + lambda_liml * A_2sls[i];
    }
    for (uint64_t i = 0; i < K; i++) {
        rhs_k[i] = (1.0 - lambda_liml) * Xty[i] + lambda_liml * rhs_2sls[i];
    }
    mat_inv(H_k, H_kinv, K, aug);
    mat_vec(H_kinv, rhs_k, beta_liml, K, K);

    /* LIML residuals & IID SEs */
    double rss_liml = 0.0;
    for (uint64_t i = 0; i < N_stride; i++) {
        double r = y[i];
        for (uint64_t k = 0; k < K; k++) {
            r -= beta_liml[k] * X_base[k * N_stride + i];
        }
        rss_liml += r * r;
    }
    for (uint64_t k = 0; k < K; k++) {
        se_liml_iid[k] = sqrt((rss_liml / (double)N) * H_kinv[k * K + k]);
    }

    double k_fuller = lambda_liml - 1.0 / (double)(N - L);
    for (uint64_t i = 0; i < K * K; i++) {
        H_k[i] = (1.0 - k_fuller) * Xtx[i] + k_fuller * A_2sls[i];
    }
    for (uint64_t i = 0; i < K; i++) {
        rhs_k[i] = (1.0 - k_fuller) * Xty[i] + k_fuller * rhs_2sls[i];
    }
    mat_inv(H_k, H_kinv, K, aug);
    mat_vec(H_kinv, rhs_k, beta_fuller1, K, K);

    /* Stage 5: Two-Step Efficient GMM & Hansen J (HC and Cluster) */
    double *W_opt = (double *)malloc(L * L * sizeof(double));
    double *A_gmm = (double *)malloc(K * K * sizeof(double));
    double *A_gmm_inv = (double *)malloc(K * K * sizeof(double));
    double *rhs_gmm = (double *)malloc(K * sizeof(double));
    double *beta_gmm_hc = (double *)malloc(K * sizeof(double));
    double *se_gmm_hc = (double *)malloc(K * sizeof(double));
    double *m_vec = (double *)malloc(L * sizeof(double));
    double *wm_vec = (double *)malloc(L * sizeof(double));

    mat_inv(S_hc, W_opt, L, aug);
    mat_mul(W_opt, ZtX, tmp1, L, L, K);
    mat_tmul(ZtX, tmp1, A_gmm, L, K, K);
    mat_vec(W_opt, Zty, wm_vec, L, L);
    mat_tmul(ZtX, wm_vec, rhs_gmm, L, K, 1);
    mat_inv(A_gmm, A_gmm_inv, K, aug);
    mat_vec(A_gmm_inv, rhs_gmm, beta_gmm_hc, K, K);
    for (uint64_t k = 0; k < K; k++) {
        se_gmm_hc[k] = sqrt(A_gmm_inv[k * K + k]);
    }
    mat_vec(ZtX, beta_gmm_hc, m_vec, L, K);
    for (uint64_t i = 0; i < L; i++) m_vec[i] = Zty[i] - m_vec[i];
    mat_vec(W_opt, m_vec, wm_vec, L, L);
    double hansen_j_hc = 0.0;
    for (uint64_t i = 0; i < L; i++) hansen_j_hc += m_vec[i] * wm_vec[i];

    double *beta_gmm_cl = (double *)calloc(K, sizeof(double));
    double *se_gmm_cl = (double *)calloc(K, sizeof(double));
    double hansen_j_cl = 0.0;
    if (G_cl > 0) {
        mat_inv(S_cl, W_opt, L, aug);
        mat_mul(W_opt, ZtX, tmp1, L, L, K);
        mat_tmul(ZtX, tmp1, A_gmm, L, K, K);
        mat_vec(W_opt, Zty, wm_vec, L, L);
        mat_tmul(ZtX, wm_vec, rhs_gmm, L, K, 1);
        mat_inv(A_gmm, A_gmm_inv, K, aug);
        mat_vec(A_gmm_inv, rhs_gmm, beta_gmm_cl, K, K);
        for (uint64_t k = 0; k < K; k++) {
            se_gmm_cl[k] = sqrt(A_gmm_inv[k * K + k]);
        }
        mat_vec(ZtX, beta_gmm_cl, m_vec, L, K);
        for (uint64_t i = 0; i < L; i++) m_vec[i] = Zty[i] - m_vec[i];
        mat_vec(W_opt, m_vec, wm_vec, L, L);
        for (uint64_t i = 0; i < L; i++) hansen_j_cl += m_vec[i] * wm_vec[i];
    }

    /* Stage 6: First-Stage F (Cragg-Donald & Kleibergen-Paap) + Exact Anderson-Rubin */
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
        double ed00 = E0[0] - E1[0];
        double ed01 = E0[1] - E1[1];
        double ed11 = E0[3] - E1[3];
        f_cd = (ed11 / (double)L_excl) / (E1[3] / (double)(N - L));

        /* Exact 95% Homoskedastic Anderson-Rubin Confidence Set (asymptotic chi2_95(L_excl)) */
        double c_crit = chi2_crit_95(L_excl);
        double alpha = c_crit / (double)(N - L);
        double qa = ed11 - alpha * E1[3];
        double qb = -2.0 * (ed01 - alpha * E1[1]);
        double qc = ed00 - alpha * E1[0];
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
            }
        }

        /* First-stage OLS residual v_fs = x_endog - Z @ pi_full for KP HC & Cluster F */
        double *pi_full = m_vec;
        for (uint64_t i = 0; i < L; i++) pi_full[i] = PZX[i * K + 0];
        for (uint64_t i = 0; i < N_stride; i++) u_vec[i] = X_base[i];
        for (uint64_t a = 0; a < L; a++) {
            double pa = pi_full[a];
            const double *za = Z_base + a * N_stride;
            for (uint64_t i = 0; i < N_stride; i++) {
                u_vec[i] -= pa * za[i];
            }
        }
        double *Vexcl = (double *)malloc(L_excl * L_excl * sizeof(double));
        double *Vexcl_inv = (double *)malloc(L_excl * L_excl * sizeof(double));
        double hc_fs_scale = (double)N / (double)(N - L);
        compute_hc_meat(u_vec, Z_base, N_stride, L, UZ_tile, S_hc);
        f_kp_hc = compute_excl_wald_f(
            pi_full, ZtZ_inv, S_hc, hc_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug
        );
        if (G_cl > 0) {
            double cl_fs_scale = ((double)G_cl / (double)(G_cl - 1)) * ((double)(N - 1) / (double)(N - L));
            compute_cl_meat(u_vec, Z_base, cl, N, N_stride, L, G_cl, scores, S_cl);
            f_kp_cl = compute_excl_wald_f(
                pi_full, ZtZ_inv, S_cl, cl_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug
            );
        }

        /* Reduced-form OLS residual v_rf = y - Z @ PZy for Robust/Cluster AR F at beta0 = 0 */
        for (uint64_t i = 0; i < N_stride; i++) u_vec[i] = y[i];
        for (uint64_t a = 0; a < L; a++) {
            double ga = PZy[a];
            const double *za = Z_base + a * N_stride;
            for (uint64_t i = 0; i < N_stride; i++) {
                u_vec[i] -= ga * za[i];
            }
        }
        compute_hc_meat(u_vec, Z_base, N_stride, L, UZ_tile, S_hc);
        ar_f_hc = compute_excl_wald_f(
            PZy, ZtZ_inv, S_hc, hc_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug
        );
        if (G_cl > 0) {
            double cl_fs_scale = ((double)G_cl / (double)(G_cl - 1)) * ((double)(N - 1) / (double)(N - L));
            compute_cl_meat(u_vec, Z_base, cl, N, N_stride, L, G_cl, scores, S_cl);
            ar_f_cl = compute_excl_wald_f(
                PZy, ZtZ_inv, S_cl, cl_fs_scale, K_exog, L_excl, L, tmp1, tmp2, Vexcl, Vexcl_inv, aug
            );
        }
        free(Vexcl);
        free(Vexcl_inv);
    } else {
        /* Multi-endogenous Cragg-Donald minimum eigenvalue F */
        double *Ed_xx = (double *)malloc(K_endog * K_endog * sizeof(double));
        double *E1_xx = (double *)malloc(K_endog * K_endog * sizeof(double));
        for (uint64_t i = 0; i < K_endog; i++) {
            for (uint64_t j = 0; j < K_endog; j++) {
                Ed_xx[i * K_endog + j] = E0[(1 + i) * P + (1 + j)] - E1[(1 + i) * P + (1 + j)];
                E1_xx[i * K_endog + j] = E1[(1 + i) * P + (1 + j)];
            }
        }
        double mineig = smallest_gen_eig(Ed_xx, E1_xx, K_endog, eig_scratch);
        f_cd = ((double)(N - L) / (double)L_excl) * mineig;
        free(Ed_xx);
        free(E1_xx);
    }

    uint64_t t_end = mach_absolute_time();
    double compute_ms = ((double)(t_end - t_start) * (double)tb.numer / (double)tb.denom) / 1e6;

    /* Emit 17-digit parseable KEY=VALUE output */
    printf("N=%llu\n", (unsigned long long)N);
    printf("K_ENDOG=%llu\n", (unsigned long long)K_endog);
    printf("K_EXOG=%llu\n", (unsigned long long)K_exog);
    printf("L_EXCL=%llu\n", (unsigned long long)L_excl);
    printf("G_CL=%llu\n", (unsigned long long)G_cl);
    for (uint64_t k = 0; k < K; k++) printf("BETA_2SLS_%llu=%.16e\n", (unsigned long long)k, beta_2sls[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_2SLS_IID_%llu=%.16e\n", (unsigned long long)k, se_2sls_iid[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_2SLS_HC0_%llu=%.16e\n", (unsigned long long)k, se_2sls_hc0[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_2SLS_HC1_%llu=%.16e\n", (unsigned long long)k, se_2sls_hc1[k]);
    if (G_cl > 0) {
        for (uint64_t k = 0; k < K; k++) printf("SE_2SLS_CL_%llu=%.16e\n", (unsigned long long)k, se_2sls_cl[k]);
        for (uint64_t k = 0; k < K; k++) printf("SE_2SLS_CRV1_%llu=%.16e\n", (unsigned long long)k, se_2sls_crv1[k]);
    }
    printf("LAMBDA_LIML=%.16e\n", lambda_liml);
    for (uint64_t k = 0; k < K; k++) printf("BETA_LIML_%llu=%.16e\n", (unsigned long long)k, beta_liml[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_LIML_IID_%llu=%.16e\n", (unsigned long long)k, se_liml_iid[k]);
    for (uint64_t k = 0; k < K; k++) printf("BETA_FULLER1_%llu=%.16e\n", (unsigned long long)k, beta_fuller1[k]);
    for (uint64_t k = 0; k < K; k++) printf("BETA_GMM_HC_%llu=%.16e\n", (unsigned long long)k, beta_gmm_hc[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_GMM_HC_%llu=%.16e\n", (unsigned long long)k, se_gmm_hc[k]);
    printf("HANSEN_J_HC=%.16e\n", hansen_j_hc);
    if (G_cl > 0) {
        for (uint64_t k = 0; k < K; k++) printf("BETA_GMM_CL_%llu=%.16e\n", (unsigned long long)k, beta_gmm_cl[k]);
        for (uint64_t k = 0; k < K; k++) printf("SE_GMM_CL_%llu=%.16e\n", (unsigned long long)k, se_gmm_cl[k]);
        printf("HANSEN_J_CL=%.16e\n", hansen_j_cl);
    }
    printf("FIRST_STAGE_F=%.16e\n", f_cd);
    if (K_endog == 1) {
        printf("KP_F_HC=%.16e\n", f_kp_hc);
        if (G_cl > 0) printf("KP_F_CL=%.16e\n", f_kp_cl);
    }
    printf("AR_STAT_IID=%.16e\n", ar_f_iid);
    printf("AR_CHI2_IID=%.16e\n", ar_chi2_iid);
    if (K_endog == 1) {
        printf("AR_CI_TYPE=%d\n", ar_ci_type);
        printf("AR_CI_LO=%.16e\n", ar_ci_lo);
        printf("AR_CI_HI=%.16e\n", ar_ci_hi);
        printf("AR_STAT_HC=%.16e\n", ar_f_hc);
        if (G_cl > 0) printf("AR_STAT_CL=%.16e\n", ar_f_cl);
    }
    printf("COMPUTE_MS=%.16e\n", compute_ms);

    munmap(buf, (size_t)st.st_size);
    return 0;
}
