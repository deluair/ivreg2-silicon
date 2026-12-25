<div align="center">

# ivreg2-silicon

**Full Instrumental Variables Econometrics (`2SLS`, `LIML`, `Fuller-1`, Two-Step Efficient `GMM`, `HC1`/`CRV1` SEs, Cragg-Donald / Kleibergen-Paap F, Hansen J, and Closed-Form Asymptotic $\chi^2$ Anderson-Rubin Weak-IV Inference) in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`/`libm` Imports, `32.4 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-33147-byte-binary-raw-arm64--2x4-neon-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-32.4%20KiB%20(3%2C348%20instrs)-C78B2B?style=flat-square)](#5-inside-the-33147-byte-binary-raw-arm64--2x4-neon-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%2019.5%20SE%20ivregress-1e--13%20to%203.1e--9-1E2924?style=flat-square)](#3-high-precision-parity-class-a-verification-against-statanow-195-se)
[![Speedup](https://img.shields.io/badge/AK91%20329k%20x%2030%20IVs-108x%20vs%20Stata%20(6%20calls)%20%7C%20Ties%202x4%20NEON%20C-B84A39?style=flat-square)](#1-headline-benchmarks-compute-only--end-to-end)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![ivreg2-silicon](assets/header.jpg)

</div>

**What happens when you compile the core instrumental-variables econometrics stack (`ivreg2` / `ivregress` / `weakiv`) straight from mathematical specification to raw 32-bit Apple Silicon ARM64 + 128-bit NEON machine code?**

No Stata (`2.5+ GiB`). No Python / `linearmodels` / `statsmodels`. No `clang`, `as`, `ld`, `codesign`, or `libc`/`libm` function calls (only `/usr/lib/libSystem.B.dylib` is linked for XNU Mach-O loading, with `0` undefined symbols in `nm -u`). Just **one `33,147-byte` (`32.4 KiB`) standalone ad-hoc signed macOS ARM64 Mach-O executable** (`3,348` raw AArch64 instruction words, `57` FP64 NEON vector ALU opcodes incl. `28` `fmla.2d`, `37` `movi.2d #0` vector zero-idioms with `0` `eor.16b`, `24` 128-bit `Q` pair loads/stores, `0` `mov x*, sp` instructions, direct XNU `svc #0x80` syscalls, and hardware `CNTVCT_EL0` cycle timing) that computes the **entire IV suite in one shared Gram pass**:

- **2SLS** point estimates + **IID**, **HC0**, **HC1**, and **CRV1** cluster-robust standard errors.
- **LIML** (closed-form $2\times 2$ generalized eigenvalue for 1 endogenous regressor + cyclic symmetric Jacobi diagonalization for multi-endogenous models) and **Fuller(1)** bias-adjusted $k$-class estimates.
- **Two-Step Efficient GMM** (heteroskedasticity-robust and cluster-robust optimal weighting matrices $\hat{S}^{-1}$, with unscaled inverse-optimal-weight SEs matching Stata's default `ivregress gmm` without `small`) + **Hansen $J$** overidentification tests.
- **First-Stage Weak-IV Diagnostics**: **Cragg-Donald** minimum-eigenvalue $F$ statistic and **Kleibergen-Paap** heteroskedasticity- and cluster-robust $rk$ Wald $F$ statistics ($K_{\text{endog}} = 1$).
- **Closed-Form Weak-IV Anderson-Rubin (`AR`) Inference**: closed-form quadratic/linear-inequality 95% homoskedastic AR confidence set using the **asymptotic $\chi^2_{0.95}(L_{\text{excl}})$** critical value (zero grid search; handles bounded intervals, disjoint rays, half-lines when $A = 0$, empty sets, and the real line) plus heteroskedasticity- and cluster-robust AR Wald $F$ tests at $H_0: \beta = 0$.
- **17-Significant-Digit Scientific Output** (`[-]d.dddddddddddddddde±dd`), formatted in pure ARM64 without `snprintf` with explicit `nan`/`inf`/`-inf` guards.

---

## 1. Headline Benchmarks (Compute-Only & End-to-End)

Benchmarked on two canonical primary-source empirical labor datasets using fresh builds, aligned timer boundaries (workspace allocation excluded from compute timers across ARM64 and all C baselines), and **rotated interleaved execution** (`1` warm-up + `7` interleaved runs per compiled binary):

1. **Card (1995)** college proximity (`N = 3,010` **NLS Young Men** cohort, `2` excluded IVs; plus a `2`-endogenous, `4`-IV, `18`-cluster specification).
2. **Angrist & Krueger (1991)** 1980 US Census 5% PUMS men born 1930–1939 (`N = 329,509`, `30` quarter-of-birth × year-of-birth excluded instruments, `10` exogenous controls, `51` state-of-birth clusters) — the classic many-weak-instruments stress test dominated by $O(N L^2)$ symmetric cross-products.

![Benchmark & Weak-IV Inference Chart](assets/benchmark_ivreg2.png)

### Panel A: Angrist & Krueger (1991) Full IV Suite (`N = 329,509`, `30` IVs, `51` Clusters)

| Engine & Hardware | Compute-Only (median) | End-to-End (median) | Relative Speed (Compute) | Notes |
|---|---:|---:|---:|---|
| **Matched 2×4 NEON-Blocked C (`clang -O3 -ffast-math -mcpu=native`, Apple M5)** | **118.97 ms** | **123.85 ms** | **0.95× (ties ARM64)** | `baselines/c/ivreg2_simd.c`: same 2×4 SYRK, 4-col cluster & NEON residuals |
| **Matched 2×4 NEON-Blocked C (`clang -O3 -mcpu=native` IEEE-754, Apple M5)** | **120.84 ms** | **126.18 ms** | **0.97× (ties ARM64)** | Strict IEEE-754 with explicit `<arm_neon.h>` intrinsics |
| **Raw ARM64+NEON (`build/silicon_ivreg2`, `32.4 KiB`, Apple M5)** | **124.61 ms** | **130.13 ms** | **1.00× (M5)** | Zero compiler/libc; 2×4 register-blocked 16-acc NEON `fmla.2d` |
| **Unblocked C (`clang -O3 -ffast-math -mcpu=native`, Apple M5)** | 290.40 ms | 296.67 ms | 2.33× slower | `baselines/c/ivreg2.c`: `B=512` row-blocked scalar dot-products, 1-col cluster |
| **Python NumPy BLAS Gram Solver (Apple M5)** | 492.72 ms | — | 3.95× slower | `baselines/python/ivreg2_ref.py`: Apple Accelerate `W @ W.T` + `np.add.at` |
| **Unblocked C (`clang -O3 -mcpu=native` IEEE-754, Apple M5)** | 700.91 ms | 706.32 ms | 5.62× slower | Strict FP64 scalar reduction order |
| **Python `linearmodels` IV Suite (Apple M5)** | 9,854.11 ms | — | 79.1× slower | Single `IV2SLS` only: `1,678.82 ms` (`13.5×` slower) |
| **Raw ARM64+NEON (`build/silicon_ivreg2`, `32.4 KiB`, Apple M4\*)** | **107.95 ms** | **111.63 ms** | **1.00× (M4\*)** | Same machine as StataNow 19.5 SE (`benchmarks/apple_m4_timings.json`) |
| **Unblocked C (`clang -O3 -ffast-math -mcpu=native`, Apple M4\*)** | 231.48 ms | — | 2.14× slower | Same Apple M4 machine |
| **Unblocked C (`clang -O3 -mcpu=native` IEEE-754, Apple M4\*)** | 590.25 ms | 596.53 ms | 5.47× slower | Same Apple M4 machine |
| **StataNow 19.5 SE `ivregress` Suite — 6 separate calls (Apple M4\*)** | **11,678.0 ms** | — | **108.2× slower** | Sum of 6 separate calls: 2SLS IID `1.72 s` + HC1 `2.80 s` + CL `3.11 s` + LIML `1.05 s` + GMM-HC `1.33 s` + GMM-CL `1.67 s` |

> **Honest C Comparison (Blocked vs Unblocked):** When C is given the **exact same** 2×4 register-blocked NEON SYRK kernel, 4-column cluster score loop, column-order NEON residuals, and aligned timer boundary (`baselines/c/ivreg2_simd.c`), **blocked C ties / slightly edges raw ARM64** (`118.97 ms` `-ffast-math` and `120.84 ms` strict `-O3` vs `124.61 ms` raw ARM64 on Apple M5). The `2.33×` (`-ffast-math`) and `5.62×` (strict `-O3`) gaps are strictly against **unblocked scalar-loop C** (`baselines/c/ivreg2.c`). Both optimized implementations run **~79×–108× faster** than `linearmodels` and StataNow 19.5 SE.
>
> **Stata Comparison Scope (`*`):** On the same Apple M4, StataNow 19.5 SE's `11,678 ms` totals **6 separate `ivregress` calls** (re-projecting data per estimator) versus **1 shared Gram pass** in `silicon_ivreg2`. Even a **single** StataNow `ivregress 2sls, vce(cluster sob)` call (`3,105 ms`, compute-only with `.dta` already in RAM) is **`28.8×` slower** than `silicon_ivreg2` running the full 6-estimator suite (`107.95 ms`).

### Panel B: Card (1995) College Proximity (`N = 3,010` NLS Young Men)

| Dataset | Raw ARM64+NEON Compute | Raw ARM64+NEON End-to-End | 2×4 NEON C (`-O3` / `-ffast-math`) | Unblocked C (`-O3` / `-ffast-math`) | `linearmodels` Suite | StataNow 19.5 SE `ivregress 2sls` (M4) |
|---|---:|---:|---:|---:|---:|---:|
| **Card (1995) 1-Endog** (`2` IVs) | **0.138 ms** *(M4: 0.088 ms)* | 4.615 ms | 0.124 / 0.122 ms | 0.395 / 0.150 ms *(M4: 0.256 ms)* | 24.792 ms | 112.0 ms |
| **Card (1995) 2-Endog** (`4` IVs, `18` clusters) | **0.171 ms** | 5.127 ms | 0.141 / 0.145 ms | 0.438 / 0.241 ms | 36.660 ms | — |

> **Why compute-only and end-to-end diverge on tiny $N = 3,010$:** Process creation and macOS code-signature verification take `~4–5 ms` regardless of binary size. For $N = 3,010$, raw ARM64 finishes the entire IV computation in **0.138 ms** (`2.85×` faster than unblocked C `-O3`, `1.08×` faster than unblocked C `-ffast-math`, and on par with 2×4 NEON C at `0.122 ms`), while end-to-end wall-clock ties C at `~4.6–5.1 ms`. On AK91 ($N = 329,509$, `30` IVs), compute dominates (`124.6 ms` compute vs `130.1 ms` end-to-end).

---

## 2. How the `3,348`-Instruction Kernel Works

```mermaid
flowchart LR
    A["C2SIV001 Binary<br/>W = [y, X_endog, X_exog, Z_excl] + cl"] -->|"XNU svc #0x80<br/>open + fstat64 + mmap"| B["Stage 1: Row-Blocked B=512<br/>2x4 NEON fmla.2d Gram G = W'W"]
    B --> C["Stage 2-3: 2SLS + NEON Residuals<br/>Tiled L1 HC Meat & 4-Col Cluster Meat"]
    C --> D["Stage 4: Schur Complement E0, E1<br/>2x2 / Jacobi Gen-Eig -> LIML & Fuller(1)"]
    D --> E["Stage 5: Two-Step Efficient GMM<br/>(HC & Cluster) + Hansen J"]
    E --> F["Stage 6: Cragg-Donald F, KP HC/CL F<br/>& Closed-Form chi2 95% AR Set"]
    F --> G["Stage 7: 17-Digit Pure-ARM64<br/>Formatter (NaN/Inf Safe) + CNTVCT_EL0"]
```

Key architectural choices:

1. **Single Contiguous Column-Major Stack $W = [y, X_{\text{endog}}, X_{\text{exog}}, Z_{\text{excl}}]$:** Every cross-product needed by 2SLS, LIML, Fuller(1), Cragg-Donald $F$, and homoskedastic Anderson-Rubin ($X'X$, $X'y$, $Z'Z$, $Z'X$, $Z'y$, $X_{\text{exog}}'X_{\text{exog}}$, $W_0'W_0$) is a contiguous subblock of **one symmetric $M \times M$ Gram matrix $G = W'W$**. Zero duplicate storage of $X_{\text{exog}}$ and zero extra $O(N)$ pass for LIML/Fuller/AR.
2. **Row-Blocked (`B = 512`) `2 × 4` Register-Blocked NEON SYRK:** Each 512-row tile of `W` (`42 × 4 KiB = 168 KiB`) stays resident in L1D/L2 cache. Inside `_neon_syrk_tile`, 2 rows $(a, a+1)$ are paired against 4 columns $(b \dots b+3)$ simultaneously: **6 paired `ldp q` loads feed 16 independent `fmla.2d` accumulators (`v16..v31`, 32 FP64 lanes in flight)**, delivering a `2.3×–5.6×` speedup over unblocked scalar-loop C and matching `clang -O3` NEON-intrinsics C.
3. **L1-Resident Tiled HC Meat (`UZ_tile[L × 512]`):** Instead of allocating an $N \times L$ scaled matrix (`105 MiB` on AK91), `_compute_hc_meat` scales `u_i * Z_a[i]` via `fmul.2d` into a `160 KiB` L1 tile and reuses the exact same `2 × 4` NEON SYRK kernel.
4. **4-Column Unrolled `[L × G_cl]` Cluster Meat:** Stores cluster score accumulators in `[L × G_cl]` layout (408 bytes per instrument for 51 states) and processes 4 instruments per `cl[i]` / `u[i]` load, with explicit `0 <= cl[i] < G_cl` bounds checks.
5. **Closed-Form Asymptotic $\chi^2$ Anderson-Rubin 95% Set:** For $K_{\text{endog}} = 1$, $E_0 = W_0' M_{X_{\text{exog}}} W_0$ and $E_1 = W_0' M_Z W_0$ are already computed for LIML. Inverting the homoskedastic AR test $(N - L) \frac{w(\beta)' P_{\tilde{Z}} w(\beta)}{w(\beta)' M_Z w(\beta)} \le \chi^2_{0.95}(L_{\text{excl}})$ reduces to a single closed-form scalar quadratic/linear inequality $A \beta^2 + B \beta + C \le 0$ (handling bounded intervals, disjoint rays, degenerate $A = 0$ half-lines, empty sets, and $\mathbb{R}$).
6. **Hardened Input & Numerical Safety (Exit Codes `1`–`6`):** Both `silicon_ivreg2` and both C baselines validate `fstat`/`fstat64` actual file size against overflow-checked header dimensions (`N_stride % 4 == 0`, `N > K`, `N > L`, `L_excl >= K_endog`, `G_cl != 1`, `0 <= cl[i] < G_cl`), check anonymous `mmap` return status, reject non-finite (`NaN`/`Inf`) inputs via Gram diagonals, enforce scale-aware `1e-12 * max|A|` singularity thresholds and positive Cholesky/variance `sqrt` guards, and explicitly print `nan`/`inf`/`-inf` when encountered.

---

## 3. High-Precision Parity Class A Verification Against StataNow 19.5 SE

**Parity Standard: Class A** (closed-form linear & generalized-eigenvalue estimators; empirical relative errors against StataNow 19.5 SE `ivregress` span **`1.15e-13` to `3.13e-09`** across all verified statistics, reproducible via [`benchmarks/stata_ivreg2_oracle.do`](benchmarks/stata_ivreg2_oracle.do)). Fuller(1) and closed-form asymptotic $\chi^2$ Anderson-Rubin bounds are not emitted by Stata's built-in `ivregress` and are verified independently against both C baselines and a thin-QR Python oracle in `tests/test_parity.py`.

### Panel A: Card (1995) — `lwage ~ (educ = nearc4 nearc2) + exper + expersq + black + south + smsa` (`N = 3,010` NLS Young Men)

| Statistic | Actual StataNow 19.5 SE `ivregress` | Raw ARM64+NEON (`32.4 KiB`) | Relative Error |
|---|---:|---:|---:|
| `BETA_2SLS` (`educ`) | `0.16084866459595523` | `0.16084866459612820` | **`1.08e-12`** |
| `SE_2SLS_IID` (`educ`) | `0.04857250374635926` | `0.04857250374629045` | **`1.42e-12`** |
| `SE_2SLS_HC0` (`vce(robust)`) | `0.04851396644254882` | `0.04851396644240114` | **`3.04e-12`** |
| `SE_2SLS_HC1` (`vce(robust) small`) | `0.04857047661481330` | `0.04857047661466546` | **`3.04e-12`** |
| `LAMBDA_LIML` ($\hat{\kappa}$) | `1.00085829926918746` | `1.00085829926811209` | **`1.07e-12`** |
| `BETA_LIML` (`educ`) | `0.17463791955378838` | `0.17463791953360902` | **`1.16e-10`** |
| `SE_LIML_IID` (`educ`) | `0.05376300668646640` | `0.05376300667867778` | **`1.45e-10`** |
| `BETA_FULLER1` (`educ`) | — *(verified vs C & Python QR)* | `0.16879931364442260` | `< 1e-10` vs QR/C |
| `BETA_GMM_HC` (`educ`) | `0.15883858824495078` | `0.15883858827339942` | **`1.79e-10`** |
| `SE_GMM_HC` (`educ`, unscaled opt-W) | `0.04849826910002897` | `0.04849826909473636` | **`1.09e-10`** |
| `HANSEN_J_HC` (`df = 1`) | `2.65321412907386689` | `2.65321412931696266` | **`9.16e-11`** |
| `FIRST_STAGE_F` (Cragg-Donald) | `9.45268852707079787` | `9.45268852562400674` | **`1.53e-10`** |
| `KP_F_HC` (Robust First-Stage $F$) | `9.71677075204963181` | `9.71677075205605156` | **`6.61e-13`** |
| Closed-Form 95% AR Set ($\chi^2_{2;0.95}$) | — *(verified vs C & Python QR)* | `[0.08641867, 0.31636539]` | `< 1e-9` vs QR/C |

*Note on AR critical value calibration:* Using the finite-sample Gaussian $q F_{q, N-L; 0.95}$ critical value instead of asymptotic $\chi^2_{q; 0.95}$ gives `[0.086344, 0.316559]` on Card (1995).

### Panel B: Card (1995) 2-Endogenous Clustered Spec (`N = 3,010`, `2` Endog, `4` IVs, `18` `reg66 × smsa66` Clusters)

Tests **cyclic symmetric Jacobi generalized-eigenvalue LIML** (`3 × 3`) and **CRV1 / Cluster 2-Step GMM**:

| Statistic | Actual StataNow 19.5 SE `ivregress` | Raw ARM64+NEON (`32.4 KiB`) | Relative Error |
|---|---:|---:|---:|
| `BETA_2SLS` (`educ` / `smsa`) | `0.10580381393902370` / `0.16948234931863559` | `0.10580381393936975` / `0.16948234931897507` | **`3.27e-12`** / **`2.00e-12`** |
| `SE_2SLS_CL` / `SE_2SLS_CRV1` (`educ`) | `0.04943629951639023` / `0.05092032588562812` | `0.04943629951962095` / `0.05092032588895171` | **`6.54e-11`** / **`6.53e-11`** |
| `LAMBDA_LIML` (3×3 Jacobi) | `1.00179269816146466` | `1.00179269816361050` | **`2.14e-12`** |
| `BETA_LIML` (`educ` / `smsa`) | `0.11793021738139942` / `0.16103067170570284` | `0.11793021740647808` / `0.16103067168962026` | **`2.13e-10`** / **`9.99e-11`** |
| `BETA_GMM_CL` / `SE_GMM_CL` (`educ`) | `0.09758720715852220` / `0.04675629048804754` | `0.09758720711670316` / `0.04675629049582156` | **`4.29e-10`** / **`1.66e-10`** |
| `HANSEN_J_CL` (`df = 2`) | `6.46828932577261018` | `6.46828932546324165` | **`4.78e-11`** |

### Panel C: Angrist & Krueger (1991) — `N = 329,509`, `30` QOB × YOB IVs, `51` State-of-Birth Clusters

| Statistic | Actual StataNow 19.5 SE `ivregress` | Raw ARM64+NEON (`32.4 KiB`) | Relative Error |
|---|---:|---:|---:|
| `BETA_2SLS` (`educ`) | `0.08911545877463803` | `0.08911545877110416` | **`3.97e-11`** |
| `SE_2SLS_IID` / `SE_2SLS_HC1` | `0.01610982009097826` / `0.01621230220505760` | `0.01610982009114861` / `0.01621230220548489` | **`1.06e-11`** / **`2.64e-11`** |
| `SE_2SLS_CL` (51-state) | `0.01238507307560551` | `0.01238507306261518` | **`1.05e-09`** |
| `LAMBDA_LIML` ($\hat{\kappa}$) | `1.00007707299375870` | `1.00007707299387349` | **`1.15e-13`** |
| `BETA_LIML` / `SE_LIML_IID` (`educ`) | `0.09287641374612576` / `0.01774414449200471` | `0.09287641373649848` / `0.01774414449521645` | **`1.04e-10`** / **`1.81e-10`** |
| `BETA_FULLER1` (`educ`) | — *(verified vs C & Python QR)* | `0.09269888873075090` | **`2.11e-11`** vs QR |
| `BETA_GMM_HC` / `HANSEN_J_HC` | `0.09069537577627074` / `24.652963940330856` | `0.09069537574615417` / `24.652963939964152` | **`3.32e-10`** / **`1.49e-11`** |
| `BETA_GMM_CL` / `SE_GMM_CL`† | `0.09208908425269158` / `0.00784607870770859` | `0.09208908396483921` / `0.00784607871015392` | **`3.13e-09`** / **`3.12e-10`** |
| `HANSEN_J_CL` (`df = 29`)† | `25.834771135069271` | `25.834771134732542` | **`1.30e-11`** |
| `FIRST_STAGE_F` (Cragg-Donald) | `4.90706890044490063` | `4.90706890070814783` | **`5.36e-11`** |
| `KP_F_HC` / `KP_F_CL` | `4.80075023865839423` / `10.818155205288905` | `4.80075023866178707` / `10.818155205460299` | **`7.07e-13`** / **`1.58e-11`** |
| Closed-Form 95% AR Set ($\chi^2_{30;0.95}$) | — *(verified vs C & Python QR)* | **`[0.01410346, 0.17939775]`** *(2.62× wider than 2SLS Wald CI)* | `< 5e-9` vs QR |

*†Many-moment cluster GMM caveat:* AK91 has $G = 51$ state-of-birth clusters for $L = 40$ total instruments ($30$ excluded + $10$ exogenous). With $L / G \approx 0.78$, the clustered optimal weighting matrix $\hat{S}_{\text{cl}}$ suffers well-known finite-cluster overfitting; `SE_GMM_CL = 0.0078` (matching StataNow `ivregress gmm, wmatrix(cluster sob) vce(unadjusted)`) is substantially downward-biased relative to `SE_GMM_HC = 0.0162` and `SE_2SLS_CRV1 = 0.0125` and should not be used for inference without Windmeijer/many-moment corrections.

---

## 4. Primary-Source Data & Pinned SHA-256 Receipts (`data/manifest.json`)

Zero synthetic or mock data in benchmarks. Every binary fixture is built reproducibly from primary public sources by `scripts/build_data.py` and verified against **pinned** SHA-256 digests in `data/manifest.json` (`build_data.py` verifies hashes and refuses to overwrite `data/manifest.json` unless explicitly passed `--update-manifest`):

1. **Card (1995):** `http://fmwww.bc.edu/ec-p/data/wooldridge/card.dta` (`N = 3,010` NLS Young Men, pinned source SHA-256 `95c2aa05...`) -> committed `data/card_1995.bin` (`235.4 KiB`, `241,024 B`) and `data/card_1995_2endog.bin` (`294.2 KiB`, `301,264 B`).
2. **Angrist & Krueger (1991):** Official MIT Economics Angrist Data Archive `https://economics.mit.edu/sites/default/files/inline-files/QOB.rar` (1980 US Census 5% PUMS men born 1930–1939, `N = 329,509`, `30` QOB×YOB instruments, `51` state-of-birth clusters, pinned source SHA-256 `f9f0cd16...`) -> built locally via `scripts/build_data.py` into `data/ak91_1980.bin` (`106.8 MiB` / `112,034,144 B`, omitted from git due to GitHub's 100 MB file limit, SHA-256 pinned and verified in `data/manifest.json`).

---

## 5. Inside the `33,147-Byte` Binary: Raw ARM64 & 2×4 NEON Disassembly

Verification checks enforced on every run of `bash scripts/verify.sh`:
- **Binary size:** `33,147 bytes` (`32.4 KiB` <= `48 KiB` budget; `3,348` 32-bit ARM64 instructions + `1,199 B` rodata + inline SHA-256 `LC_CODE_SIGNATURE`).
- **Code signature:** `codesign -vvv build/silicon_ivreg2` -> `valid on disk`, `satisfies its Designated Requirement`.
- **Zero `libc`/`libm` imports:** `nm -u build/silicon_ivreg2` exits `0` with empty stdout; `otool -L` lists only `/usr/lib/libSystem.B.dylib` (required by XNU's Mach-O loader).
- **Zero `mov x*, sp` instructions:** verified across the full `otool -tV` disassembly.
- **NEON 128-bit instruction breakdown (`otool -tV`):** **`57` FP64 vector ALU instructions** (`28` `fmla.2d`, `14` `fadd.2d`, `10` `faddp.2d`, `2` `fmls.2d`, `2` `fmul.2d`, `1` `dup.2d`), **`37` `movi.2d #0` zero-idioms** (`0` `eor.16b`), and **`24` 128-bit `Q`-register pair loads/stores** (`20` `ldp q`, `4` `stp q`).

Live disassembly of the 1-branch 8-double unrolled NEON FP64 dot-product loop (`otool -tV build/silicon_ivreg2`):

```asm
0000000100003434  cmp     x2, #0x8
0000000100003438  b.lo    0x100003468
000000010000343c  ldp     q4, q5, [x0], #0x20      ; load 4x FP64 from column A
0000000100003440  ldp     q6, q7, [x1], #0x20      ; load 4x FP64 from column B
0000000100003444  fmla.2d v0, v4, v6               ; 128-bit NEON FP64 FMA (acc 0)
0000000100003448  fmla.2d v1, v5, v7               ; 128-bit NEON FP64 FMA (acc 1)
000000010000344c  ldp     q16, q17, [x0], #0x20    ; unrolled 4x FP64 (column A)
0000000100003450  ldp     q18, q19, [x1], #0x20    ; unrolled 4x FP64 (column B)
0000000100003454  fmla.2d v2, v16, v18             ; 128-bit NEON FP64 FMA (acc 2)
0000000100003458  fmla.2d v3, v17, v19             ; 128-bit NEON FP64 FMA (acc 3)
000000010000345c  sub     x2, x2, #0x8
0000000100003460  cmp     x2, #0x8
0000000100003464  b.hs    0x10000343c              ; 1-branch fused loop back-edge
```

---

## 6. Not Supported, Limitations & Where This Loses (Honest Scope)

- **Matched NEON-blocked C closes the compute gap:** Once C uses the same 2×4 register-blocked NEON SYRK kernel, 4-column cluster loop, column-order NEON residuals, and aligned timer boundary (`baselines/c/ivreg2_simd.c`), it runs in `118.97 ms` (`-ffast-math`) / `120.84 ms` (strict `-O3`) vs `124.61 ms` for raw ARM64 on Apple M5. Raw ARM64's value proposition over blocked C is the zero-toolchain `32.4 KiB` standalone executable, not an algorithmic speed advantage over hand-blocked C intrinsics.
- **Asymptotic $\chi^2$ vs finite-sample $F$ AR calibration:** The closed-form 95% homoskedastic Anderson-Rubin confidence set (`AR_CI_LO`, `AR_CI_HI`) uses the **asymptotic $\chi^2_{0.95}(L_{\text{excl}})$** critical value (exact 64-entry SciPy lookup table for $1 \le L_{\text{excl}} \le 64$, Wilson-Hilferty approximation for $L_{\text{excl}} > 64$), not the exact Gaussian finite-sample $q F_{q, N-L; 0.95}$ quantile. Under heteroskedasticity or clustering, use the emitted `AR_STAT_HC` and `AR_STAT_CL` Wald statistics (valid for $H_0: \beta = 0$ under arbitrary weak IVs and clustering; cluster-robust AR inversion over a grid of $\beta_0$ is not yet included).
- **Normal-equations conditioning:** Forming $G = W'W$ squares the condition number ($\kappa(W)^2$ vs $\kappa(W)$ for QR/SVD). On well-scaled empirical matrices (Card $\kappa \approx 2\times 10^8$, AK91 $\kappa \approx 5\times 10^6$) this preserves `9–13` digits; on near-collinear inputs with pivot ratio $< 10^{-12} \max|A|$, the binary cleanly exits with status `6` rather than emitting corrupted digits.
- **GMM vs 2SLS finite-sample SE conventions:** Two-step efficient GMM SEs (`SE_GMM_HC`, `SE_GMM_CL`) use the unscaled inverse optimal-weight matrix $(X' Z \hat{S}^{-1} Z' X)^{-1}$ (matching Stata's `ivregress gmm` default without `small`), whereas 2SLS `HC1`/`CRV1` and first-stage Wald $F$ tests apply finite-sample degrees-of-freedom scaling. On AK91 ($G = 51$ clusters, $L = 40$ instruments), two-step cluster GMM SE (`0.0078`) exhibits severe many-moment downward bias vs HC GMM (`0.0162`).
- **Stata 6-call vs 1-pass comparison:** StataNow's `11.68 s` benchmark totals 6 separate `ivregress` calls vs 1 shared Gram pass (a single clustered 2SLS call takes `3.11 s`, `28.8×` slower than the full ARM64 suite on the same M4).
- **Not supported yet:** Continuously Updated GMM (**CUE**, Parity Class B nonlinear optimization), HAC/Newey-West autocorrelation-robust VCE, multi-way clustering, sampling/analytic weights, high-dimensional absorbed fixed effects (pair with `reghdfe-silicon` via FWL), and multi-endogenous Kleibergen-Paap $rk$ Wald $F$ (emits Cragg-Donald minimum-eigenvalue $F$ for $K_{\text{endog}} > 1$ and full Cragg-Donald + Kleibergen-Paap HC/Cluster $F$ for $K_{\text{endog}} = 1$).
- **Where this loses:**
  - **Small datasets ($N \le 5{,}000$) end-to-end:** macOS process launch (`~4.5 ms`) dominates the `0.14 ms` compute kernel, tying C end-to-end.
  - **Very wide dense instrument matrices ($L \gg 200$):** Single-core NEON SYRK will trail multi-threaded Apple Accelerate AMX/SME2 `dsyrk`.
  - **Portability:** Targets Apple Silicon macOS (`arm64`) exclusively (direct XNU Mach-O + `svc #0x80`).

---

## 7. Reproduce Everything

```bash
# 1. Emit the 32.4 KiB raw ARM64+NEON executable (Python stdlib only — zero dependencies)
PYTHONPATH=. python3 silicon/kernel_ivreg2.py

# 2. Run on committed Card (1995) fixtures
./build/silicon_ivreg2 data/card_1995.bin
./build/silicon_ivreg2 data/card_1995_2endog.bin

# 3. Download official MIT Angrist-Krueger (1991) QOB.rar, build & verify pinned SHA-256 hashes
uv run --with pandas,numpy python3 scripts/build_data.py
./build/silicon_ivreg2 data/ak91_1980.bin

# 4. Run full 6-gate local verification suite (zero hosted GitHub Actions)
bash scripts/verify.sh

# 5. Re-run fresh interleaved benchmarks (ARM64 vs 2x4 NEON C vs Unblocked C vs NumPy vs linearmodels) & chart
PYTHONPATH=. uv run --with numpy,scipy,pandas,linearmodels,matplotlib python3 benchmarks/run_benchmarks.py

# 6. (Optional, requires StataNow SE) Reproduce StataNow 19.5 SE oracle constants & timings
stata-se -b do benchmarks/stata_ivreg2_oracle.do
```

---

## 8. Repository Map

- `silicon/arm64.py` — Two-pass raw 32-bit AArch64 + 128-bit NEON machine-code encoder (Python stdlib only).
- `silicon/macho.py` — Standalone macOS ARM64 Mach-O emitter with inline SHA-256 `LC_CODE_SIGNATURE`.
- `silicon/runtime_helpers.py` — Direct XNU `svc #0x80` syscall helpers (`open`, `fstat64`, `mmap`, `read`, `write`, `exit`).
- `silicon/kernel_ivreg2.py` — Complete hardened IV econometrics machine-code emitter (`build/silicon_ivreg2`).
- `baselines/c/ivreg2_simd.c` — Matched 2×4 register-blocked `<arm_neon.h>` C baseline (`-O3` and `-O3 -ffast-math`).
- `baselines/c/ivreg2.c` — Unblocked scalar-loop `B=512` C baseline (`-O3` and `-O3 -ffast-math`).
- `baselines/python/ivreg2_ref.py` — Gram-based NumPy/SciPy reference implementation.
- `benchmarks/stata_ivreg2_oracle.do` — Reproducible StataNow 19.5 SE `ivregress` oracle verification & timing script.
- `scripts/build_data.py` — Primary-source downloader & `C2SIV001` packer with pinned SHA-256 enforcement.
- `scripts/verify.sh` — 6-gate local CI script (zero `.github/workflows`).
- `benchmarks/run_benchmarks.py` — Interleaved benchmark harness & chart generator (`assets/benchmark_ivreg2.png`).
- `tests/test_binary_hygiene.py` & `tests/test_parity.py` — Hygiene, zero-libc, NEON, privacy-leak, Parity Class A, QR oracle, and malformed-input safety tests.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (ivreg2-silicon):** **No for general production (`0.97×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Virtual tie (0.97×) vs matched 2×4 NEON-C (124.6 vs 120.8 ms); the 5.6× vs scalar C and 79× vs linearmodels come from 2×4 SYRK blocking + NEON, which Rust/C captures identically. Virtually all of the speedup over scalar C (`5.62×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `33,147 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Unblocked C (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`AK91: 2SLS / LIML / Fuller(1) / Two-Step GMM (HC & Cluster) + AR suite`) | **`124.61 ms`** (`1.00×`) | `120.84 ms` (**`0.97×`**) | `700.91 ms` (`5.62×`) | 9,854.11 ms (`79.1×` vs Python `linearmodels`; 13.5× single IV) |
| **Binary Footprint & Imports** | **`33,147 B`**, `118` NEON/Q ops, **`0` libc/libm imports** | `51,248 B` (`clang`/LLVM; same backend as `rustc`) | `51,160 B` (`clang`/LLVM + `libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

Live single-machine Apple M5 Max audit on the headline Angrist & Krueger (1991) workload (`N = 329,509`, `30` IVs, `51` clusters; `2` warmups + `21`-pair interleaved ABBA trials via `CNTVCT_EL0` / `mach_absolute_time`, excluding workspace allocation symmetrically on both sides):

| Field | Value |
| :--- | :--- |
| **`arm64_ms`** | **`84.345 ms`** median (min `83.895 ms`; pre-audit M5 Max `89.272 ms`, `+5.8%` / `-4.93 ms` speedup) |
| **`fair_c_ms`** | **`83.546 ms`** median (min `83.115 ms`; `clang -O3 -mcpu=native` strict IEEE-754 `<arm_neon.h>` `baselines/c/ivreg2_simd.c`) |
| **`live_ratio`** | **`0.991×`** (`0.9905×` = `fair_c_ms / arm64_ms`; median pairwise ABBA ratio `0.9908×`) |
| **`prior_ratio`** | `0.970×` (`120.84 ms / 124.61 ms` on prior Apple M5 run) |
| **`handicap_fixed`** | ARM64: replaced all `33` `eor.16b` vector zero-clears with `movi.2d #0` zero-idioms, converted all hot 2-branch inner loops (`_syrk_2x4_inner`, `_nd4_loop8`, `_hc_fill_i`, `_res_copy`/`_res_ki`, `_cl_i4_loop`/`_cl_i_loop`, `_mz_loop4`) to 1-branch loops with out-of-line cluster bounds trap, and added single-stream `_neon_ssq4` self-dot matching clang's inlined diagonal/RSS loops. NEON-C: added `restrict` qualifiers to `sc0..sc3` in `compute_cl_meat_4col` and `mat_*` helpers. |
| **`c_ffast_math_check`** | **PASS** — strict IEEE-754 (`clang -O3 -mcpu=native`, zero `-ffast-math`) used for `fair_c_ms`; max FP64 relative diff `7.20e-10` across all 161 AK91 metrics (`3.59e-11` Card 1-endog, `4.05e-11` Card 2-endog); `scripts/verify.sh` 6/6 gates PASS (`20/20` pytest). |
| **`verdict`** | **STATISTICAL TIE (`0.991×`)** — raw ARM64+NEON and matched strict IEEE-754 NEON-C converge within `0.95%` on Apple M5 Max once both sides are cleanly micro-architected (`5.85×` faster than unblocked scalar `-O3` C at `504.9 ms`). |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
