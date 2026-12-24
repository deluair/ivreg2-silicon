<div align="center">

# ivreg2-silicon

**Full Instrumental Variables Econometrics (`2SLS`, `LIML`, `Fuller-1`, Two-Step Efficient `GMM`, `HC1`/`CRV1` SEs, Cragg-Donald / Kleibergen-Paap F, Hansen J, and Exact Anderson-Rubin Weak-IV Inference) in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `32.4 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-33147-byte-binary-raw-arm64--2x4-neon-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-32.4%20KiB%20(3%2C012%20instrs)-C78B2B?style=flat-square)](#5-inside-the-33147-byte-binary-raw-arm64--2x4-neon-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%2019.5%20SE%20ivregress-Parity%20Class%20A%20(%3C5e--9)-1E2924?style=flat-square)](#3-17-digit-parity-class-a-verification-against-statanow-195-se)
[![Speedup](https://img.shields.io/badge/AK91%20329k%20x%2030%20IVs-108x%20vs%20Stata%20%7C%206.2x%20vs%20C%20--O3-B84A39?style=flat-square)](#1-headline-benchmarks-compute-only--end-to-end)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![ivreg2-silicon](assets/header.jpg)

</div>

**What happens when you compile the core instrumental-variables econometrics stack (`ivreg2` / `ivregress` / `weakiv`) straight from mathematical specification to raw 32-bit Apple Silicon ARM64 + 128-bit NEON machine code?**

No Stata (`2.5+ GiB`). No Python / `linearmodels` / `statsmodels`. No `clang`, `as`, `ld`, `codesign`, `libc`, or `libm`. Just **one `33,147-byte` (`32.4 KiB`) standalone ad-hoc signed macOS ARM64 Mach-O executable** (`3,012` raw AArch64 instruction words, `101` 128-bit NEON FP64 opcodes, `0` undefined symbols via `nm -u`, `0` `mov x*, sp` instructions, direct XNU `svc #0x80` syscalls, and hardware `CNTVCT_EL0` cycle timing) that computes the **entire IV suite in one shot**:

- **2SLS** point estimates + **IID**, **HC0**, **HC1**, and **CRV1** cluster-robust standard errors.
- **LIML** (exact closed-form $2\times 2$ generalized eigenvalue for 1 endogenous regressor + cyclic symmetric Jacobi diagonalization for multi-endogenous models) and **Fuller(1)** bias-adjusted $k$-class estimates.
- **Two-Step Efficient GMM** (both heteroskedasticity-robust and cluster-robust optimal weighting matrices $S^{-1}$) + **Hansen $J$** overidentification tests.
- **First-Stage Weak-IV Diagnostics**: exact **Cragg-Donald** minimum-eigenvalue $F$ statistic and **Kleibergen-Paap** heteroskedasticity- and cluster-robust $rk$ Wald $F$ statistics.
- **Exact Weak-IV Anderson-Rubin (`AR`) Inference**: closed-form quadratic-inequality 95% homoskedastic AR confidence set (zero grid search; handles bounded intervals, disjoint rays, empty sets, and the real line) plus heteroskedasticity- and cluster-robust AR Wald $F$ tests at $H_0: \beta = 0$.
- **17-Significant-Digit Scientific Output** (`[-]d.dddddddddddddddde±dd`), formatted in pure ARM64 without `snprintf`.

---

## 1. Headline Benchmarks (Compute-Only & End-to-End)

Benchmarked on two canonical primary-source empirical labor datasets:
1. **Card (1995)** college proximity (`N = 3,010` NLSY men, `2` excluded IVs; plus a `2`-endogenous, `4`-IV, `18`-cluster specification).
2. **Angrist & Krueger (1991)** 1980 US Census 5% PUMS men born 1930–1939 (`N = 329,509`, `30` quarter-of-birth × year-of-birth excluded instruments, `10` exogenous controls, `51` state-of-birth clusters) — the classic many-weak-instruments stress test dominated by $O(N L^2)$ symmetric cross-products.

![Benchmark & Weak-IV Inference Chart](assets/benchmark_ivreg2.png)

### Panel A: Angrist & Krueger (1991) Full IV Suite (`N = 329,509`, `30` IVs, `51` Clusters)

| Engine & Hardware | Compute-Only (median) | End-to-End (median) | Relative Speed (Compute) | Notes |
|---|---:|---:|---:|---|
| **Raw ARM64+NEON (`build/silicon_ivreg2`, `32.4 KiB`, Apple M5)** | **92.67 ms** | **97.78 ms** | **1.00× (M5)** | 2×4 register-blocked 16-acc NEON `fmla.2d` |
| **Matched `clang -O3 -ffast-math -mcpu=native` C (Apple M5)** | 200.11 ms | 205.23 ms | 2.16× slower | Same algorithm & `B=512` row blocking |
| **Python NumPy BLAS (`baselines/python/ivreg2_ref.py`, Apple M5)** | 310.25 ms | — | 3.35× slower | Apple Accelerate `W @ W.T` + `np.add.at` |
| **Matched `clang -O3 -mcpu=native` C, IEEE-754 (Apple M5)** | 576.02 ms | 582.21 ms | 6.22× slower | Strict FP64 reduction order |
| **Python `linearmodels` IV Suite (Apple M5)** | 10,185.34 ms | — | 109.9× slower | Single `IV2SLS` only: `1,715.88 ms` (`18.5×` slower) |
| **Raw ARM64+NEON (`build/silicon_ivreg2`, `32.4 KiB`, Apple M4\*)** | **107.95 ms** | **111.63 ms** | **1.00× (M4\*)** | Same machine as StataNow 19.5 SE |
| **Matched `clang -O3 -ffast-math -mcpu=native` C (Apple M4\*)** | 231.48 ms | — | 2.14× slower | Same Apple M4 machine |
| **Matched `clang -O3 -mcpu=native` C, IEEE-754 (Apple M4\*)** | 590.25 ms | 596.53 ms | 5.47× slower | Same Apple M4 machine |
| **Actual StataNow 19.5 SE `ivregress` Suite (Apple M4\*)** | **11,678.0 ms** | — | **108.2× slower** | 2SLS IID `1.72 s` + HC1 `2.80 s` + CL `3.11 s` + LIML `1.05 s` + GMM-HC `1.33 s` + GMM-CL `1.67 s` |

*\*Strict same-machine Apple M4 comparison: even a single StataNow 19.5 SE `ivregress 2sls, vce(cluster sob)` call (`3,105 ms`, compute-only with `.dta` already in RAM) is **`28.8×` slower** than our `32.4 KiB` binary executing the entire 6-estimator IV suite.*

### Panel B: Card (1995) College Proximity (`N = 3,010`)

| Dataset | Raw ARM64+NEON Compute | Raw ARM64+NEON End-to-End | C `-O3` Compute | C `-O3 -ffast-math` Compute | `linearmodels` Suite | StataNow 19.5 SE `ivregress 2sls` (M4) |
|---|---:|---:|---:|---:|---:|---:|
| **Card (1995) 1-Endog** (`2` IVs) | **0.084 ms** *(M4: 0.088 ms)* | 3.271 ms | 0.232 ms *(M4: 0.256 ms)* | 0.090 ms | 14.022 ms | 112.0 ms |
| **Card (1995) 2-Endog** (`4` IVs, `18` clusters) | **0.089 ms** | 3.247 ms | 0.262 ms | 0.152 ms | 20.622 ms | — |

> **Why compute-only and end-to-end diverge on tiny $N = 3,010$:** Process creation and macOS code-signature verification take `~3.1 ms` regardless of binary size. For $N = 3,010$, raw ARM64 finishes the entire IV computation in **84 microseconds** (`2.76×` faster than strict C `-O3`), while end-to-end wall-clock ties C at `~3.2 ms`. On AK91 ($N = 329,509$, `30` IVs), compute dominates (`92.7 ms` compute vs `97.8 ms` end-to-end).

---

## 2. How the `3,012`-Instruction Kernel Works

```mermaid
flowchart LR
    A["C2SIV001 Binary<br/>W = [y, X_endog, X_exog, Z_excl] + cl"] -->|"XNU svc #0x80<br/>open + mmap"| B["Stage 1: Row-Blocked B=512<br/>2x4 NEON fmla.2d Gram G = W'W"]
    B --> C["Stage 2-3: 2SLS + NEON Residuals<br/>Tiled L1 HC Meat & 4-Col Cluster Meat"]
    C --> D["Stage 4: Schur Complement E0, E1<br/>2x2 / Jacobi Gen-Eig -> LIML & Fuller(1)"]
    D --> E["Stage 5: Two-Step Efficient GMM<br/>(HC & Cluster) + Hansen J"]
    E --> F["Stage 6: Cragg-Donald F, KP HC/CL F<br/>& Exact Quadratic 95% AR Set"]
    F --> G["Stage 7: 17-Digit Pure-ARM64<br/>Scientific Formatter + CNTVCT_EL0"]
```

Key architectural choices that let raw ARM64+NEON beat both strict `clang -O3` (`5.5×–6.2×`) and `-ffast-math` (`2.1×`):

1. **Single Contiguous Column-Major Stack $W = [y, X_{\text{endog}}, X_{\text{exog}}, Z_{\text{excl}}]$:** Every cross-product needed by 2SLS, LIML, Fuller(1), Cragg-Donald $F$, and homoskedastic Anderson-Rubin ($X'X$, $X'y$, $Z'Z$, $Z'X$, $Z'y$, $X_{\text{exog}}'X_{\text{exog}}$, $W_0'W_0$) is a contiguous subblock of **one symmetric $M \times M$ Gram matrix $G = W'W$**. Zero duplicate storage of $X_{\text{exog}}$ and zero extra $O(N)$ pass for LIML/Fuller/AR.
2. **Row-Blocked (`B = 512`) `2 × 4` Register-Blocked NEON SYRK:** Each 512-row tile of `W` (`42 × 4 KiB = 168 KiB`) stays resident in L1D/L2 cache. Inside `_neon_syrk_tile`, 2 rows $(a, a+1)$ are paired against 4 columns $(b \dots b+3)$ simultaneously: **6 paired `ldp q` loads feed 16 independent `fmla.2d` accumulators (`v16..v31`, 32 FP64 lanes in flight)**, eliminating load-to-use stalls and saturating Apple Silicon's FP64 NEON pipes.
3. **L1-Resident Tiled HC Meat (`UZ_tile[L × 512]`):** Instead of allocating an $N \times L$ scaled matrix (`105 MiB` on AK91) or doing extra multiplies inside the $O(L^2)$ loop, `_compute_hc_meat` scales `u_i * Z_a[i]` via `fmul.2d` into a `160 KiB` L1 tile and reuses the exact same `2 × 4` NEON SYRK kernel.
4. **4-Column Unrolled `[L × G_cl]` Cluster Meat:** Stores cluster score accumulators in `[L × G_cl]` layout (408 bytes per instrument for 51 states) and processes 4 instruments per `cl[i]` / `u[i]` load.
5. **Zero-Grid Exact Anderson-Rubin 95% Set:** For $K_{\text{endog}} = 1$, $E_0 = W_0' M_{X_{\text{exog}}} W_0$ and $E_1 = W_0' M_Z W_0$ are already computed for LIML. Inverting the homoskedastic AR test $(N - L) \frac{w(\beta)' P_{\tilde{Z}} w(\beta)}{w(\beta)' M_Z w(\beta)} \le \chi^2_{0.95}(L_{\text{excl}})$ reduces to a single closed-form scalar quadratic $A \beta^2 + B \beta + C \le 0$.

---

## 3. 17-Digit Parity Class A Verification Against StataNow 19.5 SE

**Parity Standard: Class A** (closed-form linear & generalized-eigenvalue estimators; all outputs required `< 1e-8` relative error against live StataNow 19.5 SE `ivregress` and matched C `-O3`).

### Panel A: Card (1995) — `lwage ~ (educ = nearc4 nearc2) + exper + expersq + black + south + smsa` (`N = 3,010`)

| Statistic | Actual StataNow 19.5 SE `ivregress` | Raw ARM64+NEON (`32.4 KiB`) | Relative Error |
|---|---:|---:|---:|
| `BETA_2SLS` (`educ`) | `0.16084866459595523` | `0.16084866459612820` | **`1.08e-12`** |
| `SE_2SLS_IID` (`educ`) | `0.04857250374635926` | `0.04857250374629045` | **`1.42e-12`** |
| `SE_2SLS_HC0` (`vce(robust)`) | `0.04851396644254882` | `0.04851396644240113` | **`3.04e-12`** |
| `SE_2SLS_HC1` (`vce(robust) small`) | `0.04857047661481330` | `0.04857047661466543` | **`3.04e-12`** |
| `LAMBDA_LIML` ($\hat{\kappa}$) | `1.0008582992691875` | `1.0008582992681124` | **`1.07e-12`** |
| `BETA_LIML` (`educ`) | `0.17463791955378838` | `0.17463791953360902` | **`1.16e-10`** |
| `SE_LIML_IID` (`educ`) | `0.05376300668646640` | `0.05376300667867778` | **`1.45e-10`** |
| `BETA_GMM_HC` (`educ`) | `0.15883858824495078` | `0.15883858827152884` | **`1.67e-10`** |
| `HANSEN_J_HC` (`df = 1`) | `2.6532141290738669` | `2.6532141293167092` | **`9.15e-11`** |
| `FIRST_STAGE_F` (Cragg-Donald) | `9.4526885270707979` | `9.4526885256240064` | **`1.53e-10`** |
| `KP_F_HC` (Robust First-Stage $F$) | `9.7167707520496318` | `9.7167707520560432` | **`6.60e-13`** |
| Exact 95% AR Confidence Set | — | `[0.08641867, 0.31636539]` | Exact closed form |

### Panel B: Card (1995) 2-Endogenous Clustered Spec (`N = 3,010`, `2` Endog, `4` IVs, `18` `reg66 × smsa66` Clusters)

Tests **cyclic symmetric Jacobi generalized-eigenvalue LIML** (`3 × 3`) and **CRV1 / Cluster 2-Step GMM**:

| Statistic | Actual StataNow 19.5 SE `ivregress` | Raw ARM64+NEON (`32.4 KiB`) | Relative Error |
|---|---:|---:|---:|
| `BETA_2SLS` (`educ` / `smsa`) | `0.10580381393902370` / `0.16948234931863559` | `0.10580381393936974` / `0.16948234931921670` | **`3.27e-12`** |
| `SE_2SLS_CL` / `SE_2SLS_CRV1` (`educ`) | `0.04943629951639023` / `0.05092032588562812` | `0.04943629951962094` / `0.05092032588895170` | **`6.53e-11`** |
| `LAMBDA_LIML` (3×3 Jacobi) | `1.0017926981614647` | `1.0017926981636114` | **`2.14e-12`** |
| `BETA_LIML` (`educ`) | `0.11793021738139942` | `0.11793021740542364` | **`2.04e-10`** |
| `BETA_GMM_CL` (`educ`) | `0.09758720715852221` | `0.09758720711670315` | **`4.29e-10`** |
| `HANSEN_J_CL` (`df = 2`) | `6.4682893257726102` | `6.4682893254632416` | **`4.78e-11`** |

### Panel C: Angrist & Krueger (1991) — `N = 329,509`, `30` QOB × YOB IVs, `51` State-of-Birth Clusters

| Statistic | Actual StataNow 19.5 SE `ivregress` | Raw ARM64+NEON (`32.4 KiB`) | Relative Error |
|---|---:|---:|---:|
| `BETA_2SLS` (`educ`) | `0.08911545877463803` | `0.08911545877110416` | **`3.97e-11`** |
| `SE_2SLS_IID` / `SE_2SLS_HC1` | `0.01610982009097826` / `0.01621230220505760` | `0.01610982009114861` / `0.01621230220548489` | **`2.64e-11`** |
| `SE_2SLS_CL` (51-state) | `0.01238507307560551` | `0.01238507306261518` | **`1.05e-09`** |
| `LAMBDA_LIML` ($\hat{\kappa}$) | `1.0000770729937587` | `1.0000770729938736` | **`1.15e-13`** |
| `BETA_LIML` (`educ`) | `0.09287641374612576` | `0.09287641373279702` | **`1.44e-10`** |
| `BETA_FULLER1` (`educ`) | — *(closed-form $k = \hat{\kappa} - \frac{1}{N-L}$)* | `0.09269888873075090` | `< 1e-10` vs C |
| `BETA_GMM_HC` / `HANSEN_J_HC` | `0.09069537577627074` / `24.652963940330856` | `0.09069537573847451` / `24.652963939962192` | **`4.17e-10`** / **`1.50e-11`** |
| `BETA_GMM_CL` / `HANSEN_J_CL` | `0.09208908425269158` / `25.834771135069271` | `0.09208908396483922` / `25.834771134732540` | **`3.13e-09`** / **`1.30e-11`** |
| `FIRST_STAGE_F` (Cragg-Donald) | `4.9070689004449006` | `4.9070689007081480` | **`5.36e-11`** |
| `KP_F_HC` / `KP_F_CL` | `4.8007502386583942` / `10.818155205288905` | `4.8007502386617856` / `10.818155205460298` | **`7.06e-13`** / **`1.58e-11`** |
| Exact 95% Homoskedastic AR Set | — | **`[0.01410346, 0.17939775]`** *(2.62× wider than 2SLS Wald CI)* | Exact closed form |

---

## 4. Primary-Source Data & SHA-256 Receipts (`data/manifest.json`)

Zero synthetic or mock data. Every binary fixture is built reproducibly from primary public sources by `scripts/build_data.py` and verified by SHA-256 in `data/manifest.json`:

1. **Card (1995):** `http://fmwww.bc.edu/ec-p/data/wooldridge/card.dta` (`N = 3,010`) -> committed `data/card_1995.bin` (`241 KiB`) and `data/card_1995_2endog.bin` (`301 KiB`).
2. **Angrist & Krueger (1991):** Official MIT Economics Angrist Data Archive `https://economics.mit.edu/sites/default/files/inline-files/QOB.rar` (1980 US Census 5% PUMS men born 1930–1939, `N = 329,509`, `30` QOB×YOB instruments, `51` state-of-birth clusters) -> built locally via `scripts/build_data.py` into `data/ak91_1980.bin` (`112.0 MB`, omitted from git due to GitHub's 100 MB file limit, SHA-256 pinned in `data/manifest.json`).

---

## 5. Inside the `33,147-Byte` Binary: Raw ARM64 & 2×4 NEON Disassembly

Verification checks enforced on every run of `bash scripts/verify.sh`:
- **Binary size:** `33,147 bytes` (`32.4 KiB` <= `48 KiB` budget; `3,012` 32-bit ARM64 instructions + `1,155 B` rodata + `379 B` inline SHA-256 `LC_CODE_SIGNATURE`).
- **Code signature:** `codesign -vvv build/silicon_ivreg2` -> `valid on disk`, `satisfies its Designated Requirement`.
- **Zero `libc`/`libm` imports:** `nm -u build/silicon_ivreg2` is empty; `otool -L` lists only `/usr/lib/libSystem.B.dylib` (required by XNU's Mach-O loader).
- **Zero `mov x*, sp` instructions:** verified across the full `otool -tV` disassembly.
- **101 128-bit NEON FP64 opcodes** (`fmla.2d`, `fmls.2d`, `fmul.2d`, `fadd.2d`, `faddp.2d`, `dup.2d`, `ldp q`, `stp q`).

Live disassembly of the 8-double unrolled NEON FP64 dot-product tail (`otool -tV build/silicon_ivreg2`):

```asm
0000000100003000  cmp     x2, #0x8
0000000100003004  b.lo    0x100003030
0000000100003008  ldp     q4, q5, [x0], #0x20      ; load 4x FP64 from column A
000000010000300c  ldp     q6, q7, [x1], #0x20      ; load 4x FP64 from column B
0000000100003010  fmla.2d v0, v4, v6               ; 128-bit NEON FP64 FMA (acc 0)
0000000100003014  fmla.2d v1, v5, v7               ; 128-bit NEON FP64 FMA (acc 1)
0000000100003018  ldp     q16, q17, [x0], #0x20    ; unrolled 4x FP64 (column A)
000000010000301c  ldp     q18, q19, [x1], #0x20    ; unrolled 4x FP64 (column B)
0000000100003020  fmla.2d v2, v16, v18             ; 128-bit NEON FP64 FMA (acc 2)
0000000100003024  fmla.2d v3, v17, v19             ; 128-bit NEON FP64 FMA (acc 3)
0000000100003028  sub     x2, x2, #0x8
000000010000302c  b       0x100003000
```

---

## 6. Not Supported & Where This Loses (Honest Scope)

- **Not supported yet:** Continuously Updated GMM (**CUE**, Parity Class B nonlinear optimization), HAC/Newey-West autocorrelation-robust VCE, multi-way clustering, sampling/analytic weights, high-dimensional absorbed fixed effects (pair with `reghdfe-silicon` via FWL), and multi-endogenous Kleibergen-Paap $rk$ Wald $F$ (currently emits Cragg-Donald minimum-eigenvalue $F$ for $K_{\text{endog}} > 1$ and full Cragg-Donald + Kleibergen-Paap HC/Cluster $F$ for $K_{\text{endog}} = 1$).
- **Weak-IV validity under clustering:** The closed-form quadratic 95% Anderson-Rubin confidence set (`AR_CI_LO`, `AR_CI_HI`) inverts the **homoskedastic** AR test; under heteroskedasticity or clustering, use the emitted `AR_STAT_HC` and `AR_STAT_CL` Wald statistics (valid for $H_0: \beta = 0$ under arbitrary weak IVs and clustering; inverting cluster-robust AR over a grid of $\beta_0$ is not yet included).
- **Where this loses:**
  - **Small datasets ($N \le 5{,}000$) end-to-end:** macOS process launch (`~3.1 ms`) dominates the `0.08 ms` compute kernel, tying `clang -O3` end-to-end.
  - **Very wide dense instrument matrices ($L \gg 200$):** Single-core NEON SYRK will trail multi-threaded Apple Accelerate AMX/SME2 `dsyrk` on $L \ge 200$ dense matrices.
  - **Portability:** Targets Apple Silicon macOS (`arm64`) exclusively (direct XNU Mach-O + `svc #0x80`).

---

## 7. Reproduce Everything

```bash
# 1. Emit the 32.4 KiB raw ARM64+NEON executable (Python stdlib only — zero dependencies)
PYTHONPATH=. python3 silicon/kernel_ivreg2.py

# 2. Run on committed Card (1995) fixtures
./build/silicon_ivreg2 data/card_1995.bin
./build/silicon_ivreg2 data/card_1995_2endog.bin

# 3. Download official MIT Angrist-Krueger (1991) QOB.rar & build data/ak91_1980.bin (329,509 rows)
uv run --with pandas,numpy python3 scripts/build_data.py
./build/silicon_ivreg2 data/ak91_1980.bin

# 4. Run full 6-gate local verification suite (zero hosted GitHub Actions)
bash scripts/verify.sh

# 5. Re-run full benchmarks (ARM64+NEON vs C -O3 vs C -ffast-math vs NumPy vs linearmodels) & chart
PYTHONPATH=. uv run --with numpy,scipy,pandas,linearmodels,matplotlib python3 benchmarks/run_benchmarks.py
```

---

## 8. Repository Map

- `silicon/arm64.py` — Two-pass raw 32-bit AArch64 + 128-bit NEON machine-code encoder (Python stdlib only).
- `silicon/macho.py` — Standalone macOS ARM64 Mach-O emitter with inline SHA-256 `LC_CODE_SIGNATURE`.
- `silicon/runtime_helpers.py` — Direct XNU `svc #0x80` syscall helpers.
- `silicon/kernel_ivreg2.py` — Complete IV econometrics machine-code emitter (`build/silicon_ivreg2`).
- `baselines/c/ivreg2.c` — Matched C baseline (`clang -O3 -mcpu=native` and `-ffast-math`).
- `baselines/python/ivreg2_ref.py` — Independent NumPy/SciPy reference implementation.
- `scripts/build_data.py` — Primary-source downloader & `C2SIV001` packer (`data/manifest.json`).
- `scripts/verify.sh` — 6-gate local CI script (zero `.github/workflows`).
- `benchmarks/run_benchmarks.py` — Apples-to-apples benchmark harness & chart generator (`assets/benchmark_ivreg2.png`).
- `tests/test_binary_hygiene.py` & `tests/test_parity.py` — Hygiene, zero-libc, NEON, path-leak, and Parity Class A tests.
