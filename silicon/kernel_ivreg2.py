"""Pure raw ARM64 + 128-bit NEON machine-code emitter for `ivreg2-silicon`.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`) and Apple Silicon
hardware timer registers (`MRS CNTVCT_EL0` / `MRS CNTFRQ_EL0`).

Implements the complete IV econometrics suite on `C2SIV001` memory-mapped binaries:
  1. Row-blocked (B=512) 2x4 register-blocked 128-bit NEON FP64 Gram matrix G = W'W
  2. 2SLS point estimates + IID / HC0 / HC1 / CRV1 clustered SEs
  3. LIML (closed-form 2x2 for K_endog=1, cyclic symmetric Jacobi for K_endog>1) + Fuller(1)
  4. Two-Step Efficient GMM (HC & Cluster, unscaled inverse optimal-weight SEs) + Hansen J
  5. First-Stage F (Cragg-Donald minimum eigenvalue & Kleibergen-Paap HC / Cluster rk Wald F)
  6. Closed-Form Asymptotic chi2 95% Homoskedastic Anderson-Rubin Set + Robust/Cluster AR Wald F
  7. 17-significant-digit FP64 scientific notation output with NaN/Inf guards (pure ARM64, zero libc)

Exit codes:
  0: success
  1: missing CLI argument
  2: open() or fstat64() failed
  3: read(), truncated/undersized file, or mmap() failed
  4: invalid magic (expected C2SIV001)
  5: invalid header dimensions, overflow, misaligned N_stride, out-of-range cluster ID, or non-finite input
  6: numerically singular/rank-deficient matrix or non-positive variance/Cholesky diagonal
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SYS_CLOSE,
    SYS_FSTAT64,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    SYS_READ,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
)

MAGIC_U64 = struct.unpack("<Q", b"C2SIV001")[0]
TILE_B = 512

# Exact 95th percentiles of chi2(df) for df = 1..64 (verified against scipy.stats.chi2.ppf(0.95, df))
CHI2_95 = [
    0.0,
    3.8414588206941205,
    5.9914645471079799,
    7.8147279032511765,
    9.4877290367811540,
    11.070497693516351,
    12.591587243743977,
    14.067140449340167,
    15.507313055865453,
    16.918977604620444,
    18.307038053275146,
    19.675137572682495,
    21.026069817483069,
    22.362032494826938,
    23.684791304840580,
    24.995790139728619,
    26.296227604864242,
    27.587111638275328,
    28.869299430392633,
    30.143527205646144,
    31.410432844230925,
    32.670573340917308,
    33.924438471443807,
    35.172461626908039,
    36.415028501807299,
    37.652484133482766,
    38.885138659830019,
    40.113272069413625,
    41.337138151427403,
    42.556967804292661,
    43.772971825742161,
    44.985343280365136,
    46.194259520278486,
    47.399883919080906,
    48.602367367294164,
    49.801849568201831,
    50.998460165710611,
    52.192319730102902,
    53.383540622969313,
    54.572227758941743,
    55.758479278887023,
    56.942387146824089,
    58.124037680868035,
    59.303512026899796,
    60.480886582336446,
    61.656233376279566,
    62.829620411408158,
    64.001111972218027,
    65.170768903569822,
    66.338648862968796,
    67.504806549541200,
    68.669293912285781,
    69.832160339848144,
    70.993452833782271,
    72.153216167023089,
    73.311493029083238,
    74.468324159309361,
    75.623748469376054,
    76.777803156061495,
    77.930523805230422,
    79.081944487848745,
    80.232097848762720,
    81.381015188899113,
    82.528726541471798,
    83.675260742720965,
]

# Heap-resident STATE control block (base held in X28; zero `mov x*, sp`!)
STATE = 28
STATE_HDR_BYTES = 1024

S_FILE_PTR = 0
S_FILE_SIZE = 8
S_WS_SIZE = 16
S_N = 24
S_KENDOG = 32
S_KEXOG = 40
S_LEXCL = 48
S_GCL = 56
S_NSTRIDE = 64
S_K = 72
S_L = 80
S_M = 88
S_P = 96

S_W_PTR = 104
S_X_PTR = 112
S_Z_PTR = 120
S_CL_PTR = 128

# Workspace pointers (relocated by adding STATE base X28)
S_G = 136
S_ZTZ = 144
S_ZTZ_INV = 152
S_ZTX = 160
S_ZTY = 168
S_XTX = 176
S_XTY = 184
S_PZX = 192
S_PZY = 200
S_A2SLS = 208
S_A2SLS_INV = 216
S_RHS2SLS = 224
S_BETA2SLS = 232
S_B2SLS = 240
S_U = 248
S_UZ_TILE = 256
S_SHC = 264
S_SCL = 272
S_SCORES = 280
S_AUG = 288
S_TMP1 = 296
S_TMP2 = 304
S_VK = 312
S_SE_IID = 320
S_SE_HC0 = 328
S_SE_HC1 = 336
S_SE_CL = 344
S_SE_CRV1 = 352
S_XEX_XEX = 360
S_XEX_INV = 368
S_W0_XEX = 376
S_W0_Z = 384
S_E0 = 392
S_E1 = 400
S_EIG_SCR = 408
S_HK = 416
S_HK_INV = 424
S_RHSK = 432
S_BETA_LIML = 440
S_SE_LIML = 448
S_BETA_FUL = 456
S_WOPT = 464
S_AGMM = 472
S_AGMM_INV = 480
S_RHSGMM = 488
S_BETA_GMM_HC = 496
S_SE_GMM_HC = 504
S_BETA_GMM_CL = 512
S_SE_GMM_CL = 520
S_MVEC = 528
S_WMVEC = 536
S_VEXCL = 544
S_VEXCL_INV = 552
WS_SLOT_FIRST = S_G
WS_SLOT_LAST = S_VEXCL_INV

# Computed scalars
S_T_START = 560
S_COMPUTE_MS = 568
S_LAMBDA_LIML = 576
S_HANSEN_J_HC = 584
S_HANSEN_J_CL = 592
S_F_CD = 600
S_F_KP_HC = 608
S_F_KP_CL = 616
S_AR_F_IID = 624
S_AR_CHI2_IID = 632
S_AR_CI_TYPE = 640
S_AR_CI_LO = 648
S_AR_CI_HI = 656
S_AR_F_HC = 664
S_AR_F_CL = 672
S_TMP_PTR = 680


def _ld(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ldd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _std(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_rodata_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_two", 2.0)
    asm.add_f64_const("c_four", 4.0)
    asm.add_f64_const("c_ten", 10.0)
    asm.add_f64_const("c_tenth", 0.1)
    asm.add_f64_const("c_1e3", 1000.0)
    asm.add_f64_const("c_1e16", 1e16)
    asm.add_f64_const("c_eps_piv_rel", 1e-12)
    asm.add_f64_const("c_eps_abs", 1e-300)
    asm.add_f64_const("c_eps_ar", 1e-13)
    asm.add_f64_const("c_eps_off", 1e-30)
    asm.add_f64_const("c_eps_apq", 1e-16)
    asm.add_f64_const("c_pos_inf", float("inf"))
    asm.add_f64_const("c_neg_inf", float("-inf"))
    asm.add_f64_const("c_wh_z", 1.6448536269514722)
    asm.add_f64_const("c_2_9", 2.0 / 9.0)

    # Power-of-10 ladder for 17-digit scientific formatter
    for exp in (128, 64, 32, 16, 8, 4, 2, 1):
        asm.add_f64_const(f"c_p1e{exp}", float(f"1e+{exp}"))
        asm.add_f64_const(f"c_m1e{exp}", float(f"1e-{exp}"))

    # 65-entry exact chi2_95 lookup table (520 bytes)
    asm.add_rodata("tbl_chi2_95", b"".join(struct.pack("<d", v) for v in CHI2_95), align=8)
    asm.add_rodata("str_zero_sci", b"0.0000000000000000e+00", align=4)
    asm.add_rodata("str_nan", b"nan", align=4)
    asm.add_rodata("str_inf", b"inf", align=4)
    asm.add_rodata("str_ninf", b"-inf", align=4)
    asm.add_rodata("str_nl", b"\n", align=4)
    asm.add_rodata("str_eq", b"=", align=4)


# =====================================================================
# Subroutines: Formatting & Printing (Zero libc!)
# =====================================================================


def _emit_print_u64(asm: Arm64Asm) -> None:
    """Print unsigned X0 in decimal to stdout. Preserves X19-X28, FP, LR."""
    asm.label("_print_u64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 48)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 47)
    asm.movz(15, 10)
    asm.label("_pu64_loop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, "_pu64_loop")
    asm.add_imm(2, SP, 47)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 48)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_print_f64_17(asm: Arm64Asm) -> None:
    """Print D0 in 17-significant-digit scientific notation: [-]d.dddddddddddddddde[+-]dd(d).

    Handles IEEE-754 NaN ("nan") and +/-Inf ("inf" / "-inf") explicitly before normalization.
    Zero libc! Preserves X19-X28, FP, LR. Clobbers X0-X16, D0-D4.
    """
    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Explicit IEEE-754 NaN / +/-Inf check via raw 64-bit exponent [62:52] == 0x7FF
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_pf17_finite")
    asm.ubfx(11, 9, 0, 52)
    asm.cbz(11, "_pf17_is_inf")
    asm.movz(0, 1)
    asm.adr(1, "str_nan")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_ret")

    asm.label("_pf17_is_inf")
    asm.tbnz(9, 63, "_pf17_is_ninf")
    asm.movz(0, 1)
    asm.adr(1, "str_inf")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_ret")

    asm.label("_pf17_is_ninf")
    asm.movz(0, 1)
    asm.adr(1, "str_ninf")
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_ret")

    # Check exact zero
    asm.label("_pf17_finite")
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_pf17_nonzero")
    asm.movz(0, 1)
    asm.adr(1, "str_zero_sci")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.label("_pf17_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_pf17_nonzero")
    asm.movz(9, 0)  # x9 = is_neg
    asm.b_cond("gt", "_pf17_pos")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_pf17_pos")

    # Normalize d0 into [1.0, 10.0) while tracking signed decimal exponent in x10
    asm.movz(10, 0)  # exp10 = 0
    asm.ldr_d_lit(1, "c_ten")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_pf17_check_lt1")

    for step in (128, 64, 32, 16, 8, 4, 2, 1):
        skip_lbl = f"_pf17_dn_{step}"
        asm.ldr_d_lit(1, f"c_p1e{step}")
        asm.fcmp_d(0, 1)
        asm.b_cond("mi", skip_lbl)
        asm.ldr_d_lit(2, f"c_m1e{step}")
        asm.fmul_d(0, 0, 2)
        asm.add_imm(10, 10, step)
        asm.label(skip_lbl)
    asm.b("_pf17_norm_done")

    asm.label("_pf17_check_lt1")
    asm.ldr_d_lit(1, "c_one")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_pf17_norm_done")

    for step in (128, 64, 32, 16, 8, 4, 2):
        skip_lbl = f"_pf17_up_{step}"
        asm.ldr_d_lit(1, f"c_m1e{step}")
        asm.fcmp_d(0, 1)
        asm.b_cond("ge", skip_lbl)
        asm.ldr_d_lit(2, f"c_p1e{step}")
        asm.fmul_d(0, 0, 2)
        asm.sub_imm(10, 10, step)
        asm.label(skip_lbl)

    # Final single-step checks to bring into [1.0, 10.0)
    asm.label("_pf17_up1_loop")
    asm.ldr_d_lit(1, "c_one")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_pf17_norm_done")
    asm.ldr_d_lit(2, "c_ten")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 1)
    asm.b("_pf17_up1_loop")

    asm.label("_pf17_norm_done")
    asm.ldr_d_lit(1, "c_ten")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_pf17_scale")
    asm.ldr_d_lit(2, "c_tenth")
    asm.fmul_d(0, 0, 2)
    asm.add_imm(10, 10, 1)

    # Mantissa = floor(d0 * 1e16 + 0.5), in [10^16, 10^17]
    asm.label("_pf17_scale")
    asm.ldr_d_lit(1, "c_1e16")
    asm.ldr_d_lit(2, "c_half")
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(11, 0)  # x11 = 17-digit integer mantissa

    # Check carry into 10^17
    asm.mov_imm64(12, 100_000_000_000_000_000)
    asm.cmp(11, 12)
    asm.b_cond("lo", "_pf17_no_carry")
    asm.movz(15, 10)
    asm.udiv(11, 11, 15)
    asm.add_imm(10, 10, 1)
    asm.label("_pf17_no_carry")

    # Build output string backwards from SP + 63
    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)

    # Exponent sign & magnitude
    asm.movz(13, 43)  # '+'
    asm.cmp_imm(10, 0)
    asm.b_cond("ge", "_pf17_exp_pos")
    asm.movz(13, 45)  # '-'
    asm.neg(10, 10)
    asm.label("_pf17_exp_pos")

    # Emit exponent digits (at least 2 digits, 3 if >= 100)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)  # ones digit
    asm.mov(10, 6)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)  # tens digit
    asm.cbz(6, "_pf17_exp_done")
    asm.add_imm(7, 6, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)  # hundreds digit
    asm.label("_pf17_exp_done")

    # Emit sign and 'e'
    asm.sub_imm(14, 14, 1)
    asm.strb(13, 14, 0)
    asm.movz(7, 101)  # 'e'
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Emit 16 fractional digits
    asm.movz(8, 16)
    asm.label("_pf17_frac_loop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_pf17_frac_loop")

    # Decimal point '.' and leading digit
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.add_imm(7, 11, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Optional minus sign
    asm.cbz(9, "_pf17_write")
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    asm.label("_pf17_write")
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_print_kv_helpers(asm: Arm64Asm) -> None:
    """Emit compact KEY=VAL printing helpers."""
    # _print_kv_f64: x0 = prefix_ptr, x1 = prefix_len, d0 = val
    asm.label("_print_kv_f64")
    asm.stp_pre(FP, LR, SP, -32)
    asm.str_d(0, SP, 16)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldr_d(0, SP, 16)
    asm.bl("_print_f64_17")
    asm.movz(0, 1)
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldp_post(FP, LR, SP, 32)
    asm.ret()

    # _print_kv_u64: x0 = prefix_ptr, x1 = prefix_len, x2 = u64 val
    asm.label("_print_kv_u64")
    asm.stp_pre(FP, LR, SP, -32)
    asm.str(2, SP, 16)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldr(0, SP, 16)
    asm.bl("_print_u64")
    asm.movz(0, 1)
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldp_post(FP, LR, SP, 32)
    asm.ret()

    # _print_vec_f64: x0 = prefix_ptr (e.g. "BETA_2SLS_"), x1 = prefix_len, x2 = vec_ptr, x3 = K
    asm.label("_print_vec_f64")
    asm.stp_pre(FP, LR, SP, -48)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # prefix_ptr
    asm.mov(20, 1)  # prefix_len
    asm.mov(21, 2)  # vec_ptr
    asm.mov(22, 3)  # K
    asm.movz(23, 0)  # k = 0
    asm.label("_pvec_loop")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_pvec_done")
    # Write prefix
    asm.movz(0, 1)
    asm.mov(1, 19)
    asm.mov(2, 20)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    # Write index k
    asm.mov(0, 23)
    asm.bl("_print_u64")
    # Write '='
    asm.movz(0, 1)
    asm.adr(1, "str_eq")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    # Write value
    asm.ldr_d_reg_lsl3(0, 21, 23)
    asm.bl("_print_f64_17")
    # Write '\n'
    asm.movz(0, 1)
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(23, 23, 1)
    asm.b("_pvec_loop")
    asm.label("_pvec_done")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 48)
    asm.ret()


# =====================================================================
# Subroutines: NEON 128-bit FP64 Vector & Matrix Algebra
# =====================================================================


def _emit_mat_zero(asm: Arm64Asm) -> None:
    """Zero x1 FP64 doubles starting at x0. Preserves X19-X28."""
    asm.label("_mat_zero")
    asm.movi_2d_zero(0)
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", "_mz_tail_chk")
    asm.label("_mz_loop4")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 4)
    asm.cmp_imm(1, 4)
    asm.b_cond("hs", "_mz_loop4")
    asm.label("_mz_tail_chk")
    asm.cbz(1, "_mz_done")
    asm.label("_mz_tail")
    asm.str_d_post(0, 0, 8)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_mz_tail")
    asm.label("_mz_done")
    asm.ret()


def _emit_neon_dot4(asm: Arm64Asm) -> None:
    """4-accumulator 8-double unrolled NEON FP64 dot product.

    Input:  x0 = pa, x1 = pb, x2 = n (multiple of 4)
    Output: d0 = sum_{i=0}^{n-1} pa[i] * pb[i]
    Clobbers x0-x2, v0-v7, v16-v19. Preserves X19-X28.
    """
    asm.label("_neon_dot4")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(2)
    asm.movi_2d_zero(3)

    asm.cmp_imm(2, 8)
    asm.b_cond("lo", "_nd4_rem4")
    asm.label("_nd4_loop8")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(1, 5, 7)
    asm.ldp_q_post(16, 17, 0, 32)
    asm.ldp_q_post(18, 19, 1, 32)
    asm.fmla_2d(2, 16, 18)
    asm.fmla_2d(3, 17, 19)
    asm.sub_imm(2, 2, 8)
    asm.cmp_imm(2, 8)
    asm.b_cond("hs", "_nd4_loop8")

    asm.label("_nd4_rem4")
    asm.cbz(2, "_nd4_reduce")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(1, 5, 7)

    asm.label("_nd4_reduce")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(0, 0, 2)
    asm.faddp_d(0, 0)
    asm.ret()

    # _neon_ssq4: 4-accumulator 8-double unrolled NEON FP64 self-dot (single load stream).
    # Input:  x0 = pa, x1 = n (multiple of 4)
    # Output: d0 = sum_{i=0}^{n-1} pa[i] * pa[i]
    asm.label("_neon_ssq4")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(2)
    asm.movi_2d_zero(3)

    asm.cmp_imm(1, 8)
    asm.b_cond("lo", "_ns4_rem4")
    asm.label("_ns4_loop8")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.fmla_2d(0, 4, 4)
    asm.fmla_2d(1, 5, 5)
    asm.ldp_q_post(16, 17, 0, 32)
    asm.fmla_2d(2, 16, 16)
    asm.fmla_2d(3, 17, 17)
    asm.sub_imm(1, 1, 8)
    asm.cmp_imm(1, 8)
    asm.b_cond("hs", "_ns4_loop8")

    asm.label("_ns4_rem4")
    asm.cbz(1, "_ns4_reduce")
    asm.ldp_q_post(4, 5, 0, 32)
    asm.fmla_2d(0, 4, 4)
    asm.fmla_2d(1, 5, 5)

    asm.label("_ns4_reduce")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(0, 0, 2)
    asm.faddp_d(0, 0)
    asm.ret()


def _emit_neon_syrk_tile(asm: Arm64Asm) -> None:
    """2x4 register-blocked NEON FP64 symmetric Gram accumulation for one row tile.

    Accumulates upper triangle of out[a*M + b] += dot(col_a, col_b) over `blen` doubles.
    Processes 2 rows (a, a+1) x 4 cols (b..b+3) simultaneously: 6 paired NEON loads feed
    16 independent `fmla.2d` accumulators (v16..v31 = 32 FP64 lanes in flight).
    Input:
      x0 = tile_base (ptr to col 0 at current blk)
      x1 = col_stride_bytes (distance in bytes between col a and col a+1)
      x2 = M (number of columns)
      x3 = blen (tile length in doubles, multiple of 4)
      x4 = out (M x M FP64 accumulator)
    Preserves X19-X28, FP, LR.
    """
    asm.label("_neon_syrk_tile")
    asm.stp_pre(FP, LR, SP, -96)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)
    asm.stp(25, 26, SP, 64)
    asm.str(27, SP, 80)

    asm.mov(19, 0)  # x19 = base
    asm.mov(20, 1)  # x20 = col_stride_bytes
    asm.mov(21, 2)  # x21 = M
    asm.mov(22, 3)  # x22 = blen
    asm.mov(23, 4)  # x23 = out
    asm.movz(24, 0)  # x24 = a = 0

    # ---- 2-row outer loop: while (a + 2 <= M) ----
    asm.label("_syrk_a2_loop")
    asm.add_imm(9, 24, 2)
    asm.cmp(9, 21)
    asm.b_cond("hi", "_syrk_a1_loop")

    # x25 = pa0 = base + a * stride; x27 = out_row0 = out + a * M * 8
    asm.mul(9, 24, 20)
    asm.add(25, 19, 9)
    asm.mul(9, 24, 21)
    asm.add(27, 23, 9, shift_lsl=3)

    # Diagonal 2x2 corner: (a,a), (a,a+1), (a+1,a+1) via _neon_ssq4 / _neon_dot4
    asm.mov(0, 25)
    asm.mov(1, 22)
    asm.bl("_neon_ssq4")
    asm.ldr_d_reg_lsl3(1, 27, 24)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 27, 24)

    asm.add(1, 25, 20)  # pa1
    asm.mov(0, 25)
    asm.mov(2, 22)
    asm.bl("_neon_dot4")
    asm.add_imm(9, 24, 1)
    asm.ldr_d_reg_lsl3(1, 27, 9)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 27, 9)

    asm.add(0, 25, 20)  # pa1
    asm.mov(1, 22)
    asm.bl("_neon_ssq4")
    asm.add(10, 27, 21, shift_lsl=3)  # out_row1
    asm.add_imm(9, 24, 1)
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 10, 9)

    # 2x4 inner loop for b = a + 2 while (b + 4 <= M)
    asm.add_imm(26, 24, 2)  # b = a + 2
    asm.label("_syrk_2x4_loop")
    asm.add_imm(9, 26, 4)
    asm.cmp(9, 21)
    asm.b_cond("hi", "_syrk_2x1_loop")

    asm.mov(10, 25)  # pa0
    asm.add(11, 25, 20)  # pa1
    asm.mul(9, 26, 20)
    asm.add(12, 19, 9)  # pb0
    asm.add(13, 12, 20)  # pb1
    asm.add(14, 13, 20)  # pb2
    asm.add(15, 14, 20)  # pb3

    for v in range(16, 32):
        asm.movi_2d_zero(v)

    asm.mov(16, 22)  # rem = blen (mult of 4)
    asm.cbz(16, "_syrk_2x4_store")
    asm.label("_syrk_2x4_inner")
    asm.ldp_q_post(0, 1, 10, 32)  # a0[0..3]
    asm.ldp_q_post(2, 3, 11, 32)  # a1[0..3]
    asm.ldp_q_post(4, 5, 12, 32)  # b0[0..3]
    asm.fmla_2d(16, 0, 4)
    asm.fmla_2d(24, 1, 5)
    asm.fmla_2d(20, 2, 4)
    asm.fmla_2d(28, 3, 5)
    asm.ldp_q_post(6, 7, 13, 32)  # b1[0..3]
    asm.fmla_2d(17, 0, 6)
    asm.fmla_2d(25, 1, 7)
    asm.fmla_2d(21, 2, 6)
    asm.fmla_2d(29, 3, 7)
    asm.ldp_q_post(4, 5, 14, 32)  # b2[0..3]
    asm.fmla_2d(18, 0, 4)
    asm.fmla_2d(26, 1, 5)
    asm.fmla_2d(22, 2, 4)
    asm.fmla_2d(30, 3, 5)
    asm.ldp_q_post(6, 7, 15, 32)  # b3[0..3]
    asm.fmla_2d(19, 0, 6)
    asm.fmla_2d(27, 1, 7)
    asm.fmla_2d(23, 2, 6)
    asm.fmla_2d(31, 3, 7)
    asm.subs_imm(16, 16, 4)
    asm.b_cond("ne", "_syrk_2x4_inner")

    asm.label("_syrk_2x4_store")
    asm.add(9, 27, 26, shift_lsl=3)  # &out[a, b]
    asm.add(10, 9, 21, shift_lsl=3)  # &out[a+1, b]
    for k in range(4):
        va0, vb0 = 16 + k, 24 + k
        asm.fadd_2d(va0, va0, vb0)
        asm.faddp_d(va0, va0)
        asm.ldr_d(0, 9, k * 8)
        asm.fadd_d(0, 0, va0)
        asm.str_d(0, 9, k * 8)

        va1, vb1 = 20 + k, 28 + k
        asm.fadd_2d(va1, va1, vb1)
        asm.faddp_d(va1, va1)
        asm.ldr_d(0, 10, k * 8)
        asm.fadd_d(0, 0, va1)
        asm.str_d(0, 10, k * 8)

    asm.add_imm(26, 26, 4)
    asm.b("_syrk_2x4_loop")

    # Remaining 1..3 columns for rows (a, a+1)
    asm.label("_syrk_2x1_loop")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_syrk_a2_next")
    asm.mov(0, 25)
    asm.mul(9, 26, 20)
    asm.add(1, 19, 9)
    asm.mov(2, 22)
    asm.bl("_neon_dot4")
    asm.ldr_d_reg_lsl3(1, 27, 26)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 27, 26)

    asm.add(0, 25, 20)
    asm.mul(9, 26, 20)
    asm.add(1, 19, 9)
    asm.mov(2, 22)
    asm.bl("_neon_dot4")
    asm.add(10, 27, 21, shift_lsl=3)
    asm.ldr_d_reg_lsl3(1, 10, 26)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 10, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_syrk_2x1_loop")

    asm.label("_syrk_a2_next")
    asm.add_imm(24, 24, 2)
    asm.b("_syrk_a2_loop")

    # ---- Remaining odd last row (if M is odd) ----
    asm.label("_syrk_a1_loop")
    asm.cmp(24, 21)
    asm.b_cond("hs", "_syrk_done")
    asm.mul(9, 24, 20)
    asm.add(25, 19, 9)
    asm.mul(9, 24, 21)
    asm.add(27, 23, 9, shift_lsl=3)
    asm.mov(0, 25)
    asm.mov(1, 22)
    asm.bl("_neon_ssq4")
    asm.ldr_d_reg_lsl3(1, 27, 24)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 27, 24)

    asm.label("_syrk_done")
    asm.ldr(27, SP, 80)
    asm.ldp(25, 26, SP, 64)
    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 96)
    asm.ret()


def _emit_mat_mirror(asm: Arm64Asm) -> None:
    """Mirror upper triangle of symmetric n x n matrix x0 to lower triangle (x1 = n)."""
    asm.label("_mat_mirror")
    asm.movz(9, 0)  # i = 0
    asm.label("_mmir_i")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_mmir_done")
    asm.add_imm(10, 9, 1)  # j = i + 1
    asm.label("_mmir_j")
    asm.cmp(10, 1)
    asm.b_cond("hs", "_mmir_inext")
    asm.mul(11, 9, 1)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 0, 11)
    asm.mul(12, 10, 1)
    asm.add(12, 12, 9)
    asm.str_d_reg_lsl3(0, 0, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_mmir_j")
    asm.label("_mmir_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_mmir_i")
    asm.label("_mmir_done")
    asm.ret()


def _emit_mat_mul_family(asm: Arm64Asm) -> None:
    """Emit _mat_mul (A*B), _mat_tmul (A'*B), _mat_mult (A*B').

    Args: x0=A, x1=B, x2=C, x3=r (or m for tmul), x4=m (or r for tmul), x5=c.
    Preserves X19-X28.
    """
    # _mat_mul: C(r x c) = A(r x m) * B(m x c); x3=r, x4=m, x5=c
    asm.label("_mat_mul")
    asm.movz(9, 0)  # i = 0
    asm.label("_mm_i")
    asm.cmp(9, 3)
    asm.b_cond("hs", "_mm_done")
    asm.movz(10, 0)  # j = 0
    asm.label("_mm_j")
    asm.cmp(10, 5)
    asm.b_cond("hs", "_mm_inext")
    asm.movi_2d_zero(0)
    asm.mul(12, 9, 4)  # i * m
    asm.movz(11, 0)  # k = 0
    asm.label("_mm_k")
    asm.cmp(11, 4)
    asm.b_cond("hs", "_mm_store")
    asm.add(13, 12, 11)
    asm.ldr_d_reg_lsl3(1, 0, 13)  # A[i*m + k]
    asm.mul(14, 11, 5)
    asm.add(14, 14, 10)
    asm.ldr_d_reg_lsl3(2, 1, 14)  # B[k*c + j]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_mm_k")
    asm.label("_mm_store")
    asm.mul(13, 9, 5)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 2, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_mm_j")
    asm.label("_mm_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_mm_i")
    asm.label("_mm_done")
    asm.ret()

    # _mat_tmul: C(r x c) = A'(r x m) * B(m x c), A is (m x r); x3=m, x4=r, x5=c
    asm.label("_mat_tmul")
    asm.movz(9, 0)  # i = 0..r-1
    asm.label("_mtm_i")
    asm.cmp(9, 4)
    asm.b_cond("hs", "_mtm_done")
    asm.movz(10, 0)  # j = 0..c-1
    asm.label("_mtm_j")
    asm.cmp(10, 5)
    asm.b_cond("hs", "_mtm_inext")
    asm.movi_2d_zero(0)
    asm.movz(11, 0)  # k = 0..m-1
    asm.label("_mtm_k")
    asm.cmp(11, 3)
    asm.b_cond("hs", "_mtm_store")
    asm.mul(13, 11, 4)
    asm.add(13, 13, 9)
    asm.ldr_d_reg_lsl3(1, 0, 13)  # A[k*r + i]
    asm.mul(14, 11, 5)
    asm.add(14, 14, 10)
    asm.ldr_d_reg_lsl3(2, 1, 14)  # B[k*c + j]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_mtm_k")
    asm.label("_mtm_store")
    asm.mul(13, 9, 5)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 2, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_mtm_j")
    asm.label("_mtm_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_mtm_i")
    asm.label("_mtm_done")
    asm.ret()

    # _mat_mult: C(r x c) = A(r x m) * B'(m x c), B is (c x m); x3=r, x4=m, x5=c
    asm.label("_mat_mult")
    asm.movz(9, 0)  # i = 0..r-1
    asm.label("_mmt_i")
    asm.cmp(9, 3)
    asm.b_cond("hs", "_mmt_done")
    asm.mul(12, 9, 4)  # i * m
    asm.movz(10, 0)  # j = 0..c-1
    asm.label("_mmt_j")
    asm.cmp(10, 5)
    asm.b_cond("hs", "_mmt_inext")
    asm.mul(14, 10, 4)  # j * m
    asm.movi_2d_zero(0)
    asm.movz(11, 0)  # k = 0..m-1
    asm.label("_mmt_k")
    asm.cmp(11, 4)
    asm.b_cond("hs", "_mmt_store")
    asm.add(13, 12, 11)
    asm.ldr_d_reg_lsl3(1, 0, 13)  # A[i*m + k]
    asm.add(15, 14, 11)
    asm.ldr_d_reg_lsl3(2, 1, 15)  # B[j*m + k]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_mmt_k")
    asm.label("_mmt_store")
    asm.mul(13, 9, 5)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 2, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_mmt_j")
    asm.label("_mmt_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_mmt_i")
    asm.label("_mmt_done")
    asm.ret()


def _emit_mat_inv(asm: Arm64Asm) -> None:
    """Gauss-Jordan n x n matrix inversion with partial pivoting and scale-aware singularity guard.

    Input: x0 = A, x1 = Ainv, x2 = n, x3 = aug (n x 2n scratch).
    Preserves X19-X28, FP, LR. Exits with code 6 on singular, zero, or non-finite matrix.
    """
    asm.label("_mat_inv")
    asm.stp_pre(FP, LR, SP, -96)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)
    asm.stp(25, 26, SP, 64)

    asm.mov(19, 0)  # A
    asm.mov(20, 1)  # Ainv
    asm.mov(21, 2)  # n
    asm.mov(22, 3)  # aug
    asm.lsl_imm(23, 21, 1)  # w = 2 * n

    asm.ldr_d_lit(6, "c_one")
    asm.movi_2d_zero(7)
    asm.movi_2d_zero(5)  # d5 = max_abs(A)

    # Build [A | I] while tracking max_abs(A) in d5
    asm.movz(9, 0)  # i
    asm.label("_inv_init_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_inv_elim")
    asm.movz(10, 0)  # j
    asm.label("_inv_init_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_inv_init_inext")
    asm.mul(11, 9, 21)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 19, 11)
    asm.fabs_d(1, 0)
    asm.fcmp_d(1, 5)
    asm.b_cond("ls", "_inv_max_skip")
    asm.fmov_d(5, 1)
    asm.label("_inv_max_skip")
    asm.mul(12, 9, 23)
    asm.add(13, 12, 10)
    asm.str_d_reg_lsl3(0, 22, 13)
    asm.add(13, 13, 21)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_inv_set_one")
    asm.str_d_reg_lsl3(7, 22, 13)
    asm.b("_inv_init_jnext")
    asm.label("_inv_set_one")
    asm.str_d_reg_lsl3(6, 22, 13)
    asm.label("_inv_init_jnext")
    asm.add_imm(10, 10, 1)
    asm.b("_inv_init_j")
    asm.label("_inv_init_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_init_i")

    # Verify max_abs(A) is finite and > 1e-300; compute scale-aware pivot threshold 1e-12 * max_abs
    asm.label("_inv_elim")
    asm.fmov_x_d(9, 5)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("ne", "_inv_scale_fin")
    emit_exit(asm, 6)
    asm.label("_inv_scale_fin")
    asm.ldr_d_lit(1, "c_eps_abs")
    asm.fcmp_d(5, 1)
    asm.b_cond("gt", "_inv_scale_ok")
    emit_exit(asm, 6)
    asm.label("_inv_scale_ok")
    asm.ldr_d_lit(1, "c_eps_piv_rel")
    asm.fmul_d(5, 5, 1)
    asm.str_d(5, SP, 80)  # [SP, #80] = piv_thresh

    # Gauss-Jordan elimination over col = 0..n-1
    asm.movz(24, 0)  # col
    asm.label("_inv_col")
    asm.cmp(24, 21)
    asm.b_cond("hs", "_inv_copy_out")

    # Partial pivot search
    asm.mov(25, 24)  # piv = col
    asm.mul(9, 24, 23)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.fabs_d(0, 0)  # d0 = maxv

    asm.add_imm(10, 24, 1)  # r = col + 1
    asm.label("_inv_piv_loop")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_inv_piv_check")
    asm.mul(11, 10, 23)
    asm.add(11, 11, 24)
    asm.ldr_d_reg_lsl3(1, 22, 11)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", "_inv_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(25, 10)
    asm.label("_inv_piv_next")
    asm.add_imm(10, 10, 1)
    asm.b("_inv_piv_loop")

    asm.label("_inv_piv_check")
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("ne", "_inv_piv_fin")
    emit_exit(asm, 6)
    asm.label("_inv_piv_fin")
    asm.ldr_d(1, SP, 80)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_inv_piv_ok")
    emit_exit(asm, 6)

    asm.label("_inv_piv_ok")
    # Swap row col and row piv if piv != col
    asm.cmp(25, 24)
    asm.b_cond("eq", "_inv_scale_row")
    asm.mul(11, 24, 23)
    asm.mul(12, 25, 23)
    asm.movz(10, 0)
    asm.label("_inv_swap_loop")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_inv_scale_row")
    asm.add(13, 11, 10)
    asm.add(14, 12, 10)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_swap_loop")

    # Scale pivot row by 1 / aug[col, col]
    asm.label("_inv_scale_row")
    asm.mul(26, 24, 23)  # x26 = col * w
    asm.add(9, 26, 24)
    asm.ldr_d_reg_lsl3(1, 22, 9)
    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(0, 0, 1)  # d0 = inv_p
    asm.mov(10, 24)  # j = col
    asm.label("_inv_scale_loop")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_inv_elim_rows")
    asm.add(11, 26, 10)
    asm.ldr_d_reg_lsl3(1, 22, 11)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 22, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_scale_loop")

    # Eliminate column from all r != col
    asm.label("_inv_elim_rows")
    asm.movz(9, 0)  # r = 0
    asm.label("_inv_r_loop")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_inv_col_next")
    asm.cmp(9, 24)
    asm.b_cond("eq", "_inv_r_next")
    asm.mul(11, 9, 23)  # r * w
    asm.add(12, 11, 24)
    asm.ldr_d_reg_lsl3(0, 22, 12)  # f = aug[r, col]
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_inv_r_next")
    asm.mov(10, 24)  # j = col
    asm.label("_inv_rj_loop")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_inv_r_next")
    asm.add(13, 11, 10)
    asm.add(14, 26, 10)
    asm.ldr_d_reg_lsl3(1, 22, 13)
    asm.ldr_d_reg_lsl3(2, 22, 14)
    asm.fmsub_d(1, 0, 2, 1)  # aug[r,j] -= f * aug[col,j]
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_rj_loop")
    asm.label("_inv_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_r_loop")

    asm.label("_inv_col_next")
    asm.add_imm(24, 24, 1)
    asm.b("_inv_col")

    # Extract right half into Ainv
    asm.label("_inv_copy_out")
    asm.movz(9, 0)
    asm.label("_inv_co_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_inv_done")
    asm.movz(10, 0)
    asm.label("_inv_co_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_inv_co_inext")
    asm.mul(11, 9, 23)
    asm.add(11, 11, 21)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 22, 11)
    asm.mul(12, 9, 21)
    asm.add(12, 12, 10)
    asm.str_d_reg_lsl3(0, 20, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_co_j")
    asm.label("_inv_co_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_co_i")

    asm.label("_inv_done")
    asm.ldp(25, 26, SP, 64)
    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 96)
    asm.ret()


def _emit_cholesky_and_gen_eig(asm: Arm64Asm) -> None:
    """Emit _cholesky(x0=E, x1=L, x2=n) and _smallest_gen_eig(x0=E0, x1=E1, x2=n, x3=scr) -> d0."""
    # _cholesky: x0=E, x1=L, x2=n
    asm.label("_cholesky")
    asm.stp_pre(FP, LR, SP, -48)
    asm.stp(19, 20, SP, 16)
    asm.str(21, SP, 32)
    asm.mov(19, 0)
    asm.mov(20, 1)
    asm.mov(21, 2)
    asm.mov(0, 20)
    asm.mul(1, 21, 21)
    asm.bl("_mat_zero")

    asm.movz(9, 0)  # i
    asm.label("_chol_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_chol_done")
    asm.movz(10, 0)  # j = 0..i
    asm.label("_chol_j")
    asm.cmp(10, 9)
    asm.b_cond("hi", "_chol_inext")
    asm.mul(11, 9, 21)
    asm.add(12, 11, 10)
    asm.ldr_d_reg_lsl3(0, 19, 12)  # s = E[i, j]
    asm.mul(13, 10, 21)  # j * n
    asm.movz(14, 0)  # k = 0..j-1
    asm.label("_chol_k")
    asm.cmp(14, 10)
    asm.b_cond("hs", "_chol_kdone")
    asm.add(15, 11, 14)
    asm.ldr_d_reg_lsl3(1, 20, 15)  # L[i, k]
    asm.add(16, 13, 14)
    asm.ldr_d_reg_lsl3(2, 20, 16)  # L[j, k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(14, 14, 1)
    asm.b("_chol_k")
    asm.label("_chol_kdone")
    asm.cmp(9, 10)
    asm.b_cond("ne", "_chol_off")
    # Guard: s must be strictly positive and finite before fsqrt
    asm.fmov_x_d(15, 0)
    asm.ubfx(15, 15, 52, 11)
    asm.cmp_imm(15, 0x7FF)
    asm.b_cond("ne", "_chol_fin")
    emit_exit(asm, 6)
    asm.label("_chol_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_chol_pos")
    emit_exit(asm, 6)
    asm.label("_chol_pos")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 20, 12)
    asm.b("_chol_jnext")
    asm.label("_chol_off")
    asm.add(15, 13, 10)
    asm.ldr_d_reg_lsl3(1, 20, 15)  # L[j, j]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 20, 12)
    asm.label("_chol_jnext")
    asm.add_imm(10, 10, 1)
    asm.b("_chol_j")
    asm.label("_chol_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_chol_i")
    asm.label("_chol_done")
    asm.ldr(21, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 48)
    asm.ret()

    # _smallest_gen_eig: x0=E0, x1=E1, x2=n, x3=scratch (6*n*n doubles) -> d0
    asm.label("_smallest_gen_eig")
    asm.stp_pre(FP, LR, SP, -96)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)
    asm.stp(25, 26, SP, 64)
    asm.str(27, SP, 80)

    asm.mov(19, 0)  # E0
    asm.mov(20, 1)  # E1
    asm.mov(21, 2)  # n
    asm.mul(22, 21, 21)
    asm.lsl_imm(22, 22, 3)  # n*n*8 bytes
    asm.mov(23, 3)  # L1
    asm.add(24, 23, 22)  # L1inv
    asm.add(25, 24, 22)  # tmp
    asm.add(26, 25, 22)  # C
    asm.add(27, 26, 22)  # aug (2*n*n doubles)

    # L1 = cholesky(E1)
    asm.mov(0, 20)
    asm.mov(1, 23)
    asm.mov(2, 21)
    asm.bl("_cholesky")

    # L1inv = inv(L1)
    asm.mov(0, 23)
    asm.mov(1, 24)
    asm.mov(2, 21)
    asm.mov(3, 27)
    asm.bl("_mat_inv")

    # tmp = L1inv * E0
    asm.mov(0, 24)
    asm.mov(1, 19)
    asm.mov(2, 25)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.mov(5, 21)
    asm.bl("_mat_mul")

    # C = tmp * L1inv'
    asm.mov(0, 25)
    asm.mov(1, 24)
    asm.mov(2, 26)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.mov(5, 21)
    asm.bl("_mat_mult")

    # Symmetrize C
    asm.ldr_d_lit(5, "c_half")
    asm.movz(9, 0)
    asm.label("_ge_sym_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ge_dispatch")
    asm.add_imm(10, 9, 1)
    asm.label("_ge_sym_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_ge_sym_inext")
    asm.mul(11, 9, 21)
    asm.add(11, 11, 10)
    asm.mul(12, 10, 21)
    asm.add(12, 12, 9)
    asm.ldr_d_reg_lsl3(0, 26, 11)
    asm.ldr_d_reg_lsl3(1, 26, 12)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 26, 11)
    asm.str_d_reg_lsl3(0, 26, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_ge_sym_j")
    asm.label("_ge_sym_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_ge_sym_i")

    asm.label("_ge_dispatch")
    asm.cmp_imm(21, 1)
    asm.b_cond("ne", "_ge_check2")
    asm.ldr_d(0, 26, 0)
    asm.b("_ge_ret")

    # Exact closed-form 2x2 smallest eigenvalue
    asm.label("_ge_check2")
    asm.cmp_imm(21, 2)
    asm.b_cond("ne", "_ge_jacobi")
    asm.ldr_d(0, 26, 0)  # a = C[0]
    asm.ldr_d(1, 26, 8)  # b = C[1]
    asm.ldr_d(2, 26, 24)  # d = C[3]
    asm.fsub_d(3, 0, 2)  # a - d
    asm.fmul_d(3, 3, 3)  # (a - d)^2
    asm.fmul_d(1, 1, 1)  # b^2
    asm.ldr_d_lit(4, "c_four")
    asm.fmadd_d(3, 4, 1, 3)  # (a - d)^2 + 4*b^2
    asm.fsqrt_d(3, 3)
    asm.fadd_d(0, 0, 2)  # a + d
    asm.fsub_d(0, 0, 3)  # (a + d) - sqrt(...)
    asm.ldr_d_lit(4, "c_half")
    asm.fmul_d(0, 0, 4)
    asm.b("_ge_ret")

    # Cyclic symmetric Jacobi diagonalization for n >= 3
    asm.label("_ge_jacobi")
    asm.movz(19, 100)  # max sweeps = 100
    asm.label("_jac_sweep")
    asm.cbz(19, "_jac_find_min")
    # Compute off-diagonal squared norm
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label("_jac_off_p")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_jac_off_check")
    asm.add_imm(10, 9, 1)
    asm.label("_jac_off_q")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_jac_off_pnext")
    asm.mul(11, 9, 21)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(1, 26, 11)
    asm.fmadd_d(0, 1, 1, 0)
    asm.add_imm(10, 10, 1)
    asm.b("_jac_off_q")
    asm.label("_jac_off_pnext")
    asm.add_imm(9, 9, 1)
    asm.b("_jac_off_p")

    asm.label("_jac_off_check")
    asm.ldr_d_lit(1, "c_eps_off")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_jac_find_min")

    # Sweep all pairs (p, q), p < q
    asm.movz(9, 0)  # p
    asm.label("_jac_p")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_jac_sweep_next")
    asm.add_imm(10, 9, 1)  # q
    asm.label("_jac_q")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_jac_pnext")

    asm.mul(11, 9, 21)
    asm.add(12, 11, 10)  # p*n + q
    asm.ldr_d_reg_lsl3(0, 26, 12)  # d0 = apq
    asm.fabs_d(1, 0)
    asm.ldr_d_lit(2, "c_eps_apq")
    asm.fcmp_d(1, 2)
    asm.b_cond("mi", "_jac_qnext")

    asm.add(13, 11, 9)  # p*n + p
    asm.mul(14, 10, 21)
    asm.add(15, 14, 10)  # q*n + q
    asm.ldr_d_reg_lsl3(1, 26, 13)  # d1 = app
    asm.ldr_d_reg_lsl3(2, 26, 15)  # d2 = aqq

    # tau = (aqq - app) / (2 * apq)
    asm.fsub_d(3, 2, 1)
    asm.fadd_d(4, 0, 0)
    asm.fdiv_d(3, 3, 4)  # d3 = tau
    # sqrt(1 + tau^2)
    asm.ldr_d_lit(4, "c_one")
    asm.fmadd_d(5, 3, 3, 4)
    asm.fsqrt_d(5, 5)
    # t = (tau >= 0) ? 1/(tau + sqrt) : -1/(-tau + sqrt)
    asm.fcmp_d_zero(3)
    asm.b_cond("mi", "_jac_tau_neg")
    asm.fadd_d(5, 5, 3)
    asm.fdiv_d(6, 4, 5)  # d6 = t
    asm.b("_jac_have_t")
    asm.label("_jac_tau_neg")
    asm.fsub_d(5, 5, 3)
    asm.fdiv_d(6, 4, 5)
    asm.fneg_d(6, 6)  # d6 = t

    asm.label("_jac_have_t")
    # c = 1 / sqrt(1 + t^2) -> d7; s = t * c -> d16
    asm.fmadd_d(7, 6, 6, 4)
    asm.fsqrt_d(7, 7)
    asm.fdiv_d(7, 4, 7)
    asm.fmul_d(16, 6, 7)

    # Update diagonal and zero (p,q)/(q,p)
    asm.fmsub_d(1, 6, 0, 1)  # app - t * apq
    asm.fmadd_d(2, 6, 0, 2)  # aqq + t * apq
    asm.str_d_reg_lsl3(1, 26, 13)
    asm.str_d_reg_lsl3(2, 26, 15)
    asm.movi_2d_zero(17)
    asm.str_d_reg_lsl3(17, 26, 12)
    asm.add(16, 14, 9)  # q*n + p
    asm.str_d_reg_lsl3(17, 26, 16)

    # Update off-diagonal rows r != p, r != q
    asm.movz(17, 0)  # r
    asm.label("_jac_r")
    asm.cmp(17, 21)
    asm.b_cond("hs", "_jac_qnext")
    asm.cmp(17, 9)
    asm.b_cond("eq", "_jac_rnext")
    asm.cmp(17, 10)
    asm.b_cond("eq", "_jac_rnext")
    asm.mul(20, 17, 21)  # r * n (x20 is dead now)
    asm.add(22, 20, 9)  # r*n + p
    asm.add(23, 20, 10)  # r*n + q
    asm.ldr_d_reg_lsl3(18, 26, 22)  # arp
    asm.ldr_d_reg_lsl3(19, 26, 23)  # arq
    # nrp = c * arp - s * arq
    asm.fmul_d(20, 7, 18)
    asm.fmsub_d(20, 16, 19, 20)
    # nrq = s * arp + c * arq
    asm.fmul_d(21, 16, 18)
    asm.fmadd_d(21, 7, 19, 21)
    asm.str_d_reg_lsl3(20, 26, 22)
    asm.str_d_reg_lsl3(21, 26, 23)
    asm.add(22, 11, 17)  # p*n + r
    asm.add(23, 14, 17)  # q*n + r
    asm.str_d_reg_lsl3(20, 26, 22)
    asm.str_d_reg_lsl3(21, 26, 23)
    asm.label("_jac_rnext")
    asm.add_imm(17, 17, 1)
    asm.b("_jac_r")

    asm.label("_jac_qnext")
    asm.add_imm(10, 10, 1)
    asm.b("_jac_q")
    asm.label("_jac_pnext")
    asm.add_imm(9, 9, 1)
    asm.b("_jac_p")

    asm.label("_jac_sweep_next")
    asm.sub_imm(19, 19, 1)
    asm.b("_jac_sweep")

    asm.label("_jac_find_min")
    asm.ldr_d(0, 26, 0)
    asm.movz(9, 1)
    asm.label("_jac_min_loop")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ge_ret")
    asm.mul(10, 9, 21)
    asm.add(10, 10, 9)
    asm.ldr_d_reg_lsl3(1, 26, 10)
    asm.fcmp_d(1, 0)
    asm.b_cond("ge", "_jac_min_next")
    asm.fmov_d(0, 1)
    asm.label("_jac_min_next")
    asm.add_imm(9, 9, 1)
    asm.b("_jac_min_loop")

    asm.label("_ge_ret")
    asm.ldr(27, SP, 80)
    asm.ldp(25, 26, SP, 64)
    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 96)
    asm.ret()


# =====================================================================
# Subroutines: NEON Residuals, Tiled HC Meat, Cluster Meat, Excl Wald F
# =====================================================================


def _emit_residual_and_meats(asm: Arm64Asm) -> None:
    """Emit _compute_residual, _compute_hc_meat, _compute_cl_meat, _compute_excl_wald_f."""
    # _compute_residual: u_out = y - sum_{k=0}^{K-1} beta[k] * X[k], returns RSS in d0.
    # Input: x0=y_ptr, x1=X_base, x2=beta_ptr, x3=K_cols, x4=N_stride, x5=u_out
    asm.label("_compute_residual")
    asm.stp_pre(FP, LR, SP, -64)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)

    asm.mov(19, 1)  # X_base
    asm.mov(20, 2)  # beta_ptr
    asm.mov(21, 3)  # K_cols
    asm.mov(22, 4)  # N_stride (mult of 4)
    asm.mov(23, 5)  # u_out

    # Copy y -> u_out via 4-double NEON stp_q
    asm.mov(9, 0)
    asm.mov(10, 23)
    asm.mov(11, 22)
    asm.cbz(11, "_res_sub")
    asm.label("_res_copy")
    asm.ldp_q_post(0, 1, 9, 32)
    asm.stp_q_post(0, 1, 10, 32)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("ne", "_res_copy")

    # Subtract beta[k] * X[k] via NEON fmls_2d
    asm.label("_res_sub")
    asm.lsl_imm(24, 22, 3)  # col_stride_bytes = N_stride * 8
    asm.movz(12, 0)  # k = 0
    asm.label("_res_k")
    asm.cmp(12, 21)
    asm.b_cond("hs", "_res_rss")
    asm.ldr_d_reg_lsl3(4, 20, 12)
    asm.dup_2d_elem0(4, 4)  # v4.2d = [beta[k], beta[k]]
    asm.mul(9, 12, 24)
    asm.add(9, 19, 9)  # xk ptr
    asm.mov(10, 23)  # u_out ptr
    asm.mov(11, 22)  # rem
    asm.cbz(11, "_res_knext")
    asm.label("_res_ki")
    asm.ldp_q_post(0, 1, 9, 32)
    asm.ldp_q(2, 3, 10, 0)
    asm.fmls_2d(2, 0, 4)
    asm.fmls_2d(3, 1, 4)
    asm.stp_q_post(2, 3, 10, 32)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("ne", "_res_ki")
    asm.label("_res_knext")
    asm.add_imm(12, 12, 1)
    asm.b("_res_k")

    # RSS = dot(u_out, u_out) via _neon_ssq4
    asm.label("_res_rss")
    asm.mov(0, 23)
    asm.mov(1, 22)
    asm.bl("_neon_ssq4")

    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 64)
    asm.ret()

    # _compute_hc_meat: tiled L1-resident UZ_tile[L x TILE_B] + _neon_syrk_tile + _mat_mirror
    # Input: x0=u_ptr, x1=Z_base, x2=N_stride, x3=L, x4=UZ_tile, x5=S_hc
    asm.label("_compute_hc_meat")
    asm.stp_pre(FP, LR, SP, -96)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)
    asm.stp(25, 26, SP, 64)
    asm.str(27, SP, 80)

    asm.mov(19, 0)  # u_ptr
    asm.mov(20, 1)  # Z_base
    asm.mov(21, 2)  # N_stride
    asm.mov(22, 3)  # L
    asm.mov(23, 4)  # UZ_tile
    asm.mov(24, 5)  # S_hc

    # Zero S_hc
    asm.mov(0, 24)
    asm.mul(1, 22, 22)
    asm.bl("_mat_zero")

    asm.movz(25, 0)  # blk = 0
    asm.label("_hc_blk_loop")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_hc_mirror")
    asm.sub(26, 21, 25)  # rem = N_stride - blk
    asm.cmp_imm(26, TILE_B)
    asm.b_cond("ls", "_hc_blen_ok")
    asm.movz(26, TILE_B)  # blen = min(TILE_B, rem)
    asm.label("_hc_blen_ok")

    # Fill UZ_tile[a, 0..blen-1] = u[blk..blk+blen-1] * Z[a, blk..blk+blen-1] via NEON fmul_2d
    asm.movz(27, 0)  # a = 0
    asm.label("_hc_fill_a")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_hc_syrk")
    asm.add(9, 19, 25, shift_lsl=3)  # ub = u + blk
    asm.mul(10, 27, 21)
    asm.add(10, 10, 25)
    asm.add(10, 20, 10, shift_lsl=3)  # za = Z_base + (a*N_stride + blk)*8
    asm.movz(12, TILE_B * 8)
    asm.mul(11, 27, 12)
    asm.add(11, 23, 11)  # dst = UZ_tile + a * TILE_B * 8
    asm.mov(13, 26)  # rem = blen (mult of 4)
    asm.cbz(13, "_hc_fill_anext")
    asm.label("_hc_fill_i")
    asm.ldp_q_post(0, 1, 9, 32)
    asm.ldp_q_post(2, 3, 10, 32)
    asm.fmul_2d(0, 0, 2)
    asm.fmul_2d(1, 1, 3)
    asm.stp_q_post(0, 1, 11, 32)
    asm.subs_imm(13, 13, 4)
    asm.b_cond("ne", "_hc_fill_i")
    asm.label("_hc_fill_anext")
    asm.add_imm(27, 27, 1)
    asm.b("_hc_fill_a")

    asm.label("_hc_syrk")
    asm.mov(0, 23)  # UZ_tile
    asm.movz(1, TILE_B * 8)  # col_stride_bytes
    asm.mov(2, 22)  # L
    asm.mov(3, 26)  # blen
    asm.mov(4, 24)  # S_hc
    asm.bl("_neon_syrk_tile")

    asm.add_imm(25, 25, TILE_B)
    asm.b("_hc_blk_loop")

    asm.label("_hc_mirror")
    asm.mov(0, 24)
    asm.mov(1, 22)
    asm.bl("_mat_mirror")

    asm.ldr(27, SP, 80)
    asm.ldp(25, 26, SP, 64)
    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 96)
    asm.ret()

    # _compute_cl_meat: L1-friendly [L x G_cl] cluster score accumulation + dot product
    # Input: x0=u_ptr, x1=S_cl_out (reads Z_base, cl_ptr, N, N_stride, L, G_cl, scores from STATE)
    asm.label("_compute_cl_meat")
    asm.stp_pre(FP, LR, SP, -96)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)
    asm.stp(25, 26, SP, 64)
    asm.str(27, SP, 80)

    asm.mov(19, 0)  # u_ptr
    asm.mov(20, 1)  # S_cl_out
    _ld(asm, 21, S_Z_PTR)
    _ld(asm, 22, S_CL_PTR)
    _ld(asm, 23, S_N)
    _ld(asm, 24, S_NSTRIDE)
    _ld(asm, 25, S_L)
    _ld(asm, 26, S_GCL)
    _ld(asm, 27, S_SCORES)

    # Zero scores[L * G_cl]
    asm.mov(0, 27)
    asm.mul(1, 25, 26)
    asm.bl("_mat_zero")

    # Accumulate scores[a * G_cl + cl[i]] += u[i] * Z[a * N_stride + i] (4-col unrolled!)
    asm.lsl_imm(14, 24, 3)  # x14 = N_stride * 8 (col stride bytes)
    asm.lsl_imm(15, 26, 3)  # x15 = G_cl * 8 (score row stride bytes)
    asm.movz(9, 0)  # a = 0
    asm.label("_cl_a4_loop")
    asm.add_imm(10, 9, 4)
    asm.cmp(10, 25)
    asm.b_cond("hi", "_cl_a_loop")
    asm.mul(10, 9, 14)
    asm.add(0, 21, 10)  # za0
    asm.add(1, 0, 14)  # za1
    asm.add(2, 1, 14)  # za2
    asm.add(3, 2, 14)  # za3
    asm.mul(11, 9, 15)
    asm.add(4, 27, 11)  # sc0
    asm.add(5, 4, 15)  # sc1
    asm.add(6, 5, 15)  # sc2
    asm.add(7, 6, 15)  # sc3
    asm.movz(12, 0)  # i = 0
    asm.cbz(23, "_cl_a4_next")
    asm.label("_cl_i4_loop")
    asm.ldr_w_reg_lsl2(13, 22, 12)  # g = cl[i]
    asm.cmp(13, 26)
    asm.b_cond("hs", "_cl_bad_g")
    asm.ldr_d_reg_lsl3(0, 19, 12)  # u[i]
    asm.ldr_d_reg_lsl3(1, 0, 12)
    asm.ldr_d_reg_lsl3(2, 1, 12)
    asm.ldr_d_reg_lsl3(3, 2, 12)
    asm.ldr_d_reg_lsl3(4, 3, 12)
    asm.ldr_d_reg_lsl3(5, 4, 13)
    asm.ldr_d_reg_lsl3(6, 5, 13)
    asm.ldr_d_reg_lsl3(7, 6, 13)
    asm.ldr_d_reg_lsl3(16, 7, 13)
    asm.fmadd_d(5, 0, 1, 5)
    asm.fmadd_d(6, 0, 2, 6)
    asm.fmadd_d(7, 0, 3, 7)
    asm.fmadd_d(16, 0, 4, 16)
    asm.str_d_reg_lsl3(5, 4, 13)
    asm.str_d_reg_lsl3(6, 5, 13)
    asm.str_d_reg_lsl3(7, 6, 13)
    asm.str_d_reg_lsl3(16, 7, 13)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_cl_i4_loop")
    asm.label("_cl_a4_next")
    asm.add_imm(9, 9, 4)
    asm.b("_cl_a4_loop")

    asm.label("_cl_a_loop")
    asm.cmp(9, 25)
    asm.b_cond("hs", "_cl_gram")
    asm.mul(10, 9, 24)
    asm.add(10, 21, 10, shift_lsl=3)  # za = Z_base + a*N_stride*8
    asm.mul(11, 9, 26)
    asm.add(11, 27, 11, shift_lsl=3)  # sc = scores + a*G_cl*8
    asm.movz(12, 0)  # i = 0
    asm.cbz(23, "_cl_anext")
    asm.label("_cl_i_loop")
    asm.ldr_w_reg_lsl2(13, 22, 12)  # g = cl[i]
    asm.cmp(13, 26)
    asm.b_cond("hs", "_cl_bad_g")
    asm.ldr_d_reg_lsl3(0, 19, 12)  # u[i]
    asm.ldr_d_reg_lsl3(1, 10, 12)  # za[i]
    asm.ldr_d_reg_lsl3(2, 11, 13)  # sc[g]
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 11, 13)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_cl_i_loop")
    asm.label("_cl_anext")
    asm.add_imm(9, 9, 1)
    asm.b("_cl_a_loop")

    # S_cl = scores * scores' (L x G_cl) * (L x G_cl)' -> (L x L)
    asm.label("_cl_gram")
    asm.mov(0, 27)
    asm.mov(1, 27)
    asm.mov(2, 20)
    asm.mov(3, 25)
    asm.mov(4, 26)
    asm.mov(5, 25)
    asm.bl("_mat_mult")

    asm.ldr(27, SP, 80)
    asm.ldp(25, 26, SP, 64)
    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 96)
    asm.ret()

    asm.label("_cl_bad_g")
    emit_exit(asm, 5)

    # _compute_excl_wald_f: x0=coef_full(L), x1=S_mat(L x L), d0=scale -> d0 = Wald F
    asm.label("_compute_excl_wald_f")
    asm.stp_pre(FP, LR, SP, -96)
    asm.stp(19, 20, SP, 16)
    asm.stp(21, 22, SP, 32)
    asm.stp(23, 24, SP, 48)
    asm.stp(25, 26, SP, 64)
    asm.str_d(0, SP, 80)  # save scale

    asm.mov(19, 0)  # coef_full
    asm.mov(20, 1)  # S_mat
    _ld(asm, 21, S_L)
    _ld(asm, 22, S_KEXOG)
    _ld(asm, 23, S_LEXCL)
    _ld(asm, 24, S_ZTZ_INV)
    _ld(asm, 25, S_TMP1)
    _ld(asm, 26, S_TMP2)

    # TMP1 = ZtZ_inv * S_mat
    asm.mov(0, 24)
    asm.mov(1, 20)
    asm.mov(2, 25)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.mov(5, 21)
    asm.bl("_mat_mul")

    # TMP2 = TMP1 * ZtZ_inv
    asm.mov(0, 25)
    asm.mov(1, 24)
    asm.mov(2, 26)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.mov(5, 21)
    asm.bl("_mat_mul")

    # Extract Vexcl[i, j] = scale * TMP2[(K_exog+i)*L + (K_exog+j)]
    _ld(asm, 20, S_VEXCL)
    asm.ldr_d(3, SP, 80)  # scale
    asm.movz(9, 0)
    asm.label("_wf_ex_i")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_wf_inv")
    asm.add(11, 22, 9)
    asm.mul(11, 11, 21)
    asm.movz(10, 0)
    asm.label("_wf_ex_j")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_wf_ex_inext")
    asm.add(12, 22, 10)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 26, 12)
    asm.fmul_d(0, 0, 3)
    asm.mul(13, 9, 23)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 20, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_wf_ex_j")
    asm.label("_wf_ex_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_wf_ex_i")

    asm.label("_wf_inv")
    _ld(asm, 24, S_VEXCL_INV)
    asm.mov(0, 20)
    asm.mov(1, 24)
    asm.mov(2, 23)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    # quad = sum_{i,j} coef[K_exog+i] * Vexcl_inv[i,j] * coef[K_exog+j]
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label("_wf_q_i")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_wf_div")
    asm.movi_2d_zero(1)
    asm.mul(11, 9, 23)
    asm.movz(10, 0)
    asm.label("_wf_q_j")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_wf_q_inext")
    asm.add(12, 11, 10)
    asm.ldr_d_reg_lsl3(2, 24, 12)
    asm.add(13, 22, 10)
    asm.ldr_d_reg_lsl3(3, 19, 13)
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(10, 10, 1)
    asm.b("_wf_q_j")
    asm.label("_wf_q_inext")
    asm.add(13, 22, 9)
    asm.ldr_d_reg_lsl3(2, 19, 13)
    asm.fmadd_d(0, 2, 1, 0)
    asm.add_imm(9, 9, 1)
    asm.b("_wf_q_i")

    asm.label("_wf_div")
    asm.ucvtf_d_x(1, 23)
    asm.fdiv_d(0, 0, 1)

    asm.ldp(25, 26, SP, 64)
    asm.ldp(23, 24, SP, 48)
    asm.ldp(21, 22, SP, 32)
    asm.ldp(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 96)
    asm.ret()


# =====================================================================
# Main Entrypoint Pipeline (_start)
# =====================================================================


def _emit_reserve(asm: Arm64Asm, bytes_reg: int, slot_off: int) -> None:
    """Record bump offset X21 into STATE[slot_off], advance X21 by bytes_reg, align 16."""
    _st(asm, 21, slot_off)
    asm.add(21, 21, bytes_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)
    asm.and_reg(21, 21, 9)


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    """Open argv[1], validate C2SIV001 header, mmap input RO, mmap STATE+workspace RW."""
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1]

    # open(argv[1], O_RDONLY, 0)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(20, 0)  # x20 = fd

    # fstat64(fd, SP + 16) to read true on-disk st_size (offset 96 in 144-byte struct stat)
    asm.sub_imm(SP, SP, 256)
    asm.mov(0, 20)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", "_fstat_ok")
    emit_exit(asm, 2)

    asm.label("_fstat_ok")
    asm.ldr(0, SP, 112)  # st_size at (SP + 16) + 96
    asm.cmp_imm(0, 64)
    asm.b_cond("ge", "_fstat_size_ok")
    emit_exit(asm, 3)

    asm.label("_fstat_size_ok")
    asm.str(0, SP, 160)  # preserve actual_file_size across header read

    # Read 64-byte header into stack buffer at SP + 16 (avoids `mov x1, sp`!)
    asm.mov(0, 20)
    asm.add_imm(1, SP, 16)
    asm.movz(2, 64)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", "_read_ok")
    emit_exit(asm, 3)

    asm.label("_read_ok")
    asm.cmp_imm(0, 64)
    asm.b_cond("eq", "_hdr_len_ok")
    emit_exit(asm, 3)

    asm.label("_hdr_len_ok")
    asm.ldr(0, SP, 16)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    # Load header fields + actual_file_size before freeing stack scratch
    asm.ldr(19, SP, 24)  # N
    asm.ldr(21, SP, 32)  # K_endog
    asm.ldr(22, SP, 40)  # K_exog
    asm.ldr(23, SP, 48)  # L_excl
    asm.ldr(24, SP, 56)  # G_cl
    asm.ldr(25, SP, 64)  # N_stride
    asm.ldr(17, SP, 160)  # actual_file_size from fstat64
    asm.add_imm(SP, SP, 256)

    # Full overflow-safe dimension, alignment, and identification validation (exit 5 on violation)
    asm.cbz(19, "_bad_dim")
    asm.mov_imm64(9, 100_000_000)
    asm.cmp(19, 9)
    asm.b_cond("hi", "_bad_dim")

    asm.cbz(21, "_bad_dim")
    asm.cmp_imm(21, 4095)
    asm.b_cond("hi", "_bad_dim")

    asm.cbz(22, "_bad_dim")
    asm.cmp_imm(22, 4095)
    asm.b_cond("hi", "_bad_dim")

    asm.cmp(23, 21)  # require L_excl >= K_endog
    asm.b_cond("lo", "_bad_dim")
    asm.cmp_imm(23, 4095)
    asm.b_cond("hi", "_bad_dim")

    asm.cmp_imm(24, 1)  # require G_cl != 1
    asm.b_cond("eq", "_bad_dim")
    asm.cbz(24, "_gcl_dim_ok")
    asm.cmp(24, 19)  # require G_cl <= N
    asm.b_cond("hi", "_bad_dim")
    asm.mov_imm64(9, 10_000_000)
    asm.cmp(24, 9)
    asm.b_cond("hi", "_bad_dim")
    asm.label("_gcl_dim_ok")

    asm.cmp(25, 19)  # require N_stride >= N
    asm.b_cond("lo", "_bad_dim")
    asm.mov_imm64(9, 100_000_004)
    asm.cmp(25, 9)
    asm.b_cond("hi", "_bad_dim")
    asm.movz(9, 3)
    asm.and_reg(9, 25, 9)  # require N_stride % 4 == 0
    asm.cbnz(9, "_bad_dim")

    # Derived dims: K = K_endog + K_exog (x26), L = K_exog + L_excl (x27), M = 1 + K + L_excl (x15)
    asm.add(26, 21, 22)  # K
    asm.add(27, 22, 23)  # L
    asm.add_imm(15, 26, 1)
    asm.add(15, 15, 23)  # M
    asm.cmp_imm(15, 4095)
    asm.b_cond("hi", "_bad_dim")
    asm.cmp(19, 26)  # require N > K
    asm.b_cond("ls", "_bad_dim")
    asm.cmp(19, 27)  # require N > L
    asm.b_cond("ls", "_bad_dim")
    asm.mul(9, 27, 24)  # L * G_cl <= 500_000_000 (overflow guard for score buffer)
    asm.mov_imm64(10, 500_000_000)
    asm.cmp(9, 10)
    asm.b_cond("hi", "_bad_dim")
    asm.b("_dims_ok")

    asm.label("_bad_dim")
    emit_exit(asm, 5)

    asm.label("_dims_ok")
    # Compute minimum required byte size (overflow-free given M<=4095, N_stride<=1e8+4)
    # min_size = 64 + M * N_stride * 8 + (G_cl > 0 ? N * 4 : 0)
    asm.mul(14, 15, 25)
    asm.lsl_imm(14, 14, 3)
    asm.add_imm(14, 14, 64)
    asm.cbz(24, "_fsize_nocl")
    asm.lsl_imm(13, 19, 2)
    asm.add(14, 14, 13)
    asm.label("_fsize_nocl")

    # Reject truncated files: require actual_file_size (x17) >= min_size (x14)
    asm.cmp(17, 14)
    asm.b_cond("hs", "_fsize_ok")
    emit_exit(asm, 3)
    asm.label("_fsize_ok")

    # mmap input file RO (only mapped length <= actual_file_size)
    asm.movz(0, 0)
    asm.mov(1, 14)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_in_ok")
    asm.mov(13, 0)  # x13 = file_ptr

    # close(fd)
    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Pre-validate all cluster IDs satisfy 0 <= cl[i] < G_cl before compute
    asm.cbz(24, "_cl_precheck_done")
    asm.mul(11, 15, 25)
    asm.add_imm(10, 13, 64)
    asm.add(10, 10, 11, shift_lsl=3)  # x10 = cl_ptr
    asm.movz(9, 0)
    asm.label("_cl_precheck_loop")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_cl_precheck_done")
    asm.ldr_w_reg_lsl2(11, 10, 9)
    asm.cmp(11, 24)
    asm.b_cond("lo", "_cl_precheck_next")
    emit_exit(asm, 5)
    asm.label("_cl_precheck_next")
    asm.add_imm(9, 9, 1)
    asm.b("_cl_precheck_loop")
    asm.label("_cl_precheck_done")

    # Compute generous anonymous workspace size in x20 (STATE_HDR + all matrices + u + UZ_tile + scores)
    # Use x12 = max(M, L)
    asm.mov(12, 15)
    asm.cmp(27, 12)
    asm.b_cond("ls", "_maxml_ok")
    asm.mov(12, 27)
    asm.label("_maxml_ok")
    # size = 1024 + 32 * max(M,L)^2 * 8 + N_stride * 8 + L * TILE_B * 8 + L * G_cl * 8 + 65536
    asm.mul(20, 12, 12)
    asm.lsl_imm(20, 20, 8)  # 32 * max^2 * 8
    asm.add(20, 20, 25, shift_lsl=3)  # + N_stride * 8
    asm.movz(11, TILE_B * 8)
    asm.madd(20, 27, 11, 20)  # + L * TILE_B * 8
    asm.mul(11, 27, 24)
    asm.add(20, 20, 11, shift_lsl=3)  # + L * G_cl * 8
    asm.mov_imm64(11, 65536)
    asm.add(20, 20, 11)

    # Save file_ptr (x13) and file_size (x14) across mmap_anon (clobbers x0-x5, x16)
    asm.stp_pre(13, 14, SP, -32)
    asm.str(15, SP, 16)
    emit_mmap_anon(asm, 20, STATE)
    asm.ldr(15, SP, 16)
    asm.ldp_post(13, 14, SP, 32)

    # Populate STATE header scalars
    _st(asm, 13, S_FILE_PTR)
    _st(asm, 14, S_FILE_SIZE)
    _st(asm, 20, S_WS_SIZE)
    _st(asm, 19, S_N)
    _st(asm, 21, S_KENDOG)
    _st(asm, 22, S_KEXOG)
    _st(asm, 23, S_LEXCL)
    _st(asm, 24, S_GCL)
    _st(asm, 25, S_NSTRIDE)
    _st(asm, 26, S_K)
    _st(asm, 27, S_L)
    _st(asm, 15, S_M)
    asm.add_imm(9, 21, 1)
    _st(asm, 9, S_P)

    # Input data section pointers
    asm.add_imm(9, 13, 64)
    _st(asm, 9, S_W_PTR)
    asm.add(10, 9, 25, shift_lsl=3)
    _st(asm, 10, S_X_PTR)
    asm.add_imm(11, 21, 1)
    asm.mul(11, 11, 25)
    asm.add(11, 9, 11, shift_lsl=3)
    _st(asm, 11, S_Z_PTR)
    asm.mul(11, 15, 25)
    asm.add(11, 9, 11, shift_lsl=3)
    _st(asm, 11, S_CL_PTR)

    # Bump-allocate workspace slots relative to STATE base X28
    # x21 = bump offset starting at STATE_HDR_BYTES
    asm.movz(21, STATE_HDR_BYTES)
    asm.mul(10, 15, 15)
    asm.lsl_imm(10, 10, 3)  # M*M*8
    _emit_reserve(asm, 10, S_G)

    asm.mul(10, 27, 27)
    asm.lsl_imm(10, 10, 3)  # L*L*8
    for slot in (S_ZTZ, S_ZTZ_INV, S_SHC, S_SCL, S_TMP1, S_TMP2, S_WOPT, S_VEXCL, S_VEXCL_INV):
        _emit_reserve(asm, 10, slot)

    # aug: 2 * max(M, L)^2 * 8
    asm.mov(12, 15)
    asm.cmp(27, 12)
    asm.b_cond("ls", "_aug_max_ok")
    asm.mov(12, 27)
    asm.label("_aug_max_ok")
    asm.mul(10, 12, 12)
    asm.lsl_imm(10, 10, 4)  # 2 * max^2 * 8
    _emit_reserve(asm, 10, S_AUG)

    asm.mul(10, 27, 26)
    asm.lsl_imm(10, 10, 3)  # L*K*8
    for slot in (S_ZTX, S_PZX, S_B2SLS):
        _emit_reserve(asm, 10, slot)

    asm.lsl_imm(10, 27, 3)  # L*8
    for slot in (S_ZTY, S_PZY, S_MVEC, S_WMVEC):
        _emit_reserve(asm, 10, slot)

    asm.mul(10, 26, 26)
    asm.lsl_imm(10, 10, 3)  # K*K*8
    for slot in (S_XTX, S_A2SLS, S_A2SLS_INV, S_VK, S_HK, S_HK_INV, S_AGMM, S_AGMM_INV):
        _emit_reserve(asm, 10, slot)

    asm.lsl_imm(10, 26, 3)  # K*8
    for slot in (
        S_XTY,
        S_RHS2SLS,
        S_BETA2SLS,
        S_SE_IID,
        S_SE_HC0,
        S_SE_HC1,
        S_SE_CL,
        S_SE_CRV1,
        S_RHSK,
        S_BETA_LIML,
        S_SE_LIML,
        S_BETA_FUL,
        S_RHSGMM,
        S_BETA_GMM_HC,
        S_SE_GMM_HC,
        S_BETA_GMM_CL,
        S_SE_GMM_CL,
    ):
        _emit_reserve(asm, 10, slot)

    asm.lsl_imm(10, 25, 3)  # N_stride * 8
    _emit_reserve(asm, 10, S_U)

    asm.movz(11, TILE_B * 8)
    asm.mul(10, 27, 11)  # L * TILE_B * 8
    _emit_reserve(asm, 10, S_UZ_TILE)

    asm.mul(10, 27, 24)
    asm.lsl_imm(10, 10, 3)  # L * G_cl * 8
    _emit_reserve(asm, 10, S_SCORES)

    # LIML submatrices (K_exog^2, P*K_exog, P*L, P^2, 6*P^2)
    asm.mul(10, 22, 22)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_XEX_XEX)
    _emit_reserve(asm, 10, S_XEX_INV)

    _ld(asm, 12, S_P)
    asm.mul(10, 12, 22)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_W0_XEX)

    asm.mul(10, 12, 27)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_W0_Z)

    asm.mul(10, 12, 12)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_E0)
    _emit_reserve(asm, 10, S_E1)

    asm.movz(11, 6)
    asm.mul(10, 10, 11)  # 6 * P^2 * 8
    _emit_reserve(asm, 10, S_EIG_SCR)

    # Relocate all workspace pointer slots by adding STATE base X28
    for off in range(WS_SLOT_FIRST, WS_SLOT_LAST + 8, 8):
        _ld(asm, 9, off)
        asm.add(9, 9, STATE)
        _st(asm, 9, off)


def _emit_stage1_gram(asm: Arm64Asm) -> None:
    """Start hardware timer, compute row-blocked NEON G = W'W, extract subblocks."""
    asm.mrs_cntvct(9)
    _st(asm, 9, S_T_START)

    _ld(asm, 19, S_W_PTR)
    _ld(asm, 20, S_NSTRIDE)
    _ld(asm, 21, S_M)
    _ld(asm, 22, S_G)

    # Zero G[M*M]
    asm.mov(0, 22)
    asm.mul(1, 21, 21)
    asm.bl("_mat_zero")

    # Row-blocked NEON SYRK over tiles of TILE_B
    asm.lsl_imm(23, 20, 3)  # col_stride_bytes = N_stride * 8
    asm.movz(24, 0)  # blk = 0
    asm.label("_s1_blk")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_s1_mirror")
    asm.sub(25, 20, 24)
    asm.cmp_imm(25, TILE_B)
    asm.b_cond("ls", "_s1_blen_ok")
    asm.movz(25, TILE_B)
    asm.label("_s1_blen_ok")
    asm.add(0, 19, 24, shift_lsl=3)
    asm.mov(1, 23)
    asm.mov(2, 21)
    asm.mov(3, 25)
    asm.mov(4, 22)
    asm.bl("_neon_syrk_tile")
    asm.add_imm(24, 24, TILE_B)
    asm.b("_s1_blk")

    asm.label("_s1_mirror")
    asm.mov(0, 22)
    asm.mov(1, 21)
    asm.bl("_mat_mirror")

    # Reject any NaN/Inf in W: every non-finite entry makes diagonal G[a,a] = sum(W_a^2) NaN or +Inf
    asm.movz(9, 0)
    asm.label("_s1_fin_loop")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_s1_fin_done")
    asm.mul(10, 9, 21)
    asm.add(10, 10, 9)
    asm.ldr_reg_lsl3(11, 22, 10)
    asm.ubfx(11, 11, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("ne", "_s1_fin_next")
    emit_exit(asm, 5)
    asm.label("_s1_fin_next")
    asm.add_imm(9, 9, 1)
    asm.b("_s1_fin_loop")
    asm.label("_s1_fin_done")

    # Extract Xty(K), Xtx(K x K), Zty(L), ZtZ(L x L), ZtX(L x K) from G(M x M)
    _ld(asm, 19, S_K)
    _ld(asm, 20, S_L)
    _ld(asm, 23, S_KENDOG)
    _ld(asm, 24, S_XTY)
    _ld(asm, 25, S_XTX)

    asm.movz(9, 0)  # i = 0..K-1
    asm.label("_ext_x_i")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_ext_z")
    asm.add_imm(11, 9, 1)
    asm.mul(11, 11, 21)  # (1+i)*M
    asm.ldr_d_reg_lsl3(0, 22, 11)  # G[(1+i)*M + 0]
    asm.str_d_reg_lsl3(0, 24, 9)  # Xty[i]
    asm.movz(10, 0)  # j = 0..K-1
    asm.label("_ext_x_j")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_ext_x_inext")
    asm.add_imm(12, 10, 1)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 22, 12)
    asm.mul(13, 9, 19)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 25, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_ext_x_j")
    asm.label("_ext_x_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_ext_x_i")

    asm.label("_ext_z")
    _ld(asm, 24, S_ZTY)
    _ld(asm, 25, S_ZTZ)
    _ld(asm, 26, S_ZTX)
    asm.add_imm(27, 23, 1)  # 1 + K_endog

    asm.movz(9, 0)  # i = 0..L-1
    asm.label("_ext_z_i")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_ext_done")
    asm.add(11, 27, 9)
    asm.mul(11, 11, 21)  # (1+K_endog+i)*M
    asm.ldr_d_reg_lsl3(0, 22, 11)
    asm.str_d_reg_lsl3(0, 24, 9)  # Zty[i]

    asm.movz(10, 0)  # j = 0..L-1
    asm.label("_ext_ztz_j")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_ext_ztx")
    asm.add(12, 27, 10)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 22, 12)
    asm.mul(13, 9, 20)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 25, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_ext_ztz_j")

    asm.label("_ext_ztx")
    asm.movz(10, 0)  # j = 0..K-1
    asm.label("_ext_ztx_j")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_ext_z_inext")
    asm.add_imm(12, 10, 1)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 22, 12)
    asm.mul(13, 9, 19)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 26, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_ext_ztx_j")

    asm.label("_ext_z_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_ext_z_i")
    asm.label("_ext_done")


def _emit_diag_sqrt_scaled(asm: Arm64Asm, mat_slot: int, dst_slot: int, scale_dreg: int, lbl: str) -> None:
    """dst[k] = sqrt(scale * mat[k*K + k]) for k = 0..K-1; exits 6 if negative or non-finite."""
    _ld(asm, 19, mat_slot)
    _ld(asm, 20, dst_slot)
    _ld(asm, 21, S_K)
    asm.movz(9, 0)
    asm.label(lbl)
    asm.cmp(9, 21)
    asm.b_cond("hs", f"{lbl}_done")
    asm.mul(10, 9, 21)
    asm.add(10, 10, 9)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.fmul_d(0, 0, scale_dreg)
    asm.fmov_x_d(11, 0)
    asm.ubfx(11, 11, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("ne", f"{lbl}_fin")
    emit_exit(asm, 6)
    asm.label(f"{lbl}_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", f"{lbl}_nonneg")
    emit_exit(asm, 6)
    asm.label(f"{lbl}_nonneg")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 20, 9)
    asm.add_imm(9, 9, 1)
    asm.b(lbl)
    asm.label(f"{lbl}_done")


def _emit_stage2_and_3_2sls(asm: Arm64Asm) -> None:
    """Stage 2 (2SLS) & Stage 3 (Residuals + IID, HC0, HC1, CRV1 SEs)."""
    _ld(asm, 20, S_L)
    _ld(asm, 21, S_K)

    # ZtZ_inv = inv(ZtZ)
    _ld(asm, 0, S_ZTZ)
    _ld(asm, 1, S_ZTZ_INV)
    asm.mov(2, 20)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    # PZX = ZtZ_inv * ZtX (L x K)
    _ld(asm, 0, S_ZTZ_INV)
    _ld(asm, 1, S_ZTX)
    _ld(asm, 2, S_PZX)
    asm.mov(3, 20)
    asm.mov(4, 20)
    asm.mov(5, 21)
    asm.bl("_mat_mul")

    # PZy = ZtZ_inv * Zty (L x 1)
    _ld(asm, 0, S_ZTZ_INV)
    _ld(asm, 1, S_ZTY)
    _ld(asm, 2, S_PZY)
    asm.mov(3, 20)
    asm.mov(4, 20)
    asm.movz(5, 1)
    asm.bl("_mat_mul")

    # A_2sls = ZtX' * PZX (K x K)
    _ld(asm, 0, S_ZTX)
    _ld(asm, 1, S_PZX)
    _ld(asm, 2, S_A2SLS)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.mov(5, 21)
    asm.bl("_mat_tmul")

    # rhs_2sls = ZtX' * PZy (K x 1)
    _ld(asm, 0, S_ZTX)
    _ld(asm, 1, S_PZY)
    _ld(asm, 2, S_RHS2SLS)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.movz(5, 1)
    asm.bl("_mat_tmul")

    # A_2sls_inv = inv(A_2sls)
    _ld(asm, 0, S_A2SLS)
    _ld(asm, 1, S_A2SLS_INV)
    asm.mov(2, 21)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    # beta_2sls = A_2sls_inv * rhs_2sls
    _ld(asm, 0, S_A2SLS_INV)
    _ld(asm, 1, S_RHS2SLS)
    _ld(asm, 2, S_BETA2SLS)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.movz(5, 1)
    asm.bl("_mat_mul")

    # B_2sls = A_2sls_inv * PZX' (K x L)
    _ld(asm, 0, S_A2SLS_INV)
    _ld(asm, 1, S_PZX)
    _ld(asm, 2, S_B2SLS)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.mov(5, 20)
    asm.bl("_mat_mult")

    # u_2sls = y - X * beta_2sls, d0 = RSS_2sls
    _ld(asm, 0, S_W_PTR)
    _ld(asm, 1, S_X_PTR)
    _ld(asm, 2, S_BETA2SLS)
    asm.mov(3, 21)
    _ld(asm, 4, S_NSTRIDE)
    _ld(asm, 5, S_U)
    asm.bl("_compute_residual")

    # SE_2SLS_IID[k] = sqrt((RSS_2sls / N) * A_2sls_inv[k, k])
    _ld(asm, 9, S_N)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(5, 0, 1)
    _emit_diag_sqrt_scaled(asm, S_A2SLS_INV, S_SE_IID, 5, "_se2sls_iid")

    # S_hc = compute_hc_meat(u_2sls, Z)
    _ld(asm, 0, S_U)
    _ld(asm, 1, S_Z_PTR)
    _ld(asm, 2, S_NSTRIDE)
    _ld(asm, 3, S_L)
    _ld(asm, 4, S_UZ_TILE)
    _ld(asm, 5, S_SHC)
    asm.bl("_compute_hc_meat")

    # V_K = B_2sls * S_hc * B_2sls'
    _ld(asm, 20, S_L)
    _ld(asm, 21, S_K)
    _ld(asm, 0, S_B2SLS)
    _ld(asm, 1, S_SHC)
    _ld(asm, 2, S_TMP1)
    asm.mov(3, 21)
    asm.mov(4, 20)
    asm.mov(5, 20)
    asm.bl("_mat_mul")

    _ld(asm, 0, S_TMP1)
    _ld(asm, 1, S_B2SLS)
    _ld(asm, 2, S_VK)
    asm.mov(3, 21)
    asm.mov(4, 20)
    asm.mov(5, 21)
    asm.bl("_mat_mult")

    asm.ldr_d_lit(5, "c_one")
    _emit_diag_sqrt_scaled(asm, S_VK, S_SE_HC0, 5, "_se2sls_hc0")

    # HC1 factor = N / (N - K)
    _ld(asm, 9, S_N)
    _ld(asm, 10, S_K)
    asm.sub(11, 9, 10)
    asm.ucvtf_d_x(5, 9)
    asm.ucvtf_d_x(6, 11)
    asm.fdiv_d(5, 5, 6)
    _emit_diag_sqrt_scaled(asm, S_VK, S_SE_HC1, 5, "_se2sls_hc1")

    # Cluster meat & SEs if G_cl > 0
    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_s3_cl_skip")
    _ld(asm, 0, S_U)
    _ld(asm, 1, S_SCL)
    asm.bl("_compute_cl_meat")

    _ld(asm, 20, S_L)
    _ld(asm, 21, S_K)
    _ld(asm, 0, S_B2SLS)
    _ld(asm, 1, S_SCL)
    _ld(asm, 2, S_TMP1)
    asm.mov(3, 21)
    asm.mov(4, 20)
    asm.mov(5, 20)
    asm.bl("_mat_mul")

    _ld(asm, 0, S_TMP1)
    _ld(asm, 1, S_B2SLS)
    _ld(asm, 2, S_VK)
    asm.mov(3, 21)
    asm.mov(4, 20)
    asm.mov(5, 21)
    asm.bl("_mat_mult")

    asm.ldr_d_lit(5, "c_one")
    _emit_diag_sqrt_scaled(asm, S_VK, S_SE_CL, 5, "_se2sls_cl")

    # CRV1 factor = (G/(G-1)) * ((N-1)/(N-K))
    _ld(asm, 9, S_GCL)
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(5, 9)
    asm.ucvtf_d_x(6, 10)
    asm.fdiv_d(5, 5, 6)
    _ld(asm, 9, S_N)
    asm.sub_imm(10, 9, 1)
    _ld(asm, 11, S_K)
    asm.sub(12, 9, 11)
    asm.ucvtf_d_x(6, 10)
    asm.ucvtf_d_x(7, 12)
    asm.fdiv_d(6, 6, 7)
    asm.fmul_d(5, 5, 6)
    _emit_diag_sqrt_scaled(asm, S_VK, S_SE_CRV1, 5, "_se2sls_crv1")
    asm.label("_s3_cl_skip")


def _emit_kclass_solve(asm: Arm64Asm, k_dreg: int, beta_slot: int, lbl: str) -> None:
    """Solve H(k) beta = rhs(k) where H(k) = (1-k) X'X + k A_2sls; leaves H_k_inv in S_HK_INV."""
    asm.ldr_d_lit(6, "c_one")
    asm.fsub_d(6, 6, k_dreg)  # d6 = 1 - k
    _ld(asm, 19, S_K)
    asm.mul(20, 19, 19)  # K*K
    _ld(asm, 21, S_XTX)
    _ld(asm, 22, S_A2SLS)
    _ld(asm, 23, S_HK)
    asm.movz(9, 0)
    asm.label(f"{lbl}_h")
    asm.cmp(9, 20)
    asm.b_cond("hs", f"{lbl}_rhs")
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.ldr_d_reg_lsl3(1, 22, 9)
    asm.fmul_d(0, 0, 6)
    asm.fmadd_d(0, 1, k_dreg, 0)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b(f"{lbl}_h")

    asm.label(f"{lbl}_rhs")
    _ld(asm, 21, S_XTY)
    _ld(asm, 22, S_RHS2SLS)
    _ld(asm, 23, S_RHSK)
    asm.movz(9, 0)
    asm.label(f"{lbl}_r")
    asm.cmp(9, 19)
    asm.b_cond("hs", f"{lbl}_solve")
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.ldr_d_reg_lsl3(1, 22, 9)
    asm.fmul_d(0, 0, 6)
    asm.fmadd_d(0, 1, k_dreg, 0)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b(f"{lbl}_r")

    asm.label(f"{lbl}_solve")
    _ld(asm, 0, S_HK)
    _ld(asm, 1, S_HK_INV)
    asm.mov(2, 19)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    _ld(asm, 0, S_HK_INV)
    _ld(asm, 1, S_RHSK)
    _ld(asm, 2, beta_slot)
    asm.mov(3, 19)
    asm.mov(4, 19)
    asm.movz(5, 1)
    asm.bl("_mat_mul")


def _emit_stage4_liml_fuller(asm: Arm64Asm) -> None:
    """Stage 4: LIML (generalized eig via 2x2 or Jacobi) + LIML IID SEs + Fuller(1)."""
    _ld(asm, 19, S_G)
    _ld(asm, 20, S_M)
    _ld(asm, 21, S_P)
    _ld(asm, 22, S_KEXOG)
    _ld(asm, 23, S_L)
    _ld(asm, 24, S_KENDOG)
    asm.add_imm(25, 24, 1)  # 1 + K_endog

    # Extract Xex_Xex(K_exog x K_exog)
    _ld(asm, 26, S_XEX_XEX)
    asm.movz(9, 0)
    asm.label("_s4_xex_i")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_s4_xex_inv")
    asm.add(11, 25, 9)
    asm.mul(11, 11, 20)
    asm.movz(10, 0)
    asm.label("_s4_xex_j")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_s4_xex_inext")
    asm.add(12, 25, 10)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 19, 12)
    asm.mul(13, 9, 22)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 26, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_s4_xex_j")
    asm.label("_s4_xex_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_s4_xex_i")

    asm.label("_s4_xex_inv")
    asm.mov(0, 26)
    _ld(asm, 1, S_XEX_INV)
    asm.mov(2, 22)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    # Extract W0_Xex(P x K_exog) and W0_Z(P x L)
    _ld(asm, 26, S_W0_XEX)
    _ld(asm, 27, S_W0_Z)
    asm.movz(9, 0)
    asm.label("_s4_w0_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_s4_e0")
    asm.mul(11, 9, 20)
    asm.movz(10, 0)
    asm.label("_s4_w0x_j")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_s4_w0z")
    asm.add(12, 25, 10)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 19, 12)
    asm.mul(13, 9, 22)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 26, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_s4_w0x_j")

    asm.label("_s4_w0z")
    asm.movz(10, 0)
    asm.label("_s4_w0z_j")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_s4_w0_inext")
    asm.add(12, 25, 10)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 19, 12)
    asm.mul(13, 9, 23)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 27, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_s4_w0z_j")

    asm.label("_s4_w0_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_s4_w0_i")

    # E0 = W0'W0 - W0_Xex * Xex_inv * W0_Xex'
    asm.label("_s4_e0")
    _ld(asm, 0, S_W0_XEX)
    _ld(asm, 1, S_XEX_INV)
    _ld(asm, 2, S_TMP1)
    asm.mov(3, 21)
    asm.mov(4, 22)
    asm.mov(5, 22)
    asm.bl("_mat_mul")

    _ld(asm, 0, S_TMP1)
    _ld(asm, 1, S_W0_XEX)
    _ld(asm, 2, S_TMP2)
    asm.mov(3, 21)
    asm.mov(4, 22)
    asm.mov(5, 21)
    asm.bl("_mat_mult")

    _ld(asm, 26, S_E0)
    _ld(asm, 27, S_TMP2)
    asm.movz(9, 0)
    asm.label("_s4_e0_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_s4_e1")
    asm.movz(10, 0)
    asm.label("_s4_e0_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_s4_e0_inext")
    asm.mul(11, 9, 20)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 19, 11)
    asm.mul(12, 9, 21)
    asm.add(12, 12, 10)
    asm.ldr_d_reg_lsl3(1, 27, 12)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 26, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_s4_e0_j")
    asm.label("_s4_e0_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_s4_e0_i")

    # E1 = W0'W0 - W0_Z * ZtZ_inv * W0_Z'
    asm.label("_s4_e1")
    _ld(asm, 0, S_W0_Z)
    _ld(asm, 1, S_ZTZ_INV)
    _ld(asm, 2, S_TMP1)
    asm.mov(3, 21)
    asm.mov(4, 23)
    asm.mov(5, 23)
    asm.bl("_mat_mul")

    _ld(asm, 0, S_TMP1)
    _ld(asm, 1, S_W0_Z)
    _ld(asm, 2, S_TMP2)
    asm.mov(3, 21)
    asm.mov(4, 23)
    asm.mov(5, 21)
    asm.bl("_mat_mult")

    _ld(asm, 26, S_E1)
    _ld(asm, 27, S_TMP2)
    asm.movz(9, 0)
    asm.label("_s4_e1_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_s4_eig")
    asm.movz(10, 0)
    asm.label("_s4_e1_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_s4_e1_inext")
    asm.mul(11, 9, 20)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 19, 11)
    asm.mul(12, 9, 21)
    asm.add(12, 12, 10)
    asm.ldr_d_reg_lsl3(1, 27, 12)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 26, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_s4_e1_j")
    asm.label("_s4_e1_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_s4_e1_i")

    # lambda_liml = smallest_gen_eig(E0, E1, P)
    asm.label("_s4_eig")
    _ld(asm, 0, S_E0)
    _ld(asm, 1, S_E1)
    asm.mov(2, 21)
    _ld(asm, 3, S_EIG_SCR)
    asm.bl("_smallest_gen_eig")
    _std(asm, 0, S_LAMBDA_LIML)

    # Solve LIML (k = lambda_liml)
    asm.fmov_d(5, 0)
    _emit_kclass_solve(asm, 5, S_BETA_LIML, "_liml")

    # LIML residuals -> IID SEs
    _ld(asm, 0, S_W_PTR)
    _ld(asm, 1, S_X_PTR)
    _ld(asm, 2, S_BETA_LIML)
    _ld(asm, 3, S_K)
    _ld(asm, 4, S_NSTRIDE)
    _ld(asm, 5, S_U)
    asm.bl("_compute_residual")

    _ld(asm, 9, S_N)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(5, 0, 1)
    _emit_diag_sqrt_scaled(asm, S_HK_INV, S_SE_LIML, 5, "_se_liml")

    # Solve Fuller(1): k_fuller = lambda_liml - 1 / (N - L)
    _ldd(asm, 5, S_LAMBDA_LIML)
    _ld(asm, 9, S_N)
    _ld(asm, 10, S_L)
    asm.sub(9, 9, 10)
    asm.ucvtf_d_x(1, 9)
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(1, 2, 1)
    asm.fsub_d(5, 5, 1)
    _emit_kclass_solve(asm, 5, S_BETA_FUL, "_fuller")


def _emit_gmm_step(
    asm: Arm64Asm, s_slot: int, beta_slot: int, se_slot: int, j_slot: int, lbl: str
) -> None:
    """Two-step efficient GMM given meat S in s_slot."""
    _ld(asm, 20, S_L)
    _ld(asm, 21, S_K)

    # W_opt = inv(S)
    _ld(asm, 0, s_slot)
    _ld(asm, 1, S_WOPT)
    asm.mov(2, 20)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    # TMP1 = W_opt * ZtX (L x K)
    _ld(asm, 0, S_WOPT)
    _ld(asm, 1, S_ZTX)
    _ld(asm, 2, S_TMP1)
    asm.mov(3, 20)
    asm.mov(4, 20)
    asm.mov(5, 21)
    asm.bl("_mat_mul")

    # A_gmm = ZtX' * TMP1 (K x K)
    _ld(asm, 0, S_ZTX)
    _ld(asm, 1, S_TMP1)
    _ld(asm, 2, S_AGMM)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.mov(5, 21)
    asm.bl("_mat_tmul")

    # wm_vec = W_opt * Zty (L x 1)
    _ld(asm, 0, S_WOPT)
    _ld(asm, 1, S_ZTY)
    _ld(asm, 2, S_WMVEC)
    asm.mov(3, 20)
    asm.mov(4, 20)
    asm.movz(5, 1)
    asm.bl("_mat_mul")

    # rhs_gmm = ZtX' * wm_vec (K x 1)
    _ld(asm, 0, S_ZTX)
    _ld(asm, 1, S_WMVEC)
    _ld(asm, 2, S_RHSGMM)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.movz(5, 1)
    asm.bl("_mat_tmul")

    # A_gmm_inv = inv(A_gmm)
    _ld(asm, 0, S_AGMM)
    _ld(asm, 1, S_AGMM_INV)
    asm.mov(2, 21)
    _ld(asm, 3, S_AUG)
    asm.bl("_mat_inv")

    # beta_gmm = A_gmm_inv * rhs_gmm
    _ld(asm, 0, S_AGMM_INV)
    _ld(asm, 1, S_RHSGMM)
    _ld(asm, 2, beta_slot)
    asm.mov(3, 21)
    asm.mov(4, 21)
    asm.movz(5, 1)
    asm.bl("_mat_mul")

    asm.ldr_d_lit(5, "c_one")
    _emit_diag_sqrt_scaled(asm, S_AGMM_INV, se_slot, 5, f"{lbl}_se")

    # Hansen J: m = Zty - ZtX * beta_gmm; J = m' * W_opt * m
    _ld(asm, 20, S_L)
    _ld(asm, 21, S_K)
    _ld(asm, 0, S_ZTX)
    _ld(asm, 1, beta_slot)
    _ld(asm, 2, S_MVEC)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.movz(5, 1)
    asm.bl("_mat_mul")

    _ld(asm, 22, S_ZTY)
    _ld(asm, 23, S_MVEC)
    asm.movz(9, 0)
    asm.label(f"{lbl}_m")
    asm.cmp(9, 20)
    asm.b_cond("hs", f"{lbl}_wm")
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.ldr_d_reg_lsl3(1, 23, 9)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b(f"{lbl}_m")

    asm.label(f"{lbl}_wm")
    _ld(asm, 0, S_WOPT)
    _ld(asm, 1, S_MVEC)
    _ld(asm, 2, S_WMVEC)
    asm.mov(3, 20)
    asm.mov(4, 20)
    asm.movz(5, 1)
    asm.bl("_mat_mul")

    _ld(asm, 22, S_MVEC)
    _ld(asm, 23, S_WMVEC)
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label(f"{lbl}_j")
    asm.cmp(9, 20)
    asm.b_cond("hs", f"{lbl}_jdone")
    asm.ldr_d_reg_lsl3(1, 22, 9)
    asm.ldr_d_reg_lsl3(2, 23, 9)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(9, 9, 1)
    asm.b(f"{lbl}_j")
    asm.label(f"{lbl}_jdone")
    _std(asm, 0, j_slot)


def _emit_stage5_gmm(asm: Arm64Asm) -> None:
    """Stage 5: Two-Step Efficient GMM & Hansen J (HC and optional Cluster)."""
    _emit_gmm_step(asm, S_SHC, S_BETA_GMM_HC, S_SE_GMM_HC, S_HANSEN_J_HC, "_gmm_hc")
    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_s5_cl_skip")
    _emit_gmm_step(asm, S_SCL, S_BETA_GMM_CL, S_SE_GMM_CL, S_HANSEN_J_CL, "_gmm_cl")
    asm.label("_s5_cl_skip")


def _emit_stage6_weakiv_and_ar(asm: Arm64Asm) -> None:
    """Stage 6: Cragg-Donald F, Kleibergen-Paap HC/CL F, Exact AR Test & 95% AR CI."""
    _ld(asm, 19, S_E0)
    _ld(asm, 20, S_E1)
    _ld(asm, 21, S_N)
    _ld(asm, 22, S_L)
    _ld(asm, 23, S_LEXCL)
    asm.sub(24, 21, 22)  # N - L
    asm.ucvtf_d_x(6, 23)  # L_excl (FP64)
    asm.ucvtf_d_x(7, 24)  # N - L (FP64)

    # AR_F_IID = ((E0[0] - E1[0]) / L_excl) / (E1[0] / (N - L))
    asm.ldr_d(0, 19, 0)
    asm.ldr_d(1, 20, 0)
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_s6_e10_pos")
    emit_exit(asm, 6)
    asm.label("_s6_e10_pos")
    asm.fsub_d(2, 0, 1)  # ed00
    asm.fdiv_d(3, 2, 6)
    asm.fdiv_d(4, 1, 7)
    asm.fdiv_d(3, 3, 4)
    _std(asm, 3, S_AR_F_IID)
    asm.fmul_d(4, 3, 6)
    _std(asm, 4, S_AR_CHI2_IID)

    _ld(asm, 25, S_KENDOG)
    asm.cmp_imm(25, 1)
    asm.b_cond("ne", "_s6_multi_endog")

    # ---- K_endog == 1 path ----
    # E0, E1 are 2x2: offsets 0, 8, 16, 24
    asm.ldr_d(0, 19, 24)
    asm.ldr_d(1, 20, 24)
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_s6_e11_pos")
    emit_exit(asm, 6)
    asm.label("_s6_e11_pos")
    asm.fsub_d(2, 0, 1)  # ed11
    asm.fdiv_d(3, 2, 6)
    asm.fdiv_d(4, 1, 7)
    asm.fdiv_d(3, 3, 4)
    _std(asm, 3, S_F_CD)

    # Asymptotic 95% chi2 critical value for df = L_excl (Wilson-Hilferty for df > 64)
    asm.cmp_imm(23, 64)
    asm.b_cond("hi", "_s6_wh")
    asm.adr(9, "tbl_chi2_95")
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.b("_s6_ar_quad")
    asm.label("_s6_wh")
    # Wilson-Hilferty: d * (1 - 2/(9d) + z*sqrt(2/(9d)))^3
    asm.ldr_d_lit(1, "c_2_9")
    asm.fdiv_d(1, 1, 6)  # 2/(9d)
    asm.fsqrt_d(2, 1)
    asm.ldr_d_lit(3, "c_wh_z")
    asm.ldr_d_lit(4, "c_one")
    asm.fsub_d(4, 4, 1)
    asm.fmadd_d(4, 3, 2, 4)
    asm.fmul_d(0, 4, 4)
    asm.fmul_d(0, 0, 4)
    asm.fmul_d(0, 0, 6)

    # Quadratic/linear inequality for closed-form asymptotic chi2 95% AR CI: A*b^2 + B*b + C <= 0
    # AR_CI_TYPE: 0=[lo,hi], 1=(-inf,lo]U[hi,+inf), 2=empty, 3=(-inf,+inf), 4=(-inf,hi], 5=[lo,+inf)
    asm.label("_s6_ar_quad")
    asm.fdiv_d(5, 0, 7)  # d5 = alpha = c_crit / (N - L)
    asm.ldr_d(0, 19, 0)
    asm.ldr_d(1, 20, 0)
    asm.fsub_d(2, 0, 1)  # ed00
    asm.fmsub_d(16, 5, 1, 2)  # d16 = qc = ed00 - alpha * E1[0,0]

    asm.ldr_d(0, 19, 8)
    asm.ldr_d(1, 20, 8)
    asm.fsub_d(2, 0, 1)  # ed01
    asm.fmsub_d(17, 5, 1, 2)
    asm.ldr_d_lit(3, "c_two")
    asm.fmul_d(17, 17, 3)
    asm.fneg_d(17, 17)  # d17 = qb = -2 * (ed01 - alpha * E1[0,1])

    asm.ldr_d(0, 19, 24)
    asm.ldr_d(1, 20, 24)
    asm.fsub_d(2, 0, 1)  # ed11
    asm.fmsub_d(18, 5, 1, 2)  # d18 = qa = ed11 - alpha * E1[1,1]

    # Degenerate linear case: |qa| <= 1e-13 * (|qb| + |qc| + 1e-300)
    asm.fabs_d(0, 18)
    asm.fabs_d(1, 17)
    asm.fabs_d(2, 16)
    asm.fadd_d(3, 1, 2)
    asm.ldr_d_lit(4, "c_eps_abs")
    asm.fadd_d(3, 3, 4)
    asm.ldr_d_lit(4, "c_eps_ar")
    asm.fmul_d(3, 3, 4)
    asm.fcmp_d(0, 3)
    asm.b_cond("le", "_s6_qa_zero")

    # Non-degenerate quadratic: disc = qb^2 - 4*qa*qc
    asm.fmul_d(19, 17, 17)
    asm.ldr_d_lit(3, "c_four")
    asm.fmul_d(4, 3, 18)
    asm.fmsub_d(19, 4, 16, 19)  # d19 = disc

    asm.fadd_d(20, 18, 18)  # d20 = 2 * qa
    asm.fcmp_d_zero(18)
    asm.b_cond("mi", "_s6_qa_neg")

    # qa > 0
    asm.fcmp_d_zero(19)
    asm.b_cond("mi", "_s6_ar_empty")
    asm.fsqrt_d(19, 19)
    asm.fneg_d(0, 17)
    asm.fsub_d(1, 0, 19)
    asm.fdiv_d(1, 1, 20)  # lo
    asm.fadd_d(2, 0, 19)
    asm.fdiv_d(2, 2, 20)  # hi
    asm.movz(9, 0)
    _st(asm, 9, S_AR_CI_TYPE)
    _std(asm, 1, S_AR_CI_LO)
    _std(asm, 2, S_AR_CI_HI)
    asm.b("_s6_kp_ar_rob")

    # Degenerate linear inequality: qb * beta + qc <= 0
    asm.label("_s6_qa_zero")
    asm.fabs_d(1, 17)
    asm.fabs_d(2, 16)
    asm.ldr_d_lit(4, "c_eps_abs")
    asm.fadd_d(2, 2, 4)
    asm.ldr_d_lit(4, "c_eps_ar")
    asm.fmul_d(2, 2, 4)
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_s6_lin_nonzero")
    # Constant inequality: qc <= 0 -> all R, else empty
    asm.fcmp_d_zero(16)
    asm.b_cond("le", "_s6_ar_all")
    asm.b("_s6_ar_empty")

    asm.label("_s6_lin_nonzero")
    asm.fneg_d(0, 16)
    asm.fdiv_d(0, 0, 17)  # root = -qc / qb
    asm.fcmp_d_zero(17)
    asm.b_cond("mi", "_s6_lin_right")
    # qb > 0 => beta <= root: (-inf, root] (type 4)
    asm.movz(9, 4)
    _st(asm, 9, S_AR_CI_TYPE)
    asm.ldr_d_lit(1, "c_neg_inf")
    _std(asm, 1, S_AR_CI_LO)
    _std(asm, 0, S_AR_CI_HI)
    asm.b("_s6_kp_ar_rob")

    asm.label("_s6_lin_right")
    # qb < 0 => beta >= root: [root, +inf) (type 5)
    asm.movz(9, 5)
    _st(asm, 9, S_AR_CI_TYPE)
    _std(asm, 0, S_AR_CI_LO)
    asm.ldr_d_lit(1, "c_pos_inf")
    _std(asm, 1, S_AR_CI_HI)
    asm.b("_s6_kp_ar_rob")

    asm.label("_s6_ar_empty")
    asm.movz(9, 2)
    _st(asm, 9, S_AR_CI_TYPE)
    asm.movi_2d_zero(0)
    _std(asm, 0, S_AR_CI_LO)
    _std(asm, 0, S_AR_CI_HI)
    asm.b("_s6_kp_ar_rob")

    asm.label("_s6_qa_neg")
    asm.fcmp_d_zero(19)
    asm.b_cond("ls", "_s6_ar_all")
    asm.fsqrt_d(19, 19)
    asm.fneg_d(0, 17)
    asm.fadd_d(1, 0, 19)
    asm.fdiv_d(1, 1, 20)  # r1 (since 2*qa < 0, (-qb+sd)/(2qa) < (-qb-sd)/(2qa))
    asm.fsub_d(2, 0, 19)
    asm.fdiv_d(2, 2, 20)  # r2
    asm.movz(9, 1)
    _st(asm, 9, S_AR_CI_TYPE)
    _std(asm, 1, S_AR_CI_LO)
    _std(asm, 2, S_AR_CI_HI)
    asm.b("_s6_kp_ar_rob")

    asm.label("_s6_ar_all")
    asm.movz(9, 3)
    _st(asm, 9, S_AR_CI_TYPE)
    asm.ldr_d_lit(0, "c_neg_inf")
    asm.ldr_d_lit(1, "c_pos_inf")
    _std(asm, 0, S_AR_CI_LO)
    _std(asm, 1, S_AR_CI_HI)

    # First-stage residual for KP_F_HC and KP_F_CL
    asm.label("_s6_kp_ar_rob")
    _ld(asm, 20, S_L)
    _ld(asm, 21, S_K)
    _ld(asm, 22, S_PZX)
    _ld(asm, 23, S_MVEC)
    asm.movz(9, 0)
    asm.label("_s6_copy_pi")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_s6_fs_res")
    asm.mul(10, 9, 21)
    asm.ldr_d_reg_lsl3(0, 22, 10)  # PZX[i*K + 0]
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_s6_copy_pi")

    asm.label("_s6_fs_res")
    _ld(asm, 0, S_X_PTR)  # x_endog col 0
    _ld(asm, 1, S_Z_PTR)
    _ld(asm, 2, S_MVEC)
    _ld(asm, 3, S_L)
    _ld(asm, 4, S_NSTRIDE)
    _ld(asm, 5, S_U)
    asm.bl("_compute_residual")

    _ld(asm, 0, S_U)
    _ld(asm, 1, S_Z_PTR)
    _ld(asm, 2, S_NSTRIDE)
    _ld(asm, 3, S_L)
    _ld(asm, 4, S_UZ_TILE)
    _ld(asm, 5, S_SHC)
    asm.bl("_compute_hc_meat")

    # hc_fs_scale = N / (N - L)
    _ld(asm, 9, S_N)
    _ld(asm, 10, S_L)
    asm.sub(11, 9, 10)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 11)
    asm.fdiv_d(0, 0, 1)
    _ld(asm, 0, S_MVEC)
    _ld(asm, 1, S_SHC)
    asm.bl("_compute_excl_wald_f")
    _std(asm, 0, S_F_KP_HC)

    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_s6_rf_res")
    _ld(asm, 0, S_U)
    _ld(asm, 1, S_SCL)
    asm.bl("_compute_cl_meat")

    # cl_fs_scale = (G/(G-1)) * ((N-1)/(N-L))
    _ld(asm, 9, S_GCL)
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    _ld(asm, 9, S_N)
    asm.sub_imm(10, 9, 1)
    _ld(asm, 11, S_L)
    asm.sub(12, 9, 11)
    asm.ucvtf_d_x(1, 10)
    asm.ucvtf_d_x(2, 12)
    asm.fdiv_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)
    _ld(asm, 0, S_MVEC)
    _ld(asm, 1, S_SCL)
    asm.bl("_compute_excl_wald_f")
    _std(asm, 0, S_F_KP_CL)

    # Reduced-form residual v_rf = y - Z * PZy for Robust/Cluster AR F at H0: beta = 0
    asm.label("_s6_rf_res")
    _ld(asm, 0, S_W_PTR)
    _ld(asm, 1, S_Z_PTR)
    _ld(asm, 2, S_PZY)
    _ld(asm, 3, S_L)
    _ld(asm, 4, S_NSTRIDE)
    _ld(asm, 5, S_U)
    asm.bl("_compute_residual")

    _ld(asm, 0, S_U)
    _ld(asm, 1, S_Z_PTR)
    _ld(asm, 2, S_NSTRIDE)
    _ld(asm, 3, S_L)
    _ld(asm, 4, S_UZ_TILE)
    _ld(asm, 5, S_SHC)
    asm.bl("_compute_hc_meat")

    _ld(asm, 9, S_N)
    _ld(asm, 10, S_L)
    asm.sub(11, 9, 10)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 11)
    asm.fdiv_d(0, 0, 1)
    _ld(asm, 0, S_PZY)
    _ld(asm, 1, S_SHC)
    asm.bl("_compute_excl_wald_f")
    _std(asm, 0, S_AR_F_HC)

    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_s6_done")
    _ld(asm, 0, S_U)
    _ld(asm, 1, S_SCL)
    asm.bl("_compute_cl_meat")

    _ld(asm, 9, S_GCL)
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    _ld(asm, 9, S_N)
    asm.sub_imm(10, 9, 1)
    _ld(asm, 11, S_L)
    asm.sub(12, 9, 11)
    asm.ucvtf_d_x(1, 10)
    asm.ucvtf_d_x(2, 12)
    asm.fdiv_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)
    _ld(asm, 0, S_PZY)
    _ld(asm, 1, S_SCL)
    asm.bl("_compute_excl_wald_f")
    _std(asm, 0, S_AR_F_CL)
    asm.b("_s6_done")

    # ---- K_endog > 1 path: Cragg-Donald minimum eigenvalue F ----
    asm.label("_s6_multi_endog")
    _ld(asm, 21, S_P)
    _ld(asm, 26, S_TMP1)  # Ed_xx (K_endog x K_endog)
    _ld(asm, 27, S_TMP2)  # E1_xx (K_endog x K_endog)
    asm.movz(9, 0)
    asm.label("_s6_me_i")
    asm.cmp(9, 25)
    asm.b_cond("hs", "_s6_me_eig")
    asm.add_imm(11, 9, 1)
    asm.mul(11, 11, 21)
    asm.movz(10, 0)
    asm.label("_s6_me_j")
    asm.cmp(10, 25)
    asm.b_cond("hs", "_s6_me_inext")
    asm.add_imm(12, 10, 1)
    asm.add(12, 11, 12)
    asm.ldr_d_reg_lsl3(0, 19, 12)
    asm.ldr_d_reg_lsl3(1, 20, 12)
    asm.fsub_d(0, 0, 1)
    asm.mul(13, 9, 25)
    asm.add(13, 13, 10)
    asm.str_d_reg_lsl3(0, 26, 13)
    asm.str_d_reg_lsl3(1, 27, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_s6_me_j")
    asm.label("_s6_me_inext")
    asm.add_imm(9, 9, 1)
    asm.b("_s6_me_i")

    asm.label("_s6_me_eig")
    asm.mov(0, 26)
    asm.mov(1, 27)
    asm.mov(2, 25)
    _ld(asm, 3, S_EIG_SCR)
    asm.bl("_smallest_gen_eig")
    _ld(asm, 9, S_N)
    _ld(asm, 10, S_L)
    asm.sub(9, 9, 10)
    _ld(asm, 11, S_LEXCL)
    asm.ucvtf_d_x(1, 9)
    asm.ucvtf_d_x(2, 11)
    asm.fdiv_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)
    _std(asm, 0, S_F_CD)

    asm.label("_s6_done")
    # Stop hardware timer: compute_ms = (cntvct_end - cntvct_start) * 1000.0 / cntfrq
    asm.mrs_cntvct(9)
    _ld(asm, 10, S_T_START)
    asm.sub(9, 9, 10)
    asm.mrs_cntfrq(10)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.ldr_d_lit(2, "c_1e3")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    _std(asm, 0, S_COMPUTE_MS)


def _emit_print_scalar_u64(asm: Arm64Asm, name: str, slot: int) -> None:
    lbl = f"lbl_{name}"
    text = f"{name}=".encode("ascii")
    asm.add_rodata(lbl, text, align=4)
    asm.adr(0, lbl)
    asm.movz(1, len(text))
    _ld(asm, 2, slot)
    asm.bl("_print_kv_u64")


def _emit_print_scalar_f64(asm: Arm64Asm, name: str, slot: int) -> None:
    lbl = f"lbl_{name}"
    text = f"{name}=".encode("ascii")
    asm.add_rodata(lbl, text, align=4)
    asm.adr(0, lbl)
    asm.movz(1, len(text))
    _ldd(asm, 0, slot)
    asm.bl("_print_kv_f64")


def _emit_print_vec(asm: Arm64Asm, prefix: str, ptr_slot: int) -> None:
    lbl = f"lbl_{prefix}"
    text = f"{prefix}_".encode("ascii")
    asm.add_rodata(lbl, text, align=4)
    asm.adr(0, lbl)
    asm.movz(1, len(text))
    _ld(asm, 2, ptr_slot)
    _ld(asm, 3, S_K)
    asm.bl("_print_vec_f64")


def _emit_stage7_output_and_exit(asm: Arm64Asm) -> None:
    """Emit all 17-digit KEY=VALUE metrics, unmap memory, and SYS_exit(0)."""
    _emit_print_scalar_u64(asm, "N", S_N)
    _emit_print_scalar_u64(asm, "K_ENDOG", S_KENDOG)
    _emit_print_scalar_u64(asm, "K_EXOG", S_KEXOG)
    _emit_print_scalar_u64(asm, "L_EXCL", S_LEXCL)
    _emit_print_scalar_u64(asm, "G_CL", S_GCL)

    _emit_print_vec(asm, "BETA_2SLS", S_BETA2SLS)
    _emit_print_vec(asm, "SE_2SLS_IID", S_SE_IID)
    _emit_print_vec(asm, "SE_2SLS_HC0", S_SE_HC0)
    _emit_print_vec(asm, "SE_2SLS_HC1", S_SE_HC1)

    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_out_no_cl1")
    _emit_print_vec(asm, "SE_2SLS_CL", S_SE_CL)
    _emit_print_vec(asm, "SE_2SLS_CRV1", S_SE_CRV1)
    asm.label("_out_no_cl1")

    _emit_print_scalar_f64(asm, "LAMBDA_LIML", S_LAMBDA_LIML)
    _emit_print_vec(asm, "BETA_LIML", S_BETA_LIML)
    _emit_print_vec(asm, "SE_LIML_IID", S_SE_LIML)
    _emit_print_vec(asm, "BETA_FULLER1", S_BETA_FUL)
    _emit_print_vec(asm, "BETA_GMM_HC", S_BETA_GMM_HC)
    _emit_print_vec(asm, "SE_GMM_HC", S_SE_GMM_HC)
    _emit_print_scalar_f64(asm, "HANSEN_J_HC", S_HANSEN_J_HC)

    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_out_no_cl2")
    _emit_print_vec(asm, "BETA_GMM_CL", S_BETA_GMM_CL)
    _emit_print_vec(asm, "SE_GMM_CL", S_SE_GMM_CL)
    _emit_print_scalar_f64(asm, "HANSEN_J_CL", S_HANSEN_J_CL)
    asm.label("_out_no_cl2")

    _emit_print_scalar_f64(asm, "FIRST_STAGE_F", S_F_CD)
    _ld(asm, 9, S_KENDOG)
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_out_no_kp")
    _emit_print_scalar_f64(asm, "KP_F_HC", S_F_KP_HC)
    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_out_no_kp")
    _emit_print_scalar_f64(asm, "KP_F_CL", S_F_KP_CL)
    asm.label("_out_no_kp")

    _emit_print_scalar_f64(asm, "AR_STAT_IID", S_AR_F_IID)
    _emit_print_scalar_f64(asm, "AR_CHI2_IID", S_AR_CHI2_IID)

    _ld(asm, 9, S_KENDOG)
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_out_done")
    _emit_print_scalar_u64(asm, "AR_CI_TYPE", S_AR_CI_TYPE)
    _emit_print_scalar_f64(asm, "AR_CI_LO", S_AR_CI_LO)
    _emit_print_scalar_f64(asm, "AR_CI_HI", S_AR_CI_HI)
    _emit_print_scalar_f64(asm, "AR_STAT_HC", S_AR_F_HC)
    _ld(asm, 9, S_GCL)
    asm.cbz(9, "_out_done")
    _emit_print_scalar_f64(asm, "AR_STAT_CL", S_AR_F_CL)

    asm.label("_out_done")
    _emit_print_scalar_f64(asm, "COMPUTE_MS", S_COMPUTE_MS)

    # Clean munmap of input file & workspace
    _ld(asm, 0, S_FILE_PTR)
    _ld(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    asm.mov(0, STATE)
    _ld(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    emit_exit(asm, 0)


def build_ivreg2_binary(out_path: pathlib.Path | None = None) -> dict:
    """Assemble raw ARM64+NEON machine code and emit signed Mach-O executable."""
    if out_path is None:
        out_path = pathlib.Path(__file__).resolve().parent.parent / "build" / "silicon_ivreg2"

    asm = Arm64Asm()
    _emit_rodata_constants(asm)

    # Entrypoint at offset 0 of __text
    asm.label("_start")
    _emit_stage0_open_and_alloc(asm)
    _emit_stage1_gram(asm)
    _emit_stage2_and_3_2sls(asm)
    _emit_stage4_liml_fuller(asm)
    _emit_stage5_gmm(asm)
    _emit_stage6_weakiv_and_ar(asm)
    _emit_stage7_output_and_exit(asm)

    # Subroutines placed after _start
    _emit_print_u64(asm)
    _emit_print_f64_17(asm)
    _emit_print_kv_helpers(asm)
    _emit_mat_zero(asm)
    _emit_neon_dot4(asm)
    _emit_neon_syrk_tile(asm)
    _emit_mat_mirror(asm)
    _emit_mat_mul_family(asm)
    _emit_mat_inv(asm)
    _emit_cholesky_and_gen_eig(asm)
    _emit_residual_and_meats(asm)

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_ivreg2")
    return info


if __name__ == "__main__":
    meta = build_ivreg2_binary()
    print(
        f"Emitted {meta['binary']}: {meta['total_bytes']:,} bytes "
        f"({meta['instruction_count']:,} ARM64 instructions, "
        f"{meta['rodata_bytes']:,}B rodata, sha256={meta['sha256'][:16]}...)"
    )
