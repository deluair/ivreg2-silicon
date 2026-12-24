"""Parity Class A, independent QR oracle, chi2 table, and malformed-input safety tests.

Covers:
  - Raw ARM64+NEON (`build/silicon_ivreg2`)
  - Matched 2x4 NEON-blocked C (`build/c_ivreg2_simd`, `build/c_ivreg2_simd_fast`)
  - Unblocked C (`build/c_ivreg2`, `build/c_ivreg2_fast`)
  - StataNow 19.5 SE `ivregress` oracle constants (reproducible via `benchmarks/stata_ivreg2_oracle.do`)
  - Independent Python QR-based econometric oracle (verifying Fuller(1) and asymptotic chi2 AR bounds)
  - Malformed & edge inputs (truncated file, misaligned stride, overflow dims, out-of-range cluster ID,
    collinear singular IV, NaN inputs, and degenerate A == 0 Anderson-Rubin linear half-line)
"""

from __future__ import annotations

import math
import pathlib
import struct
import subprocess

import numpy as np
import pytest
from scipy import stats

from baselines.python.ivreg2_ref import load_c2siv001
from silicon.kernel_ivreg2 import CHI2_95

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_ivreg2"
C_BIN = REPO_ROOT / "build" / "c_ivreg2"
C_SIMD_BIN = REPO_ROOT / "build" / "c_ivreg2_simd"
C_SIMD_FAST_BIN = REPO_ROOT / "build" / "c_ivreg2_simd_fast"
ALL_BINS = (SILICON_BIN, C_BIN, C_SIMD_BIN, C_SIMD_FAST_BIN)

# Exact 17-digit oracle constants from StataNow 19.5 SE `ivregress` (`benchmarks/stata_ivreg2_oracle.do`)
STATA_CARD1 = {
    "BETA_2SLS_0": 0.16084866459595523,
    "BETA_2SLS_1": 0.11921114430474161,
    "BETA_2SLS_2": -0.0023052356761225218,
    "BETA_2SLS_3": -0.10197266192928033,
    "BETA_2SLS_4": -0.095118715160389319,
    "BETA_2SLS_5": 0.11657361909879597,
    "BETA_2SLS_6": 3.272103191006535,
    "SE_2SLS_IID_0": 0.048572503746359255,
    "SE_2SLS_HC0_0": 0.048513966442548823,
    "SE_2SLS_HC1_0": 0.048570476614813299,
    "LAMBDA_LIML": 1.0008582992691875,
    "BETA_LIML_0": 0.17463791955378838,
    "SE_LIML_IID_0": 0.0537630066864664,
    "BETA_GMM_HC_0": 0.15883858824495078,
    "SE_GMM_HC_0": 0.048498269100028968,
    "HANSEN_J_HC": 2.6532141290738669,
    "FIRST_STAGE_F": 9.4526885270707979,
    "KP_F_HC": 9.7167707520496318,
}

STATA_CARD2 = {
    "BETA_2SLS_0": 0.1058038139390237,
    "BETA_2SLS_1": 0.16948234931863559,
    "SE_2SLS_CL_0": 0.049436299516390225,
    "SE_2SLS_CRV1_0": 0.050920325885628122,
    "LAMBDA_LIML": 1.0017926981614647,
    "BETA_LIML_0": 0.11793021738139942,
    "BETA_LIML_1": 0.16103067170570284,
    "BETA_GMM_CL_0": 0.097587207158522205,
    "SE_GMM_CL_0": 0.046756290488047539,
    "HANSEN_J_CL": 6.4682893257726102,
}

STATA_AK91 = {
    "BETA_2SLS_0": 0.089115458774638029,
    "SE_2SLS_IID_0": 0.016109820090978264,
    "SE_2SLS_HC1_0": 0.016212302205057604,
    "SE_2SLS_CL_0": 0.012385073075605508,
    "LAMBDA_LIML": 1.0000770729937587,
    "BETA_LIML_0": 0.092876413746125763,
    "SE_LIML_IID_0": 0.017744144492004708,
    "BETA_GMM_HC_0": 0.090695375776270737,
    "SE_GMM_HC_0": 0.016195301981991952,
    "HANSEN_J_HC": 24.652963940330856,
    "BETA_GMM_CL_0": 0.092089084252691578,
    "SE_GMM_CL_0": 0.0078460787077085925,
    "HANSEN_J_CL": 25.834771135069271,
    "FIRST_STAGE_F": 4.9070689004449006,
    "KP_F_HC": 4.8007502386583942,
    "KP_F_CL": 10.818155205288905,
}


def run_binary(bin_path: pathlib.Path, data_path: pathlib.Path) -> dict[str, float]:
    proc = subprocess.run([str(bin_path), str(data_path)], capture_output=True, text=True, check=True)
    out: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-15)


def assert_all_close(got: dict[str, float], ref: dict[str, float], tol: float, label: str) -> None:
    for k, expected in ref.items():
        if k == "COMPUTE_MS":
            continue
        assert k in got, f"{label}: missing key {k}"
        err = rel_err(got[k], expected)
        assert err < tol, (
            f"{label} mismatch on {k}: got={got[k]:.17g}, ref={expected:.17g}, rel_err={err:.3e} >= {tol}"
        )


def pack_raw_c2siv001(
    out_path: pathlib.Path,
    y: np.ndarray,
    x_endog: np.ndarray,
    x_exog: np.ndarray,
    z_excl: np.ndarray,
    cl: np.ndarray | None = None,
    g_cl: int | None = None,
    n_stride_override: int | None = None,
) -> pathlib.Path:
    y = np.asarray(y, dtype="<f8").reshape(-1)
    x_endog = np.asarray(x_endog, dtype="<f8")
    x_exog = np.asarray(x_exog, dtype="<f8")
    z_excl = np.asarray(z_excl, dtype="<f8")
    if x_endog.ndim == 1:
        x_endog = x_endog[:, None]
    if x_exog.ndim == 1:
        x_exog = x_exog[:, None]
    if z_excl.ndim == 1:
        z_excl = z_excl[:, None]
    n = y.shape[0]
    k_endog, k_exog, l_excl = x_endog.shape[1], x_exog.shape[1], z_excl.shape[1]
    n_stride = n_stride_override if n_stride_override is not None else ((n + 3) & ~3)
    if g_cl is None:
        g_cl = int(np.max(cl)) + 1 if cl is not None else 0
    m = 1 + k_endog + k_exog + l_excl
    mat = np.zeros((m, n_stride), dtype="<f8")
    mat[0, :n] = y
    mat[1 : 1 + k_endog, :n] = x_endog.T
    mat[1 + k_endog : 1 + k_endog + k_exog, :n] = x_exog.T
    mat[1 + k_endog + k_exog :, :n] = z_excl.T
    hdr = struct.pack("<8sQQQQQQQ", b"C2SIV001", n, k_endog, k_exog, l_excl, g_cl, n_stride, 0)
    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(mat.tobytes(order="C"))
        if cl is not None:
            f.write(np.asarray(cl, dtype="<u4").tobytes())
    return out_path


def qr_iv_oracle(data_path: pathlib.Path) -> dict[str, float]:
    """Independent QR-decomposition IV oracle (no Gram normal equations) for Fuller(1) & AR."""
    d = load_c2siv001(data_path)
    n, k_endog, k_exog, l_excl = d["N"], d["K_endog"], d["K_exog"], d["L_excl"]
    l_dim = k_exog + l_excl
    y = d["y"]
    x = d["X"]
    z = d["Z"]
    x_exog = x[:, k_endog:]
    w0 = np.column_stack([y, x[:, :k_endog]])

    # Orthogonal projections via thin QR (independent of normal-equation Gram matrices)
    qz, _ = np.linalg.qr(z, mode="reduced")
    qx, _ = np.linalg.qr(x_exog, mode="reduced")
    m0_w0 = w0 - qx @ (qx.T @ w0)
    m1_w0 = w0 - qz @ (qz.T @ w0)
    e0 = m0_w0.T @ m0_w0
    e1 = m1_w0.T @ m1_w0

    # Generalized eigenvalue of (E0, E1)
    l1 = np.linalg.cholesky(e1)
    l1_inv = np.linalg.inv(l1)
    c_mat = l1_inv @ e0 @ l1_inv.T
    c_mat = 0.5 * (c_mat + c_mat.T)
    lam = float(np.linalg.eigvalsh(c_mat)[0])

    # Fuller(1) k-class solve using orthogonal QR decomposition (avoids X'X - X'PzX cancellation)
    qtx = qz.T @ x
    qty = qz.T @ y
    x_res = x - qz @ qtx
    y_res = y - qz @ qty
    k_ful = lam - 1.0 / (n - l_dim)
    h_ful = qtx.T @ qtx + (1.0 - k_ful) * (x_res.T @ x_res)
    rhs_ful = qtx.T @ qty + (1.0 - k_ful) * (x_res.T @ y_res)
    beta_ful = np.linalg.solve(h_ful, rhs_ful)

    out: dict[str, float] = {
        "LAMBDA_LIML": lam,
        "BETA_FULLER1_0": float(beta_ful[0]),
        "AR_STAT_IID": float(((e0[0, 0] - e1[0, 0]) / l_excl) / (e1[0, 0] / (n - l_dim))),
    }
    if k_endog == 1:
        ed = e0 - e1
        c_crit = float(stats.chi2.ppf(0.95, l_excl))
        alpha = c_crit / (n - l_dim)
        qa = ed[1, 1] - alpha * e1[1, 1]
        qb = -2.0 * (ed[0, 1] - alpha * e1[0, 1])
        qc = ed[0, 0] - alpha * e1[0, 0]
        disc = qb * qb - 4.0 * qa * qc
        assert qa > 0.0 and disc >= 0.0
        sd = math.sqrt(disc)
        out["AR_CI_LO"] = float((-qb - sd) / (2.0 * qa))
        out["AR_CI_HI"] = float((-qb + sd) / (2.0 * qa))
    return out


def test_chi2_lookup_table_matches_scipy() -> None:
    """Verify all 64 embedded chi2(df; 0.95) quantiles match SciPy to < 1e-13."""
    assert len(CHI2_95) == 65
    for df in range(1, 65):
        exact = float(stats.chi2.ppf(0.95, df))
        assert abs(CHI2_95[df] - exact) < 1e-13, f"CHI2_95[{df}] drift: {CHI2_95[df]} != {exact}"


def test_card1_parity_vs_c_qr_and_stata() -> None:
    data = REPO_ROOT / "data" / "card_1995.bin"
    si = run_binary(SILICON_BIN, data)
    cc = run_binary(C_BIN, data)
    cs = run_binary(C_SIMD_BIN, data)
    csf = run_binary(C_SIMD_FAST_BIN, data)
    qr = qr_iv_oracle(data)
    assert_all_close(si, cc, 1e-10, "Card1 silicon vs unblocked C")
    assert_all_close(si, cs, 1e-10, "Card1 silicon vs 2x4 NEON C")
    assert_all_close(si, csf, 1e-10, "Card1 silicon vs 2x4 NEON C -ffast-math")
    assert_all_close(si, STATA_CARD1, 1e-9, "Card1 silicon vs StataNow 19.5 SE")
    assert_all_close(si, qr, 1e-9, "Card1 silicon vs independent QR oracle (incl. Fuller & chi2 AR)")
    assert si["AR_CI_TYPE"] == 0.0
    assert si["AR_CI_LO"] < si["BETA_2SLS_0"] < si["BETA_LIML_0"] < si["AR_CI_HI"]


def test_card2_multi_endog_jacobi_and_crv1_parity() -> None:
    data = REPO_ROOT / "data" / "card_1995_2endog.bin"
    si = run_binary(SILICON_BIN, data)
    cc = run_binary(C_BIN, data)
    cs = run_binary(C_SIMD_BIN, data)
    qr = qr_iv_oracle(data)
    assert_all_close(si, cc, 1e-10, "Card2 silicon vs unblocked C")
    assert_all_close(si, cs, 1e-10, "Card2 silicon vs 2x4 NEON C")
    assert_all_close(si, STATA_CARD2, 1e-9, "Card2 silicon vs StataNow 19.5 SE")
    assert_all_close(si, qr, 1e-9, "Card2 silicon vs independent QR oracle")


def test_ak91_many_weak_iv_parity() -> None:
    data = REPO_ROOT / "data" / "ak91_1980.bin"
    assert data.is_file(), "data/ak91_1980.bin missing (run scripts/build_data.py — never silently skip!)"
    si = run_binary(SILICON_BIN, data)
    cc = run_binary(C_BIN, data)
    cs = run_binary(C_SIMD_BIN, data)
    csf = run_binary(C_SIMD_FAST_BIN, data)
    qr = qr_iv_oracle(data)
    assert_all_close(si, cc, 1e-8, "AK91 silicon vs unblocked C")
    assert_all_close(si, cs, 1e-8, "AK91 silicon vs 2x4 NEON C")
    assert_all_close(si, csf, 1e-8, "AK91 silicon vs 2x4 NEON C -ffast-math")
    for key in (
        "BETA_2SLS_0",
        "SE_2SLS_IID_0",
        "SE_2SLS_HC1_0",
        "SE_2SLS_CL_0",
        "LAMBDA_LIML",
        "BETA_LIML_0",
        "BETA_FULLER1_0",
        "HANSEN_J_HC",
        "HANSEN_J_CL",
        "FIRST_STAGE_F",
        "KP_F_HC",
        "KP_F_CL",
    ):
        assert rel_err(si[key], cc[key]) < 1e-10, f"AK91 headline {key} vs C >= 1e-10"
        assert rel_err(si[key], cs[key]) < 1e-10, f"AK91 headline {key} vs 2x4 NEON C >= 1e-10"
    for key in ("AR_CI_LO", "AR_CI_HI"):
        assert rel_err(si[key], cs[key]) < 1e-9, f"AK91 {key} vs 2x4 NEON C >= 1e-9"
        assert rel_err(si[key], cc[key]) < 1e-8, f"AK91 {key} vs unblocked C >= 1e-8"
    assert_all_close(si, STATA_AK91, 5e-9, "AK91 silicon vs StataNow 19.5 SE")
    assert_all_close(si, qr, 5e-9, "AK91 silicon vs independent QR oracle (incl. Fuller & chi2 AR)")
    wald_width = 2.0 * 1.959963984540054 * si["SE_2SLS_IID_0"]
    ar_width = si["AR_CI_HI"] - si["AR_CI_LO"]
    assert si["AR_CI_TYPE"] == 0.0
    assert ar_width > 2.0 * wald_width


@pytest.mark.parametrize("bin_path", ALL_BINS)
def test_cli_and_malformed_input_safety(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Verify clean non-zero exits (NEVER SIGSEGV or bogus output) on all malformed/adversarial inputs."""
    # 1. Missing argv[1] -> exit 1
    p1 = subprocess.run([str(bin_path)], capture_output=True)
    assert p1.returncode == 1

    # 2. Nonexistent file -> exit 2
    p2 = subprocess.run([str(bin_path), str(tmp_path / "missing.bin")], capture_output=True)
    assert p2.returncode == 2

    # 3. Bad magic -> exit 4
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"NOTVALID" + b"\x00" * 128)
    p3 = subprocess.run([str(bin_path), str(bad_magic)], capture_output=True)
    assert p3.returncode == 4

    # 4. Truncated file (valid header claiming 3,010 rows, only 200 bytes on disk) -> exit 3
    card_bytes = (REPO_ROOT / "data" / "card_1995.bin").read_bytes()
    trunc = tmp_path / "truncated.bin"
    trunc.write_bytes(card_bytes[:200])
    p4 = subprocess.run([str(bin_path), str(trunc)], capture_output=True)
    assert p4.returncode == 3

    # 5. Misaligned N_stride (not multiple of 4) -> exit 5
    rng = np.random.default_rng(42)
    n = 32
    z = rng.normal(size=(n, 2))
    x_ex = np.ones((n, 1))
    x_en = 0.5 * z[:, :1] + rng.normal(scale=0.5, size=(n, 1))
    y = 1.2 * x_en[:, 0] + rng.normal(scale=0.5, size=n)
    misaligned = pack_raw_c2siv001(
        tmp_path / "misaligned.bin", y, x_en, x_ex, z, n_stride_override=33
    )
    p5 = subprocess.run([str(bin_path), str(misaligned)], capture_output=True)
    assert p5.returncode == 5

    # 6. Overflow / impossible header dimensions (N = 2^60) -> exit 5
    overflow = tmp_path / "overflow.bin"
    hdr_ov = struct.pack("<8sQQQQQQQ", b"C2SIV001", 1 << 60, 1, 1, 1, 0, 1 << 60, 0)
    overflow.write_bytes(hdr_ov + b"\x00" * 64)
    p6 = subprocess.run([str(bin_path), str(overflow)], capture_output=True)
    assert p6.returncode == 5

    # 7. Under-identified / G_cl == 1 / N <= L -> exit 5
    g1 = pack_raw_c2siv001(
        tmp_path / "gcl1.bin", y, x_en, x_ex, z, cl=np.zeros(n, dtype=np.uint32), g_cl=1
    )
    p7 = subprocess.run([str(bin_path), str(g1)], capture_output=True)
    assert p7.returncode == 5

    # 8. Out-of-range cluster ID (cl[0] == G_cl, would OOB-write score array if unchecked) -> exit 5
    bad_cl = np.arange(n, dtype=np.uint32) % 4
    bad_cl[0] = 4  # out of range for G_cl = 4
    oob_cl = pack_raw_c2siv001(tmp_path / "oob_cl.bin", y, x_en, x_ex, z, cl=bad_cl, g_cl=4)
    p8 = subprocess.run([str(bin_path), str(oob_cl)], capture_output=True)
    assert p8.returncode == 5

    # 9. Singular collinear instrument (z[:, 1] == z[:, 0]) -> exit 6
    z_col = np.column_stack([z[:, 0], z[:, 0] * 1.0])
    sing = pack_raw_c2siv001(tmp_path / "singular.bin", y, x_en, x_ex, z_col)
    p9 = subprocess.run([str(bin_path), str(sing)], capture_output=True)
    assert p9.returncode == 6

    # 10. NaN input in y -> exit 5 (never prints fake finite -0.000...e+256!)
    y_nan = y.copy()
    y_nan[7] = np.nan
    nan_file = pack_raw_c2siv001(tmp_path / "nan_y.bin", y_nan, x_en, x_ex, z)
    p10 = subprocess.run([str(bin_path), str(nan_file)], capture_output=True, text=True)
    assert p10.returncode == 5
    assert "e+256" not in p10.stdout


@pytest.mark.parametrize("bin_path", ALL_BINS)
def test_degenerate_ar_linear_half_line(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Craft exact A = ed11 - alpha * e1_11 == 0 case and verify clean half-line AR CI (no NaN/div0)."""
    rng = np.random.default_rng(12345)
    n = 100
    x_ex = np.ones((n, 1))
    z_raw = rng.normal(size=(n, 2))
    # Orthogonalize z against intercept and construct exact F_CD * L_excl == chi2_95(2)
    z = z_raw - z_raw.mean(axis=0, keepdims=True)
    qz, _ = np.linalg.qr(z, mode="reduced")
    # Pick two orthonormal residuals v1, v2 orthogonal to [1, Z] so E1 is strictly SPD
    v1 = rng.normal(size=n)
    v1 -= v1.mean()
    v1 -= qz @ (qz.T @ v1)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=n)
    v2 -= v2.mean()
    v2 -= qz @ (qz.T @ v2)
    v2 -= (v1 @ v2) * v1
    v2 /= np.linalg.norm(v2)
    c_crit = float(stats.chi2.ppf(0.95, 2))
    alpha = c_crit / (n - 3)
    # Set x_endog = sqrt(alpha) * qz[:, 0] + v1 => ed11 = alpha, e1_11 = 1.0 => qa = 0.0 exactly!
    x_en = (math.sqrt(alpha) * qz[:, 0] + v1)[:, None]
    # Make y correlated with qz[:, 0] so qb != 0 (non-trivial half-line) and E1 strictly SPD
    y = 2.0 * qz[:, 0] + 0.5 * v1 + 0.5 * v2 + 0.3 * qz[:, 1]
    path = pack_raw_c2siv001(tmp_path / "ar_deg_a0.bin", y, x_en, x_ex, z)

    res = run_binary(bin_path, path)
    assert res["AR_CI_TYPE"] in (4.0, 5.0), f"Expected half-line AR_CI_TYPE 4 or 5, got {res['AR_CI_TYPE']}"
    if res["AR_CI_TYPE"] == 4.0:
        assert math.isinf(res["AR_CI_LO"]) and res["AR_CI_LO"] < 0
        assert math.isfinite(res["AR_CI_HI"])
    else:
        assert math.isfinite(res["AR_CI_LO"])
        assert math.isinf(res["AR_CI_HI"]) and res["AR_CI_HI"] > 0
