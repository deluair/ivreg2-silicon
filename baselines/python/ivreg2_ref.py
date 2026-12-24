"""NumPy/SciPy Gram-based reference implementation of the ivreg2-silicon estimator suite.

Implements 2SLS, LIML, Fuller(1), Two-Step Efficient GMM (HC & Cluster, unscaled inverse
optimal-weight SEs), IID / HC0 / HC1 / CRV1 standard errors, Cragg-Donald / Kleibergen-Paap
first-stage F, Hansen J overidentification test, and closed-form asymptotic chi2 95%
homoskedastic Anderson-Rubin confidence set on C2SIV001 binary files.
"""

from __future__ import annotations

import pathlib
import struct
import time

import numpy as np
from scipy import stats

MAGIC = b"C2SIV001"


def load_c2siv001(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    magic, n, k_endog, k_exog, l_excl, g_cl, n_stride, flags = struct.unpack_from("<8sQQQQQQQ", raw, 0)
    assert magic == MAGIC, f"Bad magic: {magic!r}"
    m_cols = 1 + k_endog + k_exog + l_excl
    off = 64
    mat = np.frombuffer(raw, dtype="<f8", count=m_cols * n_stride, offset=off).reshape(m_cols, n_stride)
    off += m_cols * n_stride * 8
    cl = np.frombuffer(raw, dtype="<u4", count=n, offset=off) if g_cl > 0 else None
    y = mat[0, :n]
    x = mat[1 : 1 + k_endog + k_exog, :n].T  # (N, K)
    z = mat[1 + k_endog : m_cols, :n].T  # (N, L) = [X_exog, Z_excl]
    return {
        "N": n,
        "K_endog": k_endog,
        "K_exog": k_exog,
        "L_excl": l_excl,
        "G_cl": g_cl,
        "N_stride": n_stride,
        "flags": flags,
        "W": mat[:, :n],
        "y": y,
        "X": x,
        "Z": z,
        "cl": cl,
    }


def _cluster_meat(u: np.ndarray, z: np.ndarray, cl: np.ndarray, g_cl: int) -> np.ndarray:
    """Compute S_cl = sum_{g=0}^{G-1} (sum_{i in g} u_i z_i)(sum_{i in g} u_i z_i)'."""
    l_dim = z.shape[1]
    scores = np.zeros((g_cl, l_dim), dtype=np.float64)
    np.add.at(scores, cl, u[:, None] * z)
    return scores.T @ scores


def solve_ivreg2_numpy(data: dict) -> dict:
    """Exact NumPy implementation matching the C and raw ARM64+NEON algorithms."""
    t0 = time.perf_counter()
    n = data["N"]
    k_endog = data["K_endog"]
    k_exog = data["K_exog"]
    l_excl = data["L_excl"]
    g_cl = data["G_cl"]
    k_dim = k_endog + k_exog
    l_dim = k_exog + l_excl

    w = data["W"]  # (M, N)
    y = data["y"]
    x = data["X"]
    z = data["Z"]
    cl = data["cl"]

    # Stage 1: Single symmetric Gram matrix G = W @ W'
    gram = w @ w.T

    # Subblocks: W = [y(0), X_endog(1..k_endog), X_exog(1+k_endog..k_dim), Z_excl(1+k_dim..M-1)]
    xty = gram[1 : 1 + k_dim, 0]
    xtx = gram[1 : 1 + k_dim, 1 : 1 + k_dim]
    ztz = gram[1 + k_endog :, 1 + k_endog :]
    ztx = gram[1 + k_endog :, 1 : 1 + k_dim]
    zty = gram[1 + k_endog :, 0]

    # Stage 2: 2SLS
    ztz_inv = np.linalg.inv(ztz)
    pzx = ztz_inv @ ztx
    pzy = ztz_inv @ zty
    a_2sls = ztx.T @ pzx
    rhs_2sls = ztx.T @ pzy
    a_2sls_inv = np.linalg.inv(a_2sls)
    beta_2sls = a_2sls_inv @ rhs_2sls
    b_2sls = a_2sls_inv @ pzx.T  # (K, L)

    # Stage 3: 2SLS Residuals & Variance-Covariance (IID, HC0, HC1, CRV1)
    u_2sls = y - x @ beta_2sls
    rss_2sls = float(u_2sls @ u_2sls)
    se_2sls_iid = np.sqrt((rss_2sls / n) * np.diag(a_2sls_inv))

    uz = u_2sls[:, None] * z
    s_hc = uz.T @ uz
    v_hc0 = b_2sls @ s_hc @ b_2sls.T
    se_2sls_hc0 = np.sqrt(np.diag(v_hc0))
    se_2sls_hc1 = np.sqrt((n / (n - k_dim)) * np.diag(v_hc0))

    if g_cl > 0:
        s_cl = _cluster_meat(u_2sls, z, cl, g_cl)
        v_cl_asymp = b_2sls @ s_cl @ b_2sls.T
        # Asymptotic cluster VCE (Stata ivregress 2sls default) and finite-sample CRV1 (`small`).
        se_2sls_cl_asymp = np.sqrt(np.diag(v_cl_asymp))
        se_2sls_cl_g = np.sqrt((g_cl / (g_cl - 1.0)) * np.diag(v_cl_asymp))
        se_2sls_cl_small = np.sqrt(
            (g_cl / (g_cl - 1.0)) * ((n - 1.0) / (n - k_dim)) * np.diag(v_cl_asymp)
        )
    else:
        s_cl = None
        se_2sls_cl_asymp = None
        se_2sls_cl_g = None
        se_2sls_cl_small = None

    # Stage 4: LIML & Fuller(1)
    p_dim = 1 + k_endog
    w0_w0 = gram[:p_dim, :p_dim]
    w0_xex = gram[:p_dim, 1 + k_endog : 1 + k_dim]
    xex_xex = gram[1 + k_endog : 1 + k_dim, 1 + k_endog : 1 + k_dim]
    xex_inv = np.linalg.inv(xex_xex)
    w0_z = gram[:p_dim, 1 + k_endog :]

    e0 = w0_w0 - w0_xex @ xex_inv @ w0_xex.T
    e1 = w0_w0 - w0_z @ ztz_inv @ w0_z.T

    l1 = np.linalg.cholesky(e1)
    l1_inv = np.linalg.inv(l1)
    c_mat = l1_inv @ e0 @ l1_inv.T
    c_mat = 0.5 * (c_mat + c_mat.T)
    eigvals = np.linalg.eigvalsh(c_mat)
    lambda_liml = float(eigvals[0])

    # k-class: H(k) = (1-k) X'X + k A_2sls, rhs(k) = (1-k) X'y + k rhs_2sls
    h_liml = (1.0 - lambda_liml) * xtx + lambda_liml * a_2sls
    rhs_liml = (1.0 - lambda_liml) * xty + lambda_liml * rhs_2sls
    h_liml_inv = np.linalg.inv(h_liml)
    beta_liml = h_liml_inv @ rhs_liml
    u_liml = y - x @ beta_liml
    rss_liml = float(u_liml @ u_liml)
    # Homoskedastic k-class IID variance (matches Stata `ivregress liml` default without `small`).
    se_liml_iid_hinv = np.sqrt((rss_liml / n) * np.diag(h_liml_inv))

    k_fuller = lambda_liml - 1.0 / (n - l_dim)
    h_fuller = (1.0 - k_fuller) * xtx + k_fuller * a_2sls
    rhs_fuller = (1.0 - k_fuller) * xty + k_fuller * rhs_2sls
    beta_fuller1 = np.linalg.solve(h_fuller, rhs_fuller)

    # Stage 5: Two-Step Efficient GMM & Hansen J (HC and Cluster)
    w_hc = np.linalg.inv(s_hc)
    a_gmm_hc = ztx.T @ w_hc @ ztx
    rhs_gmm_hc = ztx.T @ w_hc @ zty
    a_gmm_hc_inv = np.linalg.inv(a_gmm_hc)
    beta_gmm_hc = a_gmm_hc_inv @ rhs_gmm_hc
    se_gmm_hc = np.sqrt(np.diag(a_gmm_hc_inv))
    m_hc = zty - ztx @ beta_gmm_hc
    hansen_j_hc_s1 = float(m_hc @ w_hc @ m_hc)
    u_gmm_hc = y - x @ beta_gmm_hc
    uz_gmm = u_gmm_hc[:, None] * z
    s_hc_u2 = uz_gmm.T @ uz_gmm
    hansen_j_hc_s2 = float(m_hc @ np.linalg.inv(s_hc_u2) @ m_hc)

    if g_cl > 0:
        w_cl = np.linalg.inv(s_cl)
        a_gmm_cl = ztx.T @ w_cl @ ztx
        rhs_gmm_cl = ztx.T @ w_cl @ zty
        a_gmm_cl_inv = np.linalg.inv(a_gmm_cl)
        beta_gmm_cl = a_gmm_cl_inv @ rhs_gmm_cl
        se_gmm_cl = np.sqrt(np.diag(a_gmm_cl_inv))
        se_gmm_cl_g = np.sqrt((g_cl / (g_cl - 1.0)) * np.diag(a_gmm_cl_inv))
        m_cl = zty - ztx @ beta_gmm_cl
        hansen_j_cl_s1 = float(m_cl @ w_cl @ m_cl)
        u_gmm_cl = y - x @ beta_gmm_cl
        s_cl_u2 = _cluster_meat(u_gmm_cl, z, cl, g_cl)
        hansen_j_cl_s2 = float(m_cl @ np.linalg.inv(s_cl_u2) @ m_cl)
    else:
        beta_gmm_cl = None
        se_gmm_cl = None
        se_gmm_cl_g = None
        hansen_j_cl_s1 = None
        hansen_j_cl_s2 = None

    # Stage 6: First-Stage F (Cragg-Donald & Kleibergen-Paap) + Exact Anderson-Rubin
    e_diff = e0 - e1
    if k_endog == 1:
        f_cd = (e_diff[1, 1] / l_excl) / (e1[1, 1] / (n - l_dim))
        # First-stage OLS of x_endog on Z
        pi_full = ztz_inv @ ztx[:, 0]
        v_fs = x[:, 0] - z @ pi_full
        vz_fs = v_fs[:, None] * z
        s_fs_hc = vz_fs.T @ vz_fs
        v_pi_hc = (n / (n - l_dim)) * (ztz_inv @ s_fs_hc @ ztz_inv)
        pi_excl = pi_full[k_exog:]
        v_excl_hc = v_pi_hc[k_exog:, k_exog:]
        f_kp_hc = float((pi_excl @ np.linalg.inv(v_excl_hc) @ pi_excl) / l_excl)
        if g_cl > 0:
            s_fs_cl = _cluster_meat(v_fs, z, cl, g_cl)
            v_pi_cl = (g_cl / (g_cl - 1.0)) * ((n - 1.0) / (n - l_dim)) * (ztz_inv @ s_fs_cl @ ztz_inv)
            v_excl_cl = v_pi_cl[k_exog:, k_exog:]
            f_kp_cl = float((pi_excl @ np.linalg.inv(v_excl_cl) @ pi_excl) / l_excl)
        else:
            f_kp_cl = None

        # Homoskedastic Anderson-Rubin F at beta_0 = 0 & closed-form asymptotic chi2 95% AR set
        ar_f_iid = (e_diff[0, 0] / l_excl) / (e1[0, 0] / (n - l_dim))
        c_crit = float(stats.chi2.ppf(0.95, l_excl))
        alpha = c_crit / (n - l_dim)
        qa = e_diff[1, 1] - alpha * e1[1, 1]
        qb = -2.0 * (e_diff[0, 1] - alpha * e1[0, 1])
        qc = e_diff[0, 0] - alpha * e1[0, 0]
        if abs(qa) <= 1e-13 * (abs(qb) + abs(qc) + 1e-300):
            if abs(qb) <= 1e-13 * (abs(qc) + 1e-300):
                ar_ci = (3, -np.inf, np.inf) if qc <= 0.0 else (2, 0.0, 0.0)
            else:
                root = -qc / qb
                ar_ci = (4, -np.inf, root) if qb > 0.0 else (5, root, np.inf)
        else:
            disc = qb * qb - 4.0 * qa * qc
            if qa > 0.0:
                if disc >= 0.0:
                    sdisc = np.sqrt(disc)
                    ar_ci = (0, (-qb - sdisc) / (2.0 * qa), (-qb + sdisc) / (2.0 * qa))
                else:
                    ar_ci = (2, 0.0, 0.0)
            else:
                if disc > 0.0:
                    sdisc = np.sqrt(disc)
                    r1, r2 = (-qb + sdisc) / (2.0 * qa), (-qb - sdisc) / (2.0 * qa)
                    ar_ci = (1, min(r1, r2), max(r1, r2))
                else:
                    ar_ci = (3, -np.inf, np.inf)

        # Robust / Cluster-Robust AR Wald F at H0: beta = 0
        gamma_full = ztz_inv @ zty
        v_rf = y - z @ gamma_full
        vz_rf = v_rf[:, None] * z
        s_rf_hc = vz_rf.T @ vz_rf
        v_gam_hc = (n / (n - l_dim)) * (ztz_inv @ s_rf_hc @ ztz_inv)
        gam_excl = gamma_full[k_exog:]
        ar_f_hc = float((gam_excl @ np.linalg.inv(v_gam_hc[k_exog:, k_exog:]) @ gam_excl) / l_excl)
        if g_cl > 0:
            s_rf_cl = _cluster_meat(v_rf, z, cl, g_cl)
            v_gam_cl = (g_cl / (g_cl - 1.0)) * ((n - 1.0) / (n - l_dim)) * (ztz_inv @ s_rf_cl @ ztz_inv)
            ar_f_cl = float((gam_excl @ np.linalg.inv(v_gam_cl[k_exog:, k_exog:]) @ gam_excl) / l_excl)
        else:
            ar_f_cl = None
    else:
        # Multi-endogenous Cragg-Donald minimum eigenvalue F statistic
        e1_xx = e1[1:, 1:]
        ed_xx = e_diff[1:, 1:]
        l1x = np.linalg.cholesky(e1_xx)
        l1x_inv = np.linalg.inv(l1x)
        g_cd = l1x_inv @ ed_xx @ l1x_inv.T
        g_cd = 0.5 * (g_cd + g_cd.T)
        f_cd = float(((n - l_dim) / l_excl) * np.linalg.eigvalsh(g_cd)[0])
        f_kp_hc = None
        f_kp_cl = None
        ar_f_iid = (e_diff[0, 0] / l_excl) / (e1[0, 0] / (n - l_dim))
        ar_ci = None
        ar_f_hc = None
        ar_f_cl = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "beta_2sls": beta_2sls,
        "se_2sls_iid": se_2sls_iid,
        "se_2sls_hc0": se_2sls_hc0,
        "se_2sls_hc1": se_2sls_hc1,
        "se_2sls_cl_asymp": se_2sls_cl_asymp,
        "se_2sls_cl_g": se_2sls_cl_g,
        "se_2sls_cl_small": se_2sls_cl_small,
        "lambda_liml": lambda_liml,
        "beta_liml": beta_liml,
        "se_liml_iid_hinv": se_liml_iid_hinv,
        "beta_fuller1": beta_fuller1,
        "beta_gmm_hc": beta_gmm_hc,
        "se_gmm_hc": se_gmm_hc,
        "hansen_j_hc_s1": hansen_j_hc_s1,
        "hansen_j_hc_s2": hansen_j_hc_s2,
        "beta_gmm_cl": beta_gmm_cl,
        "se_gmm_cl": se_gmm_cl,
        "se_gmm_cl_g": se_gmm_cl_g,
        "hansen_j_cl_s1": hansen_j_cl_s1,
        "hansen_j_cl_s2": hansen_j_cl_s2,
        "f_cd": f_cd,
        "f_kp_hc": f_kp_hc,
        "f_kp_cl": f_kp_cl,
        "ar_f_iid": ar_f_iid,
        "ar_ci": ar_ci,
        "ar_f_hc": ar_f_hc,
        "ar_f_cl": ar_f_cl,
        "compute_ms": elapsed_ms,
    }


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent.parent
    for name in ("card_1995.bin", "card_1995_2endog.bin", "ak91_1980.bin"):
        p = root / "data" / name
        if not p.is_file():
            continue
        d = load_c2siv001(p)
        r = solve_ivreg2_numpy(d)
        print(f"=== {name} ({r['compute_ms']:.2f} ms) ===")
        print(f"  BETA_2SLS[0]    = {r['beta_2sls'][0]:.17g}")
        print(f"  SE_2SLS_IID[0]  = {r['se_2sls_iid'][0]:.17g}")
        print(f"  SE_2SLS_HC0[0]  = {r['se_2sls_hc0'][0]:.17g}")
        print(f"  SE_2SLS_HC1[0]  = {r['se_2sls_hc1'][0]:.17g}")
        if r["se_2sls_cl_asymp"] is not None:
            print(f"  SE_CL_ASYMP[0]  = {r['se_2sls_cl_asymp'][0]:.17g}")
            print(f"  SE_CL_G[0]      = {r['se_2sls_cl_g'][0]:.17g}")
            print(f"  SE_CL_SMALL[0]  = {r['se_2sls_cl_small'][0]:.17g}")
        print(f"  LAMBDA_LIML     = {r['lambda_liml']:.17g}")
        print(f"  BETA_LIML[0]    = {r['beta_liml'][0]:.17g}")
        print(f"  SE_LIML_HINV[0] = {r['se_liml_iid_hinv'][0]:.17g}")
        print(f"  BETA_FULLER1[0] = {r['beta_fuller1'][0]:.17g}")
        print(f"  BETA_GMM_HC[0]  = {r['beta_gmm_hc'][0]:.17g}")
        print(f"  SE_GMM_HC[0]    = {r['se_gmm_hc'][0]:.17g}")
        print(f"  HANSEN_J_HC_S1  = {r['hansen_j_hc_s1']:.17g}")
        print(f"  HANSEN_J_HC_S2  = {r['hansen_j_hc_s2']:.17g}")
        if r["beta_gmm_cl"] is not None:
            print(f"  BETA_GMM_CL[0]  = {r['beta_gmm_cl'][0]:.17g}")
            print(f"  SE_GMM_CL[0]    = {r['se_gmm_cl'][0]:.17g}")
            print(f"  SE_GMM_CL_G[0]  = {r['se_gmm_cl_g'][0]:.17g}")
            print(f"  HANSEN_J_CL_S1  = {r['hansen_j_cl_s1']:.17g}")
            print(f"  HANSEN_J_CL_S2  = {r['hansen_j_cl_s2']:.17g}")
        print(f"  F_CD            = {r['f_cd']:.17g}")
        if r["f_kp_hc"] is not None:
            print(f"  F_KP_HC         = {r['f_kp_hc']:.17g}")
        if r["f_kp_cl"] is not None:
            print(f"  F_KP_CL         = {r['f_kp_cl']:.17g}")
        print(f"  AR_F_IID        = {r['ar_f_iid']:.17g}")
        if r["ar_ci"] is not None:
            print(f"  AR_CI_95        = {r['ar_ci']}")
        if r["ar_f_hc"] is not None:
            print(f"  AR_F_HC         = {r['ar_f_hc']:.17g}")
        if r["ar_f_cl"] is not None:
            print(f"  AR_F_CL         = {r['ar_f_cl']:.17g}")
