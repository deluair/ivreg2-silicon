"""Parity Class A tests: Raw ARM64+NEON vs Matched C -O3 vs StataNow 19.5 SE ivregress oracle."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_ivreg2"
C_BIN = REPO_ROOT / "build" / "c_ivreg2"

# Exact 17-digit oracle constants captured from StataNow 19.5 SE `ivregress`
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


def test_card1_parity_vs_c_and_stata() -> None:
    data = REPO_ROOT / "data" / "card_1995.bin"
    si = run_binary(SILICON_BIN, data)
    cc = run_binary(C_BIN, data)
    assert_all_close(si, cc, 1e-10, "Card1 silicon vs C")
    assert_all_close(si, STATA_CARD1, 1e-9, "Card1 silicon vs StataNow 19.5 SE")
    # Exact Anderson-Rubin 95% confidence set must be bounded and contain 2SLS & LIML
    assert si["AR_CI_TYPE"] == 0.0
    assert si["AR_CI_LO"] < si["BETA_2SLS_0"] < si["BETA_LIML_0"] < si["AR_CI_HI"]


def test_card2_multi_endog_jacobi_and_crv1_parity() -> None:
    data = REPO_ROOT / "data" / "card_1995_2endog.bin"
    si = run_binary(SILICON_BIN, data)
    cc = run_binary(C_BIN, data)
    assert_all_close(si, cc, 1e-10, "Card2 silicon vs C")
    assert_all_close(si, STATA_CARD2, 1e-9, "Card2 silicon vs StataNow 19.5 SE")


def test_ak91_many_weak_iv_parity() -> None:
    data = REPO_ROOT / "data" / "ak91_1980.bin"
    if not data.is_file():
        pytest.skip("data/ak91_1980.bin not built locally (run scripts/build_data.py)")
    si = run_binary(SILICON_BIN, data)
    cc = run_binary(C_BIN, data)
    assert_all_close(si, cc, 1e-8, "AK91 silicon vs C (all outputs, Parity Class A)")
    for key in (
        "BETA_2SLS_0",
        "SE_2SLS_IID_0",
        "SE_2SLS_HC1_0",
        "SE_2SLS_CL_0",
        "LAMBDA_LIML",
        "BETA_LIML_0",
        "HANSEN_J_HC",
        "HANSEN_J_CL",
        "FIRST_STAGE_F",
        "KP_F_HC",
        "KP_F_CL",
    ):
        assert rel_err(si[key], cc[key]) < 1e-10, f"AK91 headline {key} vs C >= 1e-10"
    assert_all_close(si, STATA_AK91, 5e-9, "AK91 silicon vs StataNow 19.5 SE")
    # Weak-IV Anderson-Rubin 95% CI must be strictly wider than naive 2SLS Wald CI
    wald_width = 2.0 * 1.959963984540054 * si["SE_2SLS_IID_0"]
    ar_width = si["AR_CI_HI"] - si["AR_CI_LO"]
    assert si["AR_CI_TYPE"] == 0.0
    assert ar_width > 2.0 * wald_width


def test_cli_error_codes(tmp_path: pathlib.Path) -> None:
    # Missing argv[1] -> exit 1
    p1 = subprocess.run([str(SILICON_BIN)], capture_output=True)
    assert p1.returncode == 1
    # Nonexistent file -> exit 2
    p2 = subprocess.run([str(SILICON_BIN), str(tmp_path / "missing.bin")], capture_output=True)
    assert p2.returncode == 2
    # Bad magic -> exit 4
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"NOTVALID" + b"\x00" * 128)
    p3 = subprocess.run([str(SILICON_BIN), str(bad)], capture_output=True)
    assert p3.returncode == 4
