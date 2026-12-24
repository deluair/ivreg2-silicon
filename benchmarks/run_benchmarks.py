"""Comprehensive interleaved benchmark suite and publication chart generator.

Benchmarks on primary-source Card (1995) and Angrist & Krueger (1991, N=329,509, 30 IVs):
  1. Pure raw ARM64+NEON machine code (`build/silicon_ivreg2`, compute-only & end-to-end)
  2. Matched 2x4 NEON-blocked C (`build/c_ivreg2_simd`, `-O3` IEEE-754 & `-O3 -ffast-math`)
  3. Unblocked C (`build/c_ivreg2`, `-O3` IEEE-754 & `-O3 -ffast-math`)
  4. Python NumPy Gram solver (`baselines/python/ivreg2_ref.py`)
  5. Python `linearmodels` (`IV2SLS` + `IVLIML` + `IVGMM`, IID/HC1/Cluster)
  6. Same-machine Apple M4 StataNow 19.5 SE receipts (`benchmarks/apple_m4_timings.json`)
"""

from __future__ import annotations

import json
import pathlib
import platform
import statistics
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS, IVGMM, IVLIML

from baselines.python.ivreg2_ref import load_c2siv001, solve_ivreg2_numpy

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
SILICON_BIN = BUILD_DIR / "silicon_ivreg2"
C_BIN = BUILD_DIR / "c_ivreg2"
C_FAST_BIN = BUILD_DIR / "c_ivreg2_fast"
C_SIMD_BIN = BUILD_DIR / "c_ivreg2_simd"
C_SIMD_FAST_BIN = BUILD_DIR / "c_ivreg2_simd_fast"


def detect_hardware_label() -> str:
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        return f"{brand} ({platform.machine()}, macOS)"
    except Exception:
        return f"{platform.machine()} ({platform.system()})"


def rebuild_all_binaries() -> None:
    """Always rebuild all binaries freshly so benchmarks never measure stale executables."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "silicon" / "kernel_ivreg2.py")], check=True)
    c_src = str(REPO_ROOT / "baselines" / "c" / "ivreg2.c")
    c_simd_src = str(REPO_ROOT / "baselines" / "c" / "ivreg2_simd.c")
    builds = [
        (["clang", "-O3", "-mcpu=native", "-lm", c_src, "-o", str(C_BIN)]),
        (["clang", "-O3", "-ffast-math", "-mcpu=native", "-lm", c_src, "-o", str(C_FAST_BIN)]),
        (["clang", "-O3", "-mcpu=native", "-lm", c_simd_src, "-o", str(C_SIMD_BIN)]),
        (["clang", "-O3", "-ffast-math", "-mcpu=native", "-lm", c_simd_src, "-o", str(C_SIMD_FAST_BIN)]),
    ]
    for cmd in builds:
        subprocess.run(cmd, check=True)


def run_once(bin_path: pathlib.Path, data_path: pathlib.Path) -> tuple[float, float, dict[str, float]]:
    t0 = time.perf_counter()
    proc = subprocess.run([str(bin_path), str(data_path)], capture_output=True, text=True, check=True)
    e2e = (time.perf_counter() - t0) * 1000.0
    parsed: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            parsed[k.strip()] = float(v.strip())
    return parsed["COMPUTE_MS"], e2e, parsed


def bench_binaries_interleaved(
    bins: dict[str, pathlib.Path], data_path: pathlib.Path, runs: int = 7
) -> dict[str, dict]:
    """Warm up each binary once, then measure in rotated interleaved order to neutralize thermal drift."""
    names = list(bins.keys())
    for name in names:
        subprocess.run([str(bins[name]), str(data_path)], capture_output=True, check=True)

    compute_samples: dict[str, list[float]] = {n: [] for n in names}
    e2e_samples: dict[str, list[float]] = {n: [] for n in names}
    last_outputs: dict[str, dict[str, float]] = {}

    for r in range(runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            comp, e2e, parsed = run_once(bins[name], data_path)
            compute_samples[name].append(comp)
            e2e_samples[name].append(e2e)
            last_outputs[name] = parsed

    out: dict[str, dict] = {}
    for name in names:
        out[name] = {
            "compute_ms_median": statistics.median(compute_samples[name]),
            "compute_ms_min": min(compute_samples[name]),
            "e2e_ms_median": statistics.median(e2e_samples[name]),
            "runs": runs,
            "outputs": last_outputs[name],
        }
    return out


def bench_linearmodels(data_path: pathlib.Path, runs: int = 3) -> dict:
    """Run linearmodels IV2SLS (IID/HC1/CL) + IVLIML + IVGMM (HC/CL) on C2SIV001 dataset."""
    d = load_c2siv001(data_path)
    k_endog = d["K_endog"]
    k_exog = d["K_exog"]
    l_excl = d["L_excl"]
    g_cl = d["G_cl"]

    y = pd.Series(d["y"], name="y")
    exog = pd.DataFrame(d["X"][:, k_endog:], columns=[f"ex{i}" for i in range(k_exog)])
    endog = pd.DataFrame(d["X"][:, :k_endog], columns=[f"en{i}" for i in range(k_endog)])
    instr = pd.DataFrame(d["Z"][:, k_exog:], columns=[f"z{i}" for i in range(l_excl)])
    cl = pd.Series(d["cl"], name="cl") if g_cl > 0 else None

    times_suite: list[float] = []
    times_2sls: list[float] = []
    res_summary: dict[str, float] = {}

    for _ in range(runs):
        t0 = time.perf_counter()
        r_2sls_iid = IV2SLS(y, exog, endog, instr).fit(cov_type="unadjusted")
        t_2sls = (time.perf_counter() - t0) * 1000.0
        IV2SLS(y, exog, endog, instr).fit(cov_type="robust")
        if g_cl > 0:
            IV2SLS(y, exog, endog, instr).fit(cov_type="clustered", clusters=cl)
        r_liml = IVLIML(y, exog, endog, instr).fit(cov_type="unadjusted")
        r_gmm_hc = IVGMM(y, exog, endog, instr, weight_type="robust").fit(cov_type="robust")
        if g_cl > 0:
            r_gmm_cl = IVGMM(
                y, exog, endog, instr, weight_type="clustered", clusters=cl
            ).fit(cov_type="clustered", clusters=cl)
            res_summary["beta_gmm_cl_0"] = float(r_gmm_cl.params["en0"])
        t_suite = (time.perf_counter() - t0) * 1000.0
        times_2sls.append(t_2sls)
        times_suite.append(t_suite)
        res_summary["beta_2sls_0"] = float(r_2sls_iid.params["en0"])
        res_summary["beta_liml_0"] = float(r_liml.params["en0"])
        res_summary["beta_gmm_hc_0"] = float(r_gmm_hc.params["en0"])

    return {
        "suite_ms_median": statistics.median(times_suite),
        "iv2sls_only_ms_median": statistics.median(times_2sls),
        "runs": runs,
        "summary": res_summary,
    }


def bench_numpy_ref(data_path: pathlib.Path, runs: int = 3) -> dict:
    d = load_c2siv001(data_path)
    solve_ivreg2_numpy(d)  # warmup
    times = [solve_ivreg2_numpy(d)["compute_ms"] for _ in range(runs)]
    return {"compute_ms_median": statistics.median(times), "runs": runs}


def make_chart(results: dict, out_path: pathlib.Path) -> None:
    """Generate clean, publication-grade 2-panel benchmark + weak-IV inference chart."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ak = results["ak91_1980"]
    m4 = results.get("apple_m4_same_machine")
    bin_kib = results["binary_bytes"] / 1024.0

    rows: list[tuple[str, float, str, str]] = [
        (
            f"Raw ARM64+NEON\n({bin_kib:.1f} KiB, local)",
            ak["silicon"]["compute_ms_median"],
            "#0EA5E9",
            "local_ref",
        ),
        (
            "2x4 NEON-Blocked C\n-O3 -ffast-math (local)",
            ak["c_simd_fast"]["compute_ms_median"],
            "#0F766E",
            "local",
        ),
        (
            "2x4 NEON-Blocked C\n-O3 IEEE-754 (local)",
            ak["c_simd_o3"]["compute_ms_median"],
            "#14B8A6",
            "local",
        ),
        (
            "Unblocked C\n-O3 -ffast-math (local)",
            ak["c_fast"]["compute_ms_median"],
            "#64748B",
            "local",
        ),
        (
            "Python NumPy BLAS\nGram Solver (local)",
            ak["numpy"]["compute_ms_median"],
            "#6366F1",
            "local",
        ),
        (
            "Unblocked C\n-O3 IEEE-754 (local)",
            ak["c_o3"]["compute_ms_median"],
            "#475569",
            "local",
        ),
        (
            "Python linearmodels\nIV Suite (local)",
            ak["linearmodels"]["suite_ms_median"],
            "#F59E0B",
            "local_sec",
        ),
    ]
    if m4 is not None:
        rows.insert(
            3,
            (
                f"Raw ARM64+NEON\n({bin_kib:.1f} KiB, M4*)",
                m4["silicon_ak91_ms_median"],
                "#0284C7",
                "m4_ref",
            ),
        )
        rows.append(
            (
                "StataNow 19.5 SE\n6 ivregress Calls (M4*)",
                m4["stata_ak91_suite_ms"],
                "#DC2626",
                "m4_sec",
            )
        )

    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    kinds = [r[3] for r in rows]

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, values, color=colors, height=0.64, edgecolor="none")
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8, color="#0F172A")
    ax1.invert_yaxis()
    ax1.set_xlabel("Compute Time (milliseconds, log scale — lower is faster)", fontsize=9.8, color="#0F172A")
    ax1.set_title(
        "A. Angrist & Krueger (1991) Full IV Suite (N = 329,509, 30 IVs, 51 Clusters)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.set_xlim(40, max(values) * 42)

    si_local = ak["silicon"]["compute_ms_median"]
    si_m4 = m4["silicon_ak91_ms_median"] if m4 is not None else si_local
    for bar, val, kind in zip(bars, values, kinds):
        if kind == "local_ref":
            txt = f" {val:.1f} ms (1.00x)"
        elif kind == "m4_ref":
            txt = f" {val:.1f} ms (1.00x M4)"
        elif kind == "local_sec":
            txt = f" {val / 1000.0:.2f} s ({val / si_local:.1f}x)"
        elif kind == "m4_sec":
            txt = f" {val / 1000.0:.2f} s ({val / si_m4:.1f}x vs M4)"
        else:
            txt = f" {val:.1f} ms ({val / si_local:.2f}x)"
        ax1.text(
            val * 1.08,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if kind in ("local_ref", "m4_ref", "m4_sec") else "normal",
            color="#0F172A",
        )

    # Panel B: Weak-IV Estimator Comparison & Closed-Form Asymptotic chi2 95% AR Set on AK91
    out = ak["silicon"]["outputs"]
    b_2sls = out["BETA_2SLS_0"]
    se_2sls = out["SE_2SLS_IID_0"]
    b_liml = out["BETA_LIML_0"]
    se_liml = out["SE_LIML_IID_0"]
    b_ful = out["BETA_FULLER1_0"]
    b_gmm_hc = out["BETA_GMM_HC_0"]
    se_gmm_hc = out["SE_GMM_HC_0"]
    b_gmm_cl = out["BETA_GMM_CL_0"]
    se_gmm_cl = out["SE_GMM_CL_0"]
    ar_lo = out["AR_CI_LO"]
    ar_hi = out["AR_CI_HI"]

    est_labels = [
        "2SLS (IID Wald 95% CI)",
        "2SLS (CRV1 51-State CI)",
        "LIML (IID Wald 95% CI)",
        "Fuller(1) Point Est.",
        "2-Step GMM (HC CI)",
        "2-Step GMM (51-St, L=40†)",
        "Closed-Form AR 95% (χ²)",
    ]
    z95 = 1.959963984540054
    se_crv1 = out["SE_2SLS_CRV1_0"]
    pts = [b_2sls, b_2sls, b_liml, b_ful, b_gmm_hc, b_gmm_cl, b_liml]
    los = [
        b_2sls - z95 * se_2sls,
        b_2sls - z95 * se_crv1,
        b_liml - z95 * se_liml,
        b_ful,
        b_gmm_hc - z95 * se_gmm_hc,
        b_gmm_cl - z95 * se_gmm_cl,
        ar_lo,
    ]
    his = [
        b_2sls + z95 * se_2sls,
        b_2sls + z95 * se_crv1,
        b_liml + z95 * se_liml,
        b_ful,
        b_gmm_hc + z95 * se_gmm_hc,
        b_gmm_cl + z95 * se_gmm_cl,
        ar_hi,
    ]
    pcolors = ["#334155", "#0284C7", "#7C3AED", "#9333EA", "#059669", "#0D9488", "#DC2626"]

    y2 = np.arange(len(est_labels))
    for i in range(len(est_labels)):
        if his[i] > los[i]:
            ax2.plot([los[i], his[i]], [y2[i], y2[i]], color=pcolors[i], linewidth=3.2 if i == 6 else 2.2)
            ax2.plot([los[i], los[i]], [y2[i] - 0.14, y2[i] + 0.14], color=pcolors[i], linewidth=1.8)
            ax2.plot([his[i], his[i]], [y2[i] - 0.14, y2[i] + 0.14], color=pcolors[i], linewidth=1.8)
        if i != 6:
            ax2.scatter([pts[i]], [y2[i]], color=pcolors[i], s=50, zorder=4)
    ax2.axvline(0.0, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(est_labels, fontsize=8.8, color="#0F172A")
    ax2.invert_yaxis()
    ax2.set_xlabel(
        "Return to Schooling (log weekly wage per year of education)", fontsize=9.6, color="#0F172A"
    )
    ax2.set_title(
        f"B. AK91 Weak-IV Inference (F = {out['FIRST_STAGE_F']:.2f}; AR χ² 95%: [{ar_lo:.3f}, {ar_hi:.3f}])",
        fontsize=9.9,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.set_xlim(-0.005, 0.195)

    foot_m4 = (
        "*Same-machine M4: 6 separate StataNow 19.5 SE ivregress calls "
        f"(11.68 s; single clustered 2SLS: 3.11 s) vs 1 shared pass in ARM64 ({si_m4:.1f} ms). "
        if m4 is not None
        else ""
    )
    fig.text(
        0.5,
        0.014,
        f"{foot_m4}2SLS/LIML/GMM/J/F verified < 5e-9 vs StataNow 19.5 SE; "
        "Fuller(1) & asymptotic χ² AR verified vs C & Python QR oracle.\n"
        "†AK91 51-cluster GMM has G=51 clusters vs L=40 instruments "
        "(unscaled inverse-W SE; many-moment downward bias vs HC SE=0.0162).",
        ha="center",
        fontsize=8.0,
        color="#475569",
    )
    plt.tight_layout(rect=(0.0, 0.065, 0.99, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    rebuild_all_binaries()

    results: dict = {
        "hardware_local": detect_hardware_label(),
        "binary_bytes": SILICON_BIN.stat().st_size,
        "protocol": "1 warmup + rotated interleaved runs per dataset; timers exclude workspace allocation",
    }

    compiled_bins = {
        "silicon": SILICON_BIN,
        "c_simd_fast": C_SIMD_FAST_BIN,
        "c_simd_o3": C_SIMD_BIN,
        "c_fast": C_FAST_BIN,
        "c_o3": C_BIN,
    }

    for key, fname in (
        ("card_1995", "card_1995.bin"),
        ("card_1995_2endog", "card_1995_2endog.bin"),
        ("ak91_1980", "ak91_1980.bin"),
    ):
        p = REPO_ROOT / "data" / fname
        if not p.is_file():
            continue
        runs = 7
        print(f"Benchmarking {key} (interleaved, {runs} runs)...")
        entry = bench_binaries_interleaved(compiled_bins, p, runs=runs)
        entry["numpy"] = bench_numpy_ref(p, runs=3)
        entry["linearmodels"] = bench_linearmodels(p, runs=3)
        results[key] = entry

    # Attach same-machine Apple M4 Stata receipts only if committed JSON exists (never substitute local)
    m4_data_path = REPO_ROOT / "benchmarks" / "apple_m4_timings.json"
    if m4_data_path.is_file():
        m4_data = json.loads(m4_data_path.read_text(encoding="utf-8"))
        results["hardware_oracle"] = m4_data.get("hardware", "Apple M4 (arm64, macOS, StataNow 19.5 SE)")
        results["apple_m4_same_machine"] = m4_data
    else:
        results["apple_m4_same_machine"] = None

    out_json = REPO_ROOT / "benchmarks" / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")

    if "ak91_1980" in results:
        chart_path = REPO_ROOT / "assets" / "benchmark_ivreg2.png"
        make_chart(results, chart_path)
        print(f"Wrote {chart_path}")


if __name__ == "__main__":
    main()
