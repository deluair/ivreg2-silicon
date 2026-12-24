"""Download and pack primary-source public IV econometrics datasets into C2SIV001 binaries.

Primary sources (zero synthetic/mock data; SHA-256 verified against pinned digests):
  1. Card (1995) College Proximity (N = 3,010 NLS Young Men):
     http://fmwww.bc.edu/ec-p/data/wooldridge/card.dta
     - data/card_1995.bin:        lwage ~ (educ = nearc4 nearc2) + exper + expersq + black + south + smsa
     - data/card_1995_2endog.bin: lwage ~ (educ smsa = nearc4 nearc2 smsa66 south66)
                                  + exper + expersq + black + south, 18 reg66 x smsa66 clusters
  2. Angrist & Krueger (1991) 1980 US Census 5% PUMS men born 1930-1939 (N = 329,509):
     https://economics.mit.edu/sites/default/files/inline-files/QOB.rar
     - data/ak91_1980.bin:        lwklywge ~ (educ = 30 QOB x YOB dummies) + 9 YOB dummies + const
                                  clustered by state of birth (51 clusters)

By default, verifies every downloaded source file and built .bin fixture against the pinned
SHA-256 hashes in data/manifest.json without mutating data/manifest.json. Pass
`--update-manifest` only when intentionally updating pinned receipts.

Binary layout (C2SIV001, little-endian):
  Header (64 bytes, 8 x uint64):
    [0] magic     = b"C2SIV001"
    [1] N         = number of observations
    [2] K_endog   = number of endogenous regressors
    [3] K_exog    = number of included exogenous regressors (intercept last)
    [4] L_excl    = number of excluded instruments
    [5] G_cl      = number of clusters (0 if unclustered)
    [6] N_stride  = (N + 3) & ~3 (padded multiple of 4 doubles for 4-way NEON)
    [7] flags     = 0
  Columns (M_cols = 1 + K_endog + K_exog + L_excl contiguous FP64 columns, each N_stride doubles):
    col 0                                   : y
    cols 1 .. K_endog                       : X_endog
    cols 1+K_endog .. K_endog+K_exog        : X_exog (intercept last)
    cols 1+K_endog+K_exog .. M_cols-1       : Z_excl
    Trailing padding slots [N .. N_stride-1] are strictly 0.0.
  Cluster IDs (only if G_cl > 0):
    N uint32 values in [0, G_cl - 1] (padded to 16-byte boundary with zeros).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import urllib.request

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

CARD_URL = "http://fmwww.bc.edu/ec-p/data/wooldridge/card.dta"
CARD_SHA256 = "95c2aa050a6f37324eebd424e97b9566d16c31a4b449fbd8d9a486ab4ae3f048"
AK91_URL = "https://economics.mit.edu/sites/default/files/inline-files/QOB.rar"
AK91_SHA256 = "f9f0cd1603c1490325e2a8fc8556dfd26a72bce2df5ae4ea6b535c93ed92dff3"
MAGIC = b"C2SIV001"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_download(url: str, dst: pathlib.Path, expected_sha256: str) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.is_file() and dst.stat().st_size > 0):
        req = urllib.request.Request(url, headers={"User-Agent": "ivreg2-silicon/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as out:
            shutil.copyfileobj(resp, out)
    actual = sha256_file(dst)
    if actual != expected_sha256:
        raise ValueError(
            f"Source SHA-256 mismatch for {dst}: got {actual}, expected pinned {expected_sha256}"
        )
    return dst


def pack_c2siv001(
    out_path: pathlib.Path,
    y: np.ndarray,
    x_endog: np.ndarray,
    x_exog: np.ndarray,
    z_excl: np.ndarray,
    cluster_ids: np.ndarray | None = None,
) -> dict:
    """Pack FP64 arrays into C2SIV001 binary format with 4-double NEON-aligned stride."""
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
    k_endog = x_endog.shape[1]
    k_exog = x_exog.shape[1]
    l_excl = z_excl.shape[1]
    n_stride = (n + 3) & ~3

    assert x_endog.shape[0] == n
    assert x_exog.shape[0] == n
    assert z_excl.shape[0] == n

    if cluster_ids is not None:
        cl_raw = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
        assert cl_raw.shape[0] == n
        _, cl_codes = np.unique(cl_raw, return_inverse=True)
        cl_u32 = cl_codes.astype("<u4")
        g_cl = int(cl_u32.max()) + 1
    else:
        cl_u32 = None
        g_cl = 0

    m_cols = 1 + k_endog + k_exog + l_excl
    mat = np.zeros((m_cols, n_stride), dtype="<f8")
    mat[0, :n] = y
    mat[1 : 1 + k_endog, :n] = x_endog.T
    mat[1 + k_endog : 1 + k_endog + k_exog, :n] = x_exog.T
    mat[1 + k_endog + k_exog :, :n] = z_excl.T

    header = struct.pack(
        "<8sQQQQQQQ",
        MAGIC,
        n,
        k_endog,
        k_exog,
        l_excl,
        g_cl,
        n_stride,
        0,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(mat.tobytes(order="C"))
        if cl_u32 is not None:
            f.write(cl_u32.tobytes())
            rem = (n * 4) % 16
            if rem != 0:
                f.write(b"\x00" * (16 - rem))

    return {
        "file": str(out_path.relative_to(REPO_ROOT)),
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "N": n,
        "N_stride": n_stride,
        "K_endog": k_endog,
        "K_exog": k_exog,
        "L_excl": l_excl,
        "G_cl": g_cl,
    }


def build_all(update_manifest: bool = False) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    card_dta = ensure_download(CARD_URL, RAW_DIR / "card.dta", CARD_SHA256)
    qob_rar = ensure_download(AK91_URL, RAW_DIR / "QOB.rar", AK91_SHA256)

    qob_txt = RAW_DIR / "QOB"
    if not qob_txt.is_file():
        subprocess.run(["bsdtar", "-xf", str(qob_rar), "-C", str(RAW_DIR)], check=True)

    # 1. Card (1995) classic 1-endog spec
    card_df = pd.read_stata(card_dta)
    y_card = card_df["lwage"].to_numpy(dtype=np.float64)
    x_endog_card = card_df[["educ"]].to_numpy(dtype=np.float64)
    x_exog_card = np.column_stack(
        [
            card_df["exper"].to_numpy(dtype=np.float64),
            card_df["expersq"].to_numpy(dtype=np.float64),
            card_df["black"].to_numpy(dtype=np.float64),
            card_df["south"].to_numpy(dtype=np.float64),
            card_df["smsa"].to_numpy(dtype=np.float64),
            np.ones(len(card_df), dtype=np.float64),
        ]
    )
    z_excl_card = card_df[["nearc4", "nearc2"]].to_numpy(dtype=np.float64)

    card_meta = pack_c2siv001(
        DATA_DIR / "card_1995.bin",
        y_card,
        x_endog_card,
        x_exog_card,
        z_excl_card,
        cluster_ids=None,
    )
    card_meta["description"] = (
        "Card (1995) College Proximity (N=3,010 NLS Young Men): "
        "lwage ~ (educ = nearc4 nearc2) + exper + expersq + black + south + smsa"
    )
    card_meta["source_url"] = CARD_URL
    card_meta["source_sha256"] = sha256_file(card_dta)
    card_meta["committed_in_git"] = True

    # 2. Card (1995) 2-endog clustered spec (tests multi-endogenous Jacobi LIML + CRV1 clustering)
    reg_cols = [f"reg66{i}" for i in range(1, 10)]
    reg66_id = np.argmax(card_df[reg_cols].to_numpy(dtype=np.int64), axis=1)
    cl_card = reg66_id * 2 + card_df["smsa66"].to_numpy(dtype=np.int64)
    x_endog_2 = card_df[["educ", "smsa"]].to_numpy(dtype=np.float64)
    x_exog_2 = np.column_stack(
        [
            card_df["exper"].to_numpy(dtype=np.float64),
            card_df["expersq"].to_numpy(dtype=np.float64),
            card_df["black"].to_numpy(dtype=np.float64),
            card_df["south"].to_numpy(dtype=np.float64),
            np.ones(len(card_df), dtype=np.float64),
        ]
    )
    z_excl_2 = card_df[["nearc4", "nearc2", "smsa66", "south66"]].to_numpy(dtype=np.float64)
    card2_meta = pack_c2siv001(
        DATA_DIR / "card_1995_2endog.bin",
        y_card,
        x_endog_2,
        x_exog_2,
        z_excl_2,
        cluster_ids=cl_card,
    )
    card2_meta["description"] = (
        "Card (1995) 2-Endogenous Clustered Spec (N=3,010, G=18 reg66 x smsa66 clusters): "
        "lwage ~ (educ smsa = nearc4 nearc2 smsa66 south66) + exper + expersq + black + south"
    )
    card2_meta["source_url"] = CARD_URL
    card2_meta["source_sha256"] = sha256_file(card_dta)
    card2_meta["committed_in_git"] = True

    # 3. Angrist & Krueger (1991) 1980 US Census men born 1930-1939 (N=329,509, 30 QOB x YOB IVs)
    qob_df = pd.read_csv(qob_txt, sep=r"\s+", header=None, usecols=[3, 8, 16, 17, 26])
    qob_df.columns = ["educ", "lwklywge", "sob", "qob", "yob"]
    ak = qob_df[(qob_df["yob"] >= 30) & (qob_df["yob"] <= 39)].reset_index(drop=True)
    assert len(ak) == 329509, f"Expected 329,509 AK91 rows, got {len(ak)}"

    y_ak = ak["lwklywge"].to_numpy(dtype=np.float64)
    x_endog_ak = ak[["educ"]].to_numpy(dtype=np.float64)
    yob_vals = ak["yob"].to_numpy(dtype=np.int64)
    qob_vals = ak["qob"].to_numpy(dtype=np.int64)
    sob_vals = ak["sob"].to_numpy(dtype=np.int64)

    # Included exogenous: 9 YOB dummies (1931..1939; 1930 omitted) + intercept
    exog_cols = [(yob_vals == yr).astype(np.float64) for yr in range(31, 40)]
    exog_cols.append(np.ones(len(ak), dtype=np.float64))
    x_exog_ak = np.column_stack(exog_cols)

    # Excluded instruments: 30 QOB x YOB dummies (qob in {1,2,3} x yob in {30..39}; qob=4 omitted)
    z_cols = [
        ((qob_vals == q) & (yob_vals == yr)).astype(np.float64)
        for yr in range(30, 40)
        for q in (1, 2, 3)
    ]
    z_excl_ak = np.column_stack(z_cols)

    ak_meta = pack_c2siv001(
        DATA_DIR / "ak91_1980.bin",
        y_ak,
        x_endog_ak,
        x_exog_ak,
        z_excl_ak,
        cluster_ids=sob_vals,
    )
    ak_meta["description"] = (
        "Angrist & Krueger (1991) 1980 US Census 5% PUMS men born 1930-1939 (N=329,509, "
        "30 QOB x YOB excluded instruments, 9 YOB controls, 51 state-of-birth clusters)"
    )
    ak_meta["source_url"] = AK91_URL
    ak_meta["source_sha256"] = sha256_file(qob_rar)
    ak_meta["committed_in_git"] = False

    # Also save compact Stata .dta extracts in data/raw/ for reproducible StataNow 19.5 SE oracle verification
    card_cols = [
        "lwage",
        "educ",
        "exper",
        "expersq",
        "black",
        "south",
        "smsa",
        "nearc4",
        "nearc2",
        "smsa66",
        "south66",
    ]
    card_out = card_df[card_cols].copy()
    card_out["cl_reg_smsa"] = cl_card.astype(np.int32)
    card_out.to_stata(RAW_DIR / "card_oracle.dta", write_index=False, version=118)

    ak_out = pd.DataFrame(
        {
            "lwklywge": y_ak,
            "educ": ak["educ"].to_numpy(dtype=np.float64),
            "yob": yob_vals.astype(np.int32),
            "qob": qob_vals.astype(np.int32),
            "sob": sob_vals.astype(np.int32),
        }
    )
    ak_out.to_stata(RAW_DIR / "ak91_oracle.dta", write_index=False, version=118)

    manifest = {
        "format": "C2SIV001",
        "description": "Primary-source IV econometrics benchmark datasets (Card 1995 & Angrist-Krueger 1991)",
        "files": [card_meta, card2_meta, ak_meta],
    }
    manifest_path = DATA_DIR / "manifest.json"
    if update_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Updated pinned {manifest_path} ({len(manifest['files'])} datasets)")
    else:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing pinned manifest {manifest_path}; pass --update-manifest to create it."
            )
        pinned = json.loads(manifest_path.read_text(encoding="utf-8"))
        pinned_by_file = {e["file"]: e for e in pinned.get("files", [])}
        for entry in manifest["files"]:
            exp = pinned_by_file.get(entry["file"])
            if exp is None:
                raise ValueError(f"Unpinned output file {entry['file']} not in {manifest_path}")
            if entry["size_bytes"] != exp["size_bytes"] or entry["sha256"] != exp["sha256"]:
                raise ValueError(
                    f"Pinned SHA-256 mismatch for {entry['file']}: "
                    f"built=({entry['size_bytes']}B, {entry['sha256']}) != "
                    f"pinned=({exp['size_bytes']}B, {exp['sha256']})"
                )
        print(f"Verified all {len(manifest['files'])} built fixtures against pinned {manifest_path}")
    for entry in manifest["files"]:
        print(
            f"  {entry['file']}: N={entry['N']:,} K_endog={entry['K_endog']} "
            f"K_exog={entry['K_exog']} L_excl={entry['L_excl']} G_cl={entry['G_cl']} "
            f"size={entry['size_bytes']:,}B sha256={entry['sha256'][:16]}..."
        )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and verify C2SIV001 benchmark fixtures.")
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Overwrite data/manifest.json with newly computed hashes (default: verify against pinned).",
    )
    args = parser.parse_args()
    try:
        build_all(update_manifest=args.update_manifest)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
