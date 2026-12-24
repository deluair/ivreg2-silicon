"""Binary hygiene, linkage, zero-libc, NEON usage, CI-local, privacy-leak, and manifest tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_ivreg2"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 49152  # 48 KiB hard budget
ALLOWED_DYLIB = "/usr/lib/libSystem.B.dylib"

# Construct leak detectors from parts so this test file can be scanned too without self-matching
PATH_LEAK_RE = re.compile(
    "(?:/" + "Users/[A-Za-z0-9_.-]+/|/" + "home/[A-Za-z0-9_.-]+/|C:\\\\" + "Users\\\\)"
)
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?:" + "gmail|yahoo|hotmail|outlook|icloud" + r")\.com\b",
    re.IGNORECASE,
)
INTERNAL_HOST_RE = re.compile(r"\b(?:" + "mm" + "4|dulal" + "m5|dulal" + "m4|agent" + r"box[0-9]?)\b")


def test_binary_size_within_48kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY} (run scripts/verify.sh)"
    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"Binary too large: {size} bytes > {MAX_BINARY_BYTES} bytes"


def test_binary_codesign_valid() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed: {proc.stderr.strip()}"


def test_binary_zero_third_party_libraries() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    deps = [line.split(" (", 1)[0] for line in lines[1:]]
    assert deps == [ALLOWED_DYLIB], f"Unexpected linked libraries: {deps}"


def test_binary_nm_u_empty() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u exited with {proc.returncode}: {proc.stderr.strip()}"
    undef = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert undef == [], f"Undefined external symbols found (libc/libm leak): {undef}"


def test_binary_zero_mov_x_sp_and_uses_neon() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-tV", str(BINARY)], capture_output=True, text=True, check=True)
    disasm = proc.stdout
    bad_mov_sp = re.findall(r"\bmov\s+x[0-9]+,\s*sp\b", disasm)
    assert bad_mov_sp == [], f"Forbidden `mov x*, sp` instructions found: {bad_mov_sp[:5]}"
    fp64_vec_alu = re.findall(r"\b(?:fmla\.2d|fmls\.2d|fmul\.2d|fadd\.2d|faddp\.2d|dup\.2d)\b", disasm)
    fmla_ops = re.findall(r"\bfmla\.2d\b", disasm)
    assert len(fp64_vec_alu) >= 40, f"Expected >= 40 FP64 NEON ALU ops, found {len(fp64_vec_alu)}"
    assert len(fmla_ops) >= 20, f"Expected >= 20 fmla.2d ops, found {len(fmla_ops)}"


def test_no_github_workflows_directory() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), f"Forbidden hosted CI directory exists: {workflows_dir}"


def test_no_privacy_path_email_or_host_leaks() -> None:
    exts = {".py", ".c", ".h", ".sh", ".md", ".toml", ".json", ".do"}
    skip_dirs = {".git", ".venv", "build", "__pycache__", ".pytest_cache", ".ruff_cache", "raw"}
    leaks: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in exts:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT)
        for m in PATH_LEAK_RE.finditer(text):
            leaks.append(f"{rel} [path]: {m.group(0)}")
        for m in PERSONAL_EMAIL_RE.finditer(text):
            leaks.append(f"{rel} [email]: {m.group(0)}")
        for m in INTERNAL_HOST_RE.finditer(text):
            leaks.append(f"{rel} [host]: {m.group(0)}")
    assert leaks == [], f"Privacy/path/email/host leaks found: {leaks[:10]}"


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert files, "Manifest contains no files"
    for entry in files:
        rel_path = entry["file"]
        target = REPO_ROOT / rel_path
        assert target.is_file(), f"Manifest file missing on disk: {target} (run scripts/build_data.py)"
        actual_size = target.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: actual={actual_size}, expected={entry['size_bytes']}"
        )
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {rel_path}: actual={digest}, expected={entry['sha256']}"
        )
