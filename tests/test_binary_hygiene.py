"""Binary hygiene, linkage, zero-libc, NEON usage, CI-local, path-leak, and manifest tests."""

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

# Generic absolute-home-path leak detector (zero private tokens)
PATH_LEAK_RE = re.compile(r"(?:/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/|C:\\\\Users\\\\)")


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
    undef = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert undef == [], f"Undefined external symbols found (libc/libm leak): {undef}"


def test_binary_zero_mov_x_sp_and_uses_neon() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-tV", str(BINARY)], capture_output=True, text=True, check=True)
    disasm = proc.stdout
    bad_mov_sp = re.findall(r"\bmov\s+x[0-9]+,\s*sp\b", disasm)
    assert bad_mov_sp == [], f"Forbidden `mov x*, sp` instructions found: {bad_mov_sp[:5]}"
    neon_ops = re.findall(
        r"\b(?:fmla\.2d|fmls\.2d|fmul\.2d|fadd\.2d|faddp\.2d|dup\.2d|eor\.16b|ldp\tq|stp\tq)\b",
        disasm,
    )
    assert len(neon_ops) >= 50, f"Expected >= 50 NEON 128-bit opcodes, found {len(neon_ops)}"


def test_no_github_workflows_directory() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), f"Forbidden hosted CI directory exists: {workflows_dir}"


def test_no_absolute_home_path_leaks() -> None:
    exts = {".py", ".c", ".h", ".sh", ".md", ".toml", ".json", ".do"}
    skip_dirs = {".git", ".venv", "build", "__pycache__", ".pytest_cache", ".ruff_cache", "raw"}
    leaks: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in exts:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.name == "test_binary_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in PATH_LEAK_RE.finditer(text):
            leaks.append(f"{path.relative_to(REPO_ROOT)}: {m.group(0)}")
    assert leaks == [], f"Absolute home-directory path leaks found: {leaks[:10]}"


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert files, "Manifest contains no files"
    for entry in files:
        rel_path = entry["file"]
        target = REPO_ROOT / rel_path
        if entry.get("committed_in_git", True):
            assert target.is_file(), f"Committed manifest file missing on disk: {target}"
        if not target.is_file():
            continue
        actual_size = target.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: actual={actual_size}, expected={entry['size_bytes']}"
        )
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {rel_path}: actual={digest}, expected={entry['sha256']}"
        )
