#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Checking zero .github/workflows..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi

echo "[2/6] Emitting build/silicon_ivreg2..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_ivreg2.py

echo "[3/6] Compiling C baselines (unblocked + 2x4 NEON-blocked, -O3 and -O3 -ffast-math)..."
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm baselines/c/ivreg2.c -o build/c_ivreg2
clang -O3 -ffast-math -mcpu=native -Wall -Wextra -Werror -lm baselines/c/ivreg2.c -o build/c_ivreg2_fast
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm baselines/c/ivreg2_simd.c -o build/c_ivreg2_simd
clang -O3 -ffast-math -mcpu=native -Wall -Wextra -Werror -lm baselines/c/ivreg2_simd.c -o build/c_ivreg2_simd_fast

echo "[4/6] Running ruff check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "[5/6] Running pytest (hygiene, Class A parity, QR oracle, malformed/edge guards)..."
PYTHONPATH=. uv run --with numpy,scipy,pytest pytest -q

echo "[6/6] Verifying data/manifest.json pinned SHA-256 receipts..."
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
verified = 0
for entry in manifest["files"]:
    path = pathlib.Path(entry["file"])
    if not path.is_file():
        if entry.get("committed_in_git", True):
            print(f"ERROR: Missing committed manifest file {path}", file=sys.stderr)
            sys.exit(1)
        print(f"ERROR: Missing local benchmark fixture {path} (run scripts/build_data.py).", file=sys.stderr)
        sys.exit(1)
    actual_size = path.stat().st_size
    if actual_size != entry["size_bytes"]:
        print(
            f"ERROR: Size mismatch for {path}: {actual_size} != {entry['size_bytes']}",
            file=sys.stderr,
        )
        sys.exit(1)
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != entry["sha256"]:
        print(
            f"ERROR: SHA-256 mismatch for {path}: {actual_sha} != {entry['sha256']}",
            file=sys.stderr,
        )
        sys.exit(1)
    verified += 1
print(f"Verified {verified}/{len(manifest['files'])} dataset manifest SHA-256 receipts.")
EOF

echo "ALL 6 GATES PASSED."
