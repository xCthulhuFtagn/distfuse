#!/usr/bin/env bash
# ==============================================================================
# Build and verify a clean arXiv v1 source tarball for the DistFuse preprint.
#
# Output:
#   paper/build/distfuse_arxiv_v1.tar.gz   (gitignored build artifact)
#   paper/build/distfuse_arxiv_v1.zip      (gitignored build artifact, identical 34 files)
#
# Contents (exact 34 files; no .bib, no build artifacts, no scripts/data):
#   - main.tex
#   - main.bbl              (freshly built from clean `make -C paper check`)
#   - sections/01_intro.tex .. sections/09_appendix.tex   (9 files)
#   - tables/tab_*.tex                                    (9 files)
#   - figures/*.pdf                                       (14 files:
#       fig1_pipeline.pdf, fig2_high_d_collapse.pdf,
#       fig3a_cd_uea_clean.pdf, fig3b_cd_uea_iaaft.pdf,
#       fig3c_cd_uea_singletons.pdf, fig3d_cd_ucr_iaaft.pdf,
#       fig4_risk_coverage.pdf, fig5_stress_and_scaling.pdf,
#       fig6a_holdout3_synth_cd.pdf, fig6b_holdout3_minms.pdf,
#       fig6c_holdout3_uea_cd.pdf, fig6d_holdout3_real_ranks.pdf,
#       fig7a_cd_ucr_clean.pdf, fig7b_cd_ucr_ood.pdf)
#
# Verification (simulates arXiv AutoTeX):
#   Extracts tarball into /tmp/arxiv_bundle_verify_$$, runs pdflatex twice
#   (+ conditional 3rd convergence pass if LaTeX requests rerun; no bibtex,
#   no references.bib), verifies 0 errors, 0 LaTeX/font/hyperref/package
#   warnings, 0 undefined references/citations, 0 Overfull \hbox > 2pt, and
#   exact 55-page match with paper/main.pdf. Temp dirs are cleaned via trap.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PAPER_DIR}/build"
TARBALL="${BUILD_DIR}/distfuse_arxiv_v1.tar.gz"
ZIPBUNDLE="${BUILD_DIR}/distfuse_arxiv_v1.zip"

EXPECTED_PAGES=55
MAX_OVERFULL_PT="2.0"
CLEAN_PATH="${HOME}/.TinyTeX/bin/x86_64-linux:/usr/bin:/bin"

STAGE_DIR="/tmp/arxiv_bundle_stage_$$"
VERIFY_DIR="/tmp/arxiv_bundle_verify_$$"

cleanup() {
    rm -rf "${STAGE_DIR}" "${VERIFY_DIR}"
}
trap cleanup EXIT INT TERM

echo "=== [1/4] Clean build via make -C paper clean && make -C paper check ==="
env -i HOME="${HOME}" PATH="${CLEAN_PATH}" make -C "${PAPER_DIR}" clean
env -i HOME="${HOME}" PATH="${CLEAN_PATH}" make -C "${PAPER_DIR}" check

if [[ ! -f "${BUILD_DIR}/main.bbl" ]]; then
    echo "ERROR: Expected ${BUILD_DIR}/main.bbl after clean build, but it is missing." >&2
    exit 1
fi
if [[ ! -f "${PAPER_DIR}/main.pdf" ]]; then
    echo "ERROR: Expected ${PAPER_DIR}/main.pdf after clean build, but it is missing." >&2
    exit 1
fi

echo ""
echo "=== [2/4] Assembling clean arXiv submission staging directory ==="
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/sections" "${STAGE_DIR}/tables" "${STAGE_DIR}/figures"

cp "${PAPER_DIR}/main.tex" "${STAGE_DIR}/main.tex"
cp "${BUILD_DIR}/main.bbl" "${STAGE_DIR}/main.bbl"

shopt -s nullglob
SECTION_FILES=("${PAPER_DIR}"/sections/[0-9][0-9]_*.tex)
TABLE_FILES=("${PAPER_DIR}"/tables/tab_*.tex)
ALL_FIGURE_PDFS=("${PAPER_DIR}"/figures/*.pdf)
shopt -u nullglob

EXPECTED_FIGURE_NAMES=(
    "fig1_pipeline.pdf"
    "fig2_high_d_collapse.pdf"
    "fig3a_cd_uea_clean.pdf"
    "fig3b_cd_uea_iaaft.pdf"
    "fig3c_cd_uea_singletons.pdf"
    "fig3d_cd_ucr_iaaft.pdf"
    "fig4_risk_coverage.pdf"
    "fig5_stress_and_scaling.pdf"
    "fig6a_holdout3_synth_cd.pdf"
    "fig6b_holdout3_minms.pdf"
    "fig6c_holdout3_uea_cd.pdf"
    "fig6d_holdout3_real_ranks.pdf"
    "fig7a_cd_ucr_clean.pdf"
    "fig7b_cd_ucr_ood.pdf"
)

if [[ ${#SECTION_FILES[@]} -ne 9 ]]; then
    echo "ERROR: Expected 9 section files in paper/sections/, found ${#SECTION_FILES[@]}." >&2
    exit 1
fi
if [[ ${#TABLE_FILES[@]} -ne 9 ]]; then
    echo "ERROR: Expected 9 table files in paper/tables/, found ${#TABLE_FILES[@]}." >&2
    exit 1
fi
if [[ ${#ALL_FIGURE_PDFS[@]} -ne 14 ]]; then
    echo "ERROR: Expected exactly 14 figure PDFs in paper/figures/, found ${#ALL_FIGURE_PDFS[@]}." >&2
    exit 1
fi

FIGURE_FILES=()
for fname in "${EXPECTED_FIGURE_NAMES[@]}"; do
    fpath="${PAPER_DIR}/figures/${fname}"
    if [[ ! -f "${fpath}" ]]; then
        echo "ERROR: Expected figure PDF missing: ${fpath}" >&2
        exit 1
    fi
    FIGURE_FILES+=("${fpath}")
done

cp "${SECTION_FILES[@]}" "${STAGE_DIR}/sections/"
cp "${TABLE_FILES[@]}" "${STAGE_DIR}/tables/"
cp "${FIGURE_FILES[@]}" "${STAGE_DIR}/figures/"

STAGED_COUNT=$(find "${STAGE_DIR}" -type f | wc -l)
if [[ "${STAGED_COUNT}" -ne 34 ]]; then
    echo "ERROR: Expected exactly 34 staged files, found ${STAGED_COUNT}." >&2
    exit 1
fi

echo ""
echo "=== [3/4] Packaging deterministic tarball & zip: ${TARBALL} and ${ZIPBUNDLE} ==="
mkdir -p "${BUILD_DIR}"
rm -f "${TARBALL}" "${ZIPBUNDLE}"

(
    cd "${STAGE_DIR}"
    find . -type f | sed 's|^\./||' | LC_ALL=C sort \
        | LC_ALL=C tar --sort=name --owner=0 --group=0 --numeric-owner \
            -T - -cf - \
        | gzip -n > "${TARBALL}"
)

python3 - "${STAGE_DIR}" "${ZIPBUNDLE}" <<'PYEOF'
import sys
import zipfile
from pathlib import Path

stage_dir = Path(sys.argv[1])
zip_path = Path(sys.argv[2])
files = sorted(p for p in stage_dir.rglob("*") if p.is_file())
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for p in files:
        rel = p.relative_to(stage_dir).as_posix()
        info = zipfile.ZipInfo(rel, date_time=(2026, 11, 26, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        zf.writestr(info, p.read_bytes())
with zipfile.ZipFile(zip_path, "r") as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"Corrupt entry in zip: {bad}")
    names = zf.namelist()
    if len(names) != 34:
        raise RuntimeError(f"Expected 34 files in zip, found {len(names)}")
PYEOF

TAR_BYTES=$(wc -c < "${TARBALL}")
TAR_HUMAN=$(du -h "${TARBALL}" | awk '{print $1}')
TAR_SHA256=$(sha256sum "${TARBALL}" | awk '{print $1}')
ZIP_BYTES=$(wc -c < "${ZIPBUNDLE}")
ZIP_HUMAN=$(du -h "${ZIPBUNDLE}" | awk '{print $1}')
ZIP_SHA256=$(sha256sum "${ZIPBUNDLE}" | awk '{print $1}')
MANIFEST_COUNT=$(tar -tzf "${TARBALL}" | wc -l)

echo "Tarball path : ${TARBALL}"
echo "Tarball size : ${TAR_BYTES} bytes (${TAR_HUMAN})"
echo "Tarball SHA  : ${TAR_SHA256}"
echo "Zip path     : ${ZIPBUNDLE}"
echo "Zip size     : ${ZIP_BYTES} bytes (${ZIP_HUMAN})"
echo "Zip SHA      : ${ZIP_SHA256}"
echo "File count   : ${MANIFEST_COUNT}"
echo "Full manifest:"
tar -tzf "${TARBALL}" | sed 's/^/  /'

if [[ "${MANIFEST_COUNT}" -ne 34 ]]; then
    echo "ERROR: Expected 34 entries in tarball manifest, found ${MANIFEST_COUNT}." >&2
    exit 1
fi

echo ""
echo "=== [4/4] Verifying tarball in fresh /tmp AutoTeX simulation (${VERIFY_DIR}) ==="
rm -rf "${VERIFY_DIR}"
mkdir -p "${VERIFY_DIR}"
tar -xzf "${TARBALL}" -C "${VERIFY_DIR}"

# Ensure zero forbidden/stray files were packaged
FORBIDDEN=$(find "${VERIFY_DIR}" \( \
    -name '*.bib' -o -name '*.aux' -o -name '*.log' -o -name '*.out' -o -name '*.blg' \
    -o -name 'main.pdf' -o -name 'Makefile' -o -name 'REVIEW_REPORT.md' \
    -o -name 'scripts' -o -name 'data' \
\) | sort || true)
if [[ -n "${FORBIDDEN}" ]]; then
    echo "ERROR: Forbidden files found in extracted tarball:" >&2
    echo "${FORBIDDEN}" >&2
    exit 1
fi

EXTRACTED_COUNT=$(find "${VERIFY_DIR}" -type f | wc -l)
if [[ "${EXTRACTED_COUNT}" -ne 34 ]]; then
    echo "ERROR: Expected 34 extracted files, found ${EXTRACTED_COUNT}." >&2
    exit 1
fi

echo "Running pdflatex pass 1 (no bibtex, no references.bib)..."
(
    cd "${VERIFY_DIR}"
    env -i HOME="${HOME}" PATH="${CLEAN_PATH}" \
        pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass1.stdout 2>&1
)

echo "Running pdflatex pass 2 (no bibtex, no references.bib)..."
(
    cd "${VERIFY_DIR}"
    env -i HOME="${HOME}" PATH="${CLEAN_PATH}" \
        pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass2.stdout 2>&1
)

PASSES_RUN=2
if grep -qE "Rerun to get|Label\(s\) may have changed" "${VERIFY_DIR}/main.log"; then
    echo "Running pdflatex pass 3 (AutoTeX rerun convergence pass)..."
    (
        cd "${VERIFY_DIR}"
        env -i HOME="${HOME}" PATH="${CLEAN_PATH}" \
            pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass3.stdout 2>&1
    )
    PASSES_RUN=3
fi

if [[ ! -s "${VERIFY_DIR}/main.pdf" ]]; then
    echo "ERROR: Verification did not produce a non-empty main.pdf." >&2
    exit 1
fi

# Strict log & page-count verification
python3 - "${VERIFY_DIR}/main.log" "${VERIFY_DIR}/main.pdf" "${PAPER_DIR}/main.pdf" "${EXPECTED_PAGES}" "${MAX_OVERFULL_PT}" "${PASSES_RUN}" <<'PYEOF'
import re
import shutil
import subprocess
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
verify_pdf = Path(sys.argv[2])
ref_pdf = Path(sys.argv[3])
expected_pages = int(sys.argv[4])
max_overfull_pt = float(sys.argv[5])
passes_run = int(sys.argv[6])

log_text = log_path.read_text(encoding="utf-8", errors="replace")
lines = log_text.splitlines()

warning_patterns = [
    r"LaTeX Warning:",
    r"LaTeX Font Warning:",
    r"Package .* Warning:",
    r"Class .* Warning:",
    r"pdfTeX warning",
    r"Reference .* undefined",
    r"Citation .* undefined",
    r"There were undefined references",
    r"There were undefined citations",
    r"Label\(s\) may have changed",
    r"Rerun to get",
    r"Multiply-defined labels",
    r"^! ",
]
combined = re.compile("|".join(warning_patterns))
bad_lines = [ln for ln in lines if combined.search(ln)]
if bad_lines:
    print("ERROR: Detected LaTeX/font/hyperref/package warnings or errors in main.log:", file=sys.stderr)
    for ln in bad_lines:
        print(f"  {ln}", file=sys.stderr)
    sys.exit(1)

overfull_re = re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\)")
overfull_vals = [float(m.group(1)) for ln in lines if (m := overfull_re.search(ln))]
over_limit = [v for v in overfull_vals if v > max_overfull_pt]
if over_limit:
    print(f"ERROR: Found Overfull \\hbox > {max_overfull_pt}pt: {over_limit}", file=sys.stderr)
    sys.exit(1)

page_match = re.search(r"Output written on main\.pdf \((\d+) pages?, (\d+) bytes\)\.", log_text)
if not page_match:
    print("ERROR: Could not parse page count from main.log.", file=sys.stderr)
    sys.exit(1)
log_pages = int(page_match.group(1))
log_bytes = int(page_match.group(2))

if log_pages != expected_pages:
    print(f"ERROR: Page count mismatch in main.log: got {log_pages}, expected {expected_pages}.", file=sys.stderr)
    sys.exit(1)

pdfinfo_pages = None
ref_pages = None
if shutil.which("pdfinfo"):
    def get_pages(pdf_path: Path) -> int:
        out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
        m = re.search(r"^Pages:\s+(\d+)$", out, re.MULTILINE)
        if not m:
            raise RuntimeError(f"Could not parse Pages from pdfinfo {pdf_path}")
        return int(m.group(1))

    pdfinfo_pages = get_pages(verify_pdf)
    ref_pages = get_pages(ref_pdf)
    if pdfinfo_pages != expected_pages or pdfinfo_pages != ref_pages:
        print(
            f"ERROR: pdfinfo page count mismatch: verify={pdfinfo_pages}, "
            f"ref={ref_pages}, expected={expected_pages}.",
            file=sys.stderr,
        )
        sys.exit(1)

max_ov = max(overfull_vals) if overfull_vals else 0.0
print(
    f"OK: AutoTeX simulation passed — {passes_run}x pdflatex exit 0, 0 warnings/errors, "
    f"0 undefined refs/cites, {len(overfull_vals)} Overfull \\hbox (max {max_ov:.5f}pt <= {max_overfull_pt}pt), "
    f"pages={log_pages} (pdfinfo={pdfinfo_pages}, ref={ref_pages}), pdf_bytes={log_bytes}."
)
PYEOF

echo ""
echo "=== DONE: Clean arXiv v1 bundles ready at ${TARBALL} and ${ZIPBUNDLE} ==="
