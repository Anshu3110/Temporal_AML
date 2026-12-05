#!/bin/bash
set -e

# Compilation script for Springer Proceedings Conference Paper (svproc)
cd "$(dirname "$0")"

echo "=== Step 1: Initial PDFLaTeX run ==="
pdflatex -interaction=nonstopmode Paper.tex

echo "=== Step 2: BibTeX processing ==="
bibtex Paper

echo "=== Step 3: Second PDFLaTeX run ==="
pdflatex -interaction=nonstopmode Paper.tex

echo "=== Step 4: Final PDFLaTeX run (resolving citations and references) ==="
pdflatex -interaction=nonstopmode Paper.tex

echo "=== Compilation Complete: Paper.pdf generated successfully ==="

if command -v python3 &>/dev/null; then
    echo "=== Running Page & Citation Verification ==="
    python3 scripts/check_citations.py Paper.tex ref.bib || true
    python3 scripts/check_pages.py Paper.pdf --limit 15 || true
fi
