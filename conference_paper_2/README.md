# Springer Conference Paper: Temporal Graph Attention Networks for AML

This folder contains the complete, self-contained LaTeX source, bibliography, figures, compilation scripts, and verification tools for the Springer Proceedings conference paper:
**"Explainable Temporal Subgraph Learning for Multi-Pattern Cryptocurrency Laundering Detection"**.

---

## Directory Structure

```
conference_paper_2/
├── Paper.tex                       # Primary LaTeX manuscript (Springer svproc class)
├── Paper.pdf                       # Compiled camera-ready PDF document
├── ref.bib                         # BibTeX references database
├── svproc.cls                      # Official Springer Verlag Proceedings class (v1.3)
├── svmult.cls                      # Official Springer Multi-Author book/proceedings class
├── Makefile                        # Build automation Makefile
├── compile.sh                      # Shell script for compilation (pdflatex + bibtex)
├── README.md                       # Overview and user instructions
├── author_metadata.md              # Author profiles, affiliations, emails, and abstracts
├── TemporalGraphNetwork(Paper).docx# Word version, generated from Paper.tex by scripts/tex_to_docx.py
├── Figures/                        # Generated figures (Figs. 1-2 are TikZ inside Paper.tex)
│   ├── fig3_auprc.pdf              # scripts/make_fig3.py
│   └── fig4_fidelity.pdf           # scripts/revision_experiments.py
├── response_to_reviewers.md        # Point-by-point reply to the reviewer comments
└── scripts/                        # Verification utilities
    ├── check_citations.py          # Verifies citations in Paper.tex vs ref.bib
    ├── check_pages.py              # Verifies rendered PDF page count
    ├── make_fig3.py                # Fig. 3 + 3-seed summary (needs artifacts/logs/seed_*.log)
    ├── revision_experiments.py     # Explanation fidelity + smurfing label-circularity audit
    ├── rf_baseline.py              # Random-forest baseline on the same chronological split
    └── tex_to_docx.py              # Regenerates the .docx from Paper.tex (needs python-docx, pymupdf, tectonic)
```

---

## Compilation

`pdflatex` is not required: `tectonic Paper.tex` also builds it.

### Option 1: Bash Script
```bash
chmod +x compile.sh
./compile.sh
```

### Option 2: Makefile
```bash
make
```

### Option 3: Manual Commands
```bash
pdflatex -interaction=nonstopmode Paper.tex
bibtex Paper
pdflatex -interaction=nonstopmode Paper.tex
pdflatex -interaction=nonstopmode Paper.tex
```

---

## Verification & Citation Auditing

To verify that all citations in `Paper.tex` are resolved in `ref.bib`:
```bash
python3 scripts/check_citations.py Paper.tex ref.bib
```

To verify page count compliance:
```bash
python3 scripts/check_pages.py Paper.pdf --limit 15
```
