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
├── TemporalGraphNetwork(Paper).docx# Editable Microsoft Word version of the paper
├── Figures/                        # Directory with all high-resolution figures & diagrams
│   ├── fig1_temporal_graph.png
│   ├── fig2_fourier_encoder.png
│   ├── fig3_auprc_comparison.png
│   ├── fig4_gnnexplainer_attribution.png
│   └── ...
└── scripts/                        # Verification utilities
    ├── check_citations.py          # Verifies citations in Paper.tex vs ref.bib
    └── check_pages.py              # Verifies rendered PDF page count
```

---

## Compilation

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
