# Makefile for Springer Conference Paper (svproc)

TARGET = Paper
PDF = $(TARGET).pdf
TEX = $(TARGET).tex
BIB = ref.bib

all: $(PDF)

$(PDF): $(TEX) $(BIB)
	pdflatex -interaction=nonstopmode $(TARGET).tex
	bibtex $(TARGET)
	pdflatex -interaction=nonstopmode $(TARGET).tex
	pdflatex -interaction=nonstopmode $(TARGET).tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.synctex.gz

distclean: clean
	rm -f $(TARGET).pdf

check:
	python3 scripts/check_citations.py $(TARGET).tex $(BIB)
	python3 scripts/check_pages.py $(PDF) --limit 15

view: $(PDF)
	open $(PDF)

.PHONY: all clean distclean check view
