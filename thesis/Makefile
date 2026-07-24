# ============================================================
#  Makefile for NuWa Thesis
#  Compiler: pdflatex + biber (full IEEE reference support)
#  Usage:
#    make          -> full build (4 passes)
#    make clean    -> remove all generated files
#    make view     -> open the PDF
# ============================================================

MAIN    = thesis
LATEX   = pdflatex
BIBER   = biber
FLAGS   = -interaction=nonstopmode -halt-on-error -shell-escape

.PHONY: all clean view

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib
	$(LATEX)  $(FLAGS) $(MAIN).tex
	$(BIBER)  $(MAIN)
	$(LATEX)  $(FLAGS) $(MAIN).tex
	$(LATEX)  $(FLAGS) $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).bcf $(MAIN).blg \
	      $(MAIN).lof $(MAIN).log $(MAIN).lot $(MAIN).loa \
	      $(MAIN).out $(MAIN).run.xml $(MAIN).toc \
	      $(MAIN).glg $(MAIN).glo $(MAIN).gls \
	      $(MAIN).acn $(MAIN).acr $(MAIN).alg \
	      *.synctex.gz

view:
	start $(MAIN).pdf
