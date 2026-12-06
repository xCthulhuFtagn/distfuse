# Build Makefile for the DistFuse arXiv preprint.
# Automatically puts user-space TinyTeX on PATH (with fallback to system PATH).

export PATH := $(HOME)/.TinyTeX/bin/x86_64-linux:$(PATH)

PDFLATEX := pdflatex
BIBTEX   := bibtex
BUILD    := build
MAIN     := main

TEX_DEPS := main.tex references.bib $(wildcard sections/*.tex) $(wildcard tables/*.tex) $(wildcard figures/*.pdf)

.PHONY: all pdf quick check clean

all: pdf

pdf: $(MAIN).pdf

$(BUILD):
	@mkdir -p $(BUILD)

$(MAIN).pdf: $(TEX_DEPS) | $(BUILD)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) $(MAIN).tex
	(cd $(BUILD) && BIBINPUTS=..: BSTINPUTS=..: $(BIBTEX) $(MAIN))
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) $(MAIN).tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) $(MAIN).tex
	@if grep -q "Rerun to get" $(BUILD)/$(MAIN).log; then \
		$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) $(MAIN).tex; \
	fi
	cp $(BUILD)/$(MAIN).pdf $(MAIN).pdf

quick: | $(BUILD)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) $(MAIN).tex
	cp $(BUILD)/$(MAIN).pdf $(MAIN).pdf

check: $(MAIN).pdf
	@echo "=== Checking $(BUILD)/$(MAIN).log and $(BUILD)/$(MAIN).blg ==="
	@! grep -E "LaTeX Warning: Reference .* undefined|LaTeX Warning: Citation .* undefined|There were undefined references|There were undefined citations|Rerun to get|! " $(BUILD)/$(MAIN).log
	@! grep -E "Warning--I didn't find a database entry|error message" $(BUILD)/$(MAIN).blg
	@echo "OK: 0 LaTeX errors, 0 undefined references, 0 undefined citations."

clean:
	rm -rf $(BUILD) $(MAIN).pdf
