# Build the revised manuscript.
#   make            -> structural_coder_revised.pdf
#   make tables     -> regenerate the LaTeX result tables from the latest run
#   make clean
TEX  := structural_coder_revised.tex
PDF  := $(TEX:.tex=.pdf)
RUN  := ../benchmark/outputs/evaluation_full.json

$(PDF): $(TEX)
	@command -v tectonic >/dev/null 2>&1 \
	  && tectonic $(TEX) \
	  || (pdflatex -interaction=nonstopmode $(TEX) && pdflatex -interaction=nonstopmode $(TEX))

tables:
	python3 ../benchmark/make_tables.py $(RUN)

clean:
	rm -f *.aux *.log *.out *.bbl *.blg $(PDF)

.PHONY: tables clean
