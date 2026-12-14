# Build the Research Policy submission files.
#   make            main.pdf (anonymised manuscript), titlepage.pdf, highlights.pdf
#   make wordcount  approximate word count of the manuscript incl. references
#   make clean      remove LaTeX auxiliary files (keeps the PDFs)
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error
SECTIONS = $(wildcard sections/*.tex)

all: main.pdf titlepage.pdf highlights.pdf

main.pdf: main.tex metadata.tex references.bib $(SECTIONS)
	$(LATEXMK) main.tex

titlepage.pdf: titlepage.tex metadata.tex
	$(LATEXMK) titlepage.tex

highlights.pdf: highlights.tex metadata.tex
	$(LATEXMK) highlights.tex

# The journal's length limit counts footnotes, references and table text.
# detex strips LaTeX markup (following \input); the .bbl adds the references.
wordcount: main.pdf
	@t=$$(detex main.tex | wc -w); r=$$(detex main.bbl | wc -w); \
	echo "text, footnotes, tables: $$t"; echo "references: $$r"; echo "total: $$((t + r))"

clean:
	latexmk -c main.tex titlepage.tex highlights.tex
	rm -f *.bbl *.spl

.PHONY: all wordcount clean
