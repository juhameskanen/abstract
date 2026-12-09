DOCS       := ghghnd
REMOTE_DIR := meskanen/abstract/ghghnd
TAR_FILE    = $(DOCS).tar.gz

# html package, for uploading
HTML_PACKAGES = $(TAR_FILE)
PDF_PACKAGES=$(DOCS).pdf

SRC =	cover/changelog.tex \
	cover/cover.tex \
	cover/info.tex \
	cover/titlepage.tex \
	cover/preface.tex \
	ghghnd.tex \
	chapters/gr-implementation.tex \
	chapters/methodological-epilogue.tex \
	chapters/dna-simulation.tex \
	chapters/from-nothing-to-something.tex \
	chapters/humans-as-axiomatic-systems.tex \
	chapters/information.tex \
	chapters/observer-implications.tex \
	chapters/foreword.tex \
	chapters/magic.tex \
	chapters/from-something-to-nothing.tex \
	chapters/qft-implementation.tex \
	chapters/source-of-concsiousness.tex \
	chapters/quantum-gravity.tex \
	chapters/science-vs-religion.tex \
	chapters/framework-of-everything.tex \
	chapters/internal-describility.tex \
	chapters/quantum-mechanics.tex \
	chapters/design-of-fundamental-theory.tex \
	chapters/theory-of-everything.tex \
	chapters/unification-problem.tex \
	chapters/doctrines-of-math.tex \
	chapters/time.tex \
	chapters/observer-filter.tex \
	chapters/poc-with-fermions.tex \
	chapters/wdw.tex \
	chapters/proof-of-concept.tex \
	chapters/reality.tex \
	chapters/religions.tex \
	chapters/general-relativity.tex \
	chapters/heaven.tex \
	chapters/ait.tex \
	chapters/hard-problem.tex \
	chapters/qm-as-compression.tex \
	chapters/postword.tex \
	chapters/fermions.tex \
	chapters/soul.tex \
	chapters/novelty.tex \
	chapters/geometric-mdl.tex \
	chapters/first-principles.tex \
	chapters/closure.tex \
	chapters/life.tex \
	chapters/introduction.tex \
	chapters/god.tex \
	chapters/preface.tex \
	chapters/dna.tex \
	chapters/free-will.tex


include ../makes/abstract.mak
include ../makes/upload.mak



all: package_html

package_html:
	@cp html-$(DOCS)/$(DOCS).html html-$(DOCS)/index.html
	@tar -czf $(TAR_FILE) -C html-$(DOCS) .
	@echo "Successfully packed $(TAR_FILE)!"


