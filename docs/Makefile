# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS      ?=
SPHINXBUILD     ?= sphinx-build
SPHINXAPIDOC    ?= sphinx-apidoc
SOURCEDIR       = source
BUILDDIR        = build
PACKAGEDIR      = ../cellgen
PYTHONPATH_BASE = $(abspath $(PACKAGEDIR)/..)
APIDOC_EXCLUDE  = $(PACKAGEDIR)/tests ../microgen

# Put it first so that "make" without argument is like "make help".
help:
	@PYTHONPATH="$(PYTHONPATH_BASE)" $(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile apidoc html

apidoc:
	@PYTHONPATH="$(PYTHONPATH_BASE)" $(SPHINXAPIDOC) -f -o "$(SOURCEDIR)" "$(PACKAGEDIR)" $(foreach path,$(APIDOC_EXCLUDE),"$(path)")

html: apidoc
	@PYTHONPATH="$(PYTHONPATH_BASE)" $(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@PYTHONPATH="$(PYTHONPATH_BASE)" $(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
