#!/bin/bash
# Create the tables (LaTeX and CSV) and figures (PDF) of all evaluated runs in the directory paper/
# (paper_dummy/ with --dummy).
#
#   scripts/make_paper.sh [--dummy] [--epochs N]
cd "$(dirname "$0")/.."
source scripts/env.sh
python scripts/make_tables.py "$@" && python scripts/make_figures.py "$@"
