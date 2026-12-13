#!/bin/bash
# Progress of the runs and check for overfitting, see `scripts/status.sh --help`.
cd "$(dirname "$0")/.."
source scripts/env.sh
# needs only the standard library, so any Python 3 works
"$(command -v python || command -v python3)" scripts/status.py "$@"
