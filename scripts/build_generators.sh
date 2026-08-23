#!/usr/bin/env bash
# Build the original GERAD C++ generators (optional — data/generators.py is a
# faithful Python port and is what the pipeline uses; see docs/assumptions.md A-D6).
# Usage: scripts/build_generators.sh [output_dir]
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../.." && pwd)"   # repo parent holds the .cpp files
OUT="${1:-$SRC/crew_rl/scripts/bin}"
mkdir -p "$OUT"
for f in preferredVacations EmployeeLegPreferences credit_constraints crew_availability_constraints; do
    if [ -f "$SRC/$f.cpp" ]; then
        g++ -O2 -o "$OUT/$f" "$SRC/$f.cpp"
        echo "built $OUT/$f"
    else
        echo "skip $f.cpp (not found)"
    fi
done
echo "Run as: $OUT/preferredVacations path/to/params.txt"
