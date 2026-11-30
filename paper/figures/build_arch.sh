#!/usr/bin/env bash
# Build the architecture figures (TikZ): vector PDF with the embedded thumbnails of thumbs/, and a 300-dpi PNG.
# Usage: bash paper/figures/build_arch.sh                 # both figures
#        bash paper/figures/build_arch.sh arch_simple     # one figure
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C  # pdfinfo/awk decimals (a French locale turns 512.3 into 512)
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(arch_detailed arch_simple)
for f in "${targets[@]}"; do
  if ! pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" > "build_$f.log" 2>&1; then
    echo "pdflatex failed for $f (full log: build_$f.log):"; grep -n -A4 "^!" "build_$f.log" | head -40; exit 1
  fi
  pdftoppm -png -r 300 -singlefile "$f.pdf" "$f"
  size=$(pdfinfo "$f.pdf" | awk '/Page size/ {printf "%.1f x %.1f pt (%.2f x %.2f in)", $3, $5, $3/72, $5/72}')
  echo "$f.pdf: $size"
  rm -f "$f.aux" "$f.log" "$f.out" "build_$f.log"
done
