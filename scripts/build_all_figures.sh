#!/bin/bash
# Build All Figures for DFST-Leuk Research (Bash Wrapper)
# [ignoring loop detection]

echo "--- Generating Research Figures ---"
mkdir -p outputs/figures

# Run scripts in alphabetical order
for f in src/figures/fig_*.py; do
    module=$(echo $f | sed 's/\.py$//' | sed 's/\//\./g')
    echo "Running $module..."
    python3 -m $module
done

echo "--- Verification ---"
png_count=$(ls outputs/figures/*.png | wc -l)
pdf_count=$(ls outputs/figures/*.pdf | wc -l)

echo "Total PNGs: $png_count"
echo "Total PDFs: $pdf_count"

if [ "$png_count" -eq 20 ] && [ "$pdf_count" -eq 20 ]; then
    echo "SUCCESS: Exactly 20 figure pairs generated."
else
    echo "FAILURE: Expected 20 figure pairs."
    exit 1
fi
