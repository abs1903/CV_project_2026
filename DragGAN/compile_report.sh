#!/bin/bash
# Script to compile the LaTeX report

cd "$(dirname "$0")"

echo "Compiling LaTeX report..."

# Compile with pdflatex (run twice for references)
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex

# Clean up auxiliary files
rm -f report.aux report.log report.out

echo "Done! Report saved as report.pdf"
