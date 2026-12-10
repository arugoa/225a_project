#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for tool in pdflatex pdfinfo; do
    command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 1; }
done
pdflatex -interaction=nonstopmode -halt-on-error report.tex > build.log
pdflatex -interaction=nonstopmode -halt-on-error report.tex >> build.log
if grep -Eq 'undefined|Overfull' report.log; then
    echo "Unresolved references or overflowing content; see report.log." >&2
    exit 1
fi
pages=$(pdfinfo report.pdf | awk '/^Pages:/ {print $2}')
if [[ -z "$pages" || "$pages" -gt 4 ]]; then
    echo "Report exceeds the four-page limit (pages: $pages)." >&2
    exit 1
fi
echo "Built report.pdf ($pages pages)."
