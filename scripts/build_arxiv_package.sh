#!/usr/bin/env bash
# Build the arXiv upload package from paper/, the only copy of the paper.
#
# Compile first (cd paper && latexmk -pdf main.tex), then run from anywhere:
#
#     scripts/build_arxiv_package.sh
#
# It writes build/arxiv_upload.tar.gz (main.tex, references.bib and, if they
# exist, figures/ and _generated/) and copies paper/main.pdf to
# build/preview.pdf. build/ is gitignored. arXiv runs biber itself, so no .bbl
# file is included.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p build

items=(main.tex references.bib)
for dir in figures _generated; do
    if [ -d "paper/$dir" ]; then items+=("$dir"); fi
done

COPYFILE_DISABLE=1 tar czf build/arxiv_upload.tar.gz --exclude=.DS_Store -C paper "${items[@]}"
echo "wrote build/arxiv_upload.tar.gz:"
tar tzf build/arxiv_upload.tar.gz | sed 's/^/  /'

if [ ! -f paper/main.pdf ]; then
    echo "warning: paper/main.pdf not found; compile paper/main.tex for build/preview.pdf" >&2
    exit 0
fi
cp paper/main.pdf build/preview.pdf
echo "wrote build/preview.pdf"
for src in paper/main.tex paper/references.bib; do
    if [ "$src" -nt paper/main.pdf ]; then
        echo "warning: $src is newer than paper/main.pdf; recompile before uploading" >&2
    fi
done
