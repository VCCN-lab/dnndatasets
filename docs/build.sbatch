#!/bin/bash
#SBATCH --job-name=docs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

# Build the documentation, executing every gallery example against the
# current library, rewrite the paths the gallery pages carry, and render
# the HTML again from a clean build directory, so that the search index
# and every page are written from the rewritten pages only. Submit from
# the directory that holds logs/, with the variables below in the
# environment:
#
#   sbatch docs/build.sbatch
#
# The examples download data under DNNDATASETS_EXAMPLE_DIR and cache
# sources under HF_HOME; the ImageNet-1K examples need HF_TOKEN. The
# environment needs the docs extra (uv sync --extra docs, with the
# project's other extras named as well).
set -euo pipefail

: "${DNNDATASETS_ROOT:?set DNNDATASETS_ROOT to the repository checkout}"
: "${DNNDATASETS_EXAMPLE_DIR:?set DNNDATASETS_EXAMPLE_DIR to a directory for example downloads}"
: "${HF_HOME:?set HF_HOME to the Hugging Face cache directory}"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

mkdir -p logs
cd "$DNNDATASETS_ROOT"
# sphinx-gallery runs only examples whose source changed; removing the
# generated gallery runs every one of them.
rm -rf "$DNNDATASETS_ROOT/docs/source/auto_examples"
uv run --no-sync make -C docs clean html
# The gallery pages carry the paths the examples printed; rewrite them
# and render the HTML again from the rewritten pages.
uv run --no-sync python docs/normalise_gallery.py \
    --root "$DNNDATASETS_EXAMPLE_DIR"
# An incremental build keeps the terms of the first pass in
# searchindex.js, account paths among them, so the second pass starts
# from an empty docs/build. `clean` leaves source/auto_examples in
# place, and sphinx-gallery skips every example whose source matches
# the checksum stored there, so no example runs a second time.
uv run --no-sync make -C docs clean html
