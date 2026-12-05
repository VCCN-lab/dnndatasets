# Building the documentation

```bash
export DNNDATASETS_EXAMPLE_DIR=/path/with/space   # optional
rm -rf build source/auto_examples
uv run --no-sync make html
uv run --no-sync python normalise_gallery.py
uv run --no-sync make clean html
```

The build runs in three steps.

**Removing `source/auto_examples` first.** sphinx-gallery re-executes an
example only when that example's own source changes. Removing the
generated gallery runs every example against the current library. The
generated gallery is tracked, so what the rebuild changes shows up in
`git diff`.

**`normalise_gallery.py`.** A page carries what its example printed, and
a download prints where it put the data, so a built gallery names the
account that built it. Most of those lines come from the downloader's
progress line and from the citation writer, which print absolute
paths; the pass rewrites them, which keeps the account out of the
published pages. The same pass collapses the
per-run directory name and the commit in the version string, both of
which change on every build, so one rebuild can be diffed against the
last.

**Building a second time.** The pass rewrites the generated `.rst`
after Sphinx has rendered it. The second build renders the HTML from
the rewritten pages. It starts from an empty `build/`: an incremental
build keeps the first pass's terms in `searchindex.js`, account paths
among them. `make clean` removes `build/` and leaves
`source/auto_examples` in place, and sphinx-gallery skips every example
whose source matches the checksum stored there, so the second build
re-executes nothing.

## Example downloads

Each example writes under `DNNDATASETS_EXAMPLE_DIR`, or under
`~/.cache/dnndatasets` where that is unset. The examples that
download create a directory per run; a download does not write into a
directory that already holds a stimulus set. Nothing is
removed afterwards, so clear that directory between builds if the
accumulation matters; the whole gallery is about 26 MB per build.

Warnings are errors (`SPHINXOPTS = -W`), and an example that raises
fails the build (`abort_on_example_error`).
