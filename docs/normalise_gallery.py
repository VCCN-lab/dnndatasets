"""Rewrite the paths a gallery build wrote into its pages.

A page carries what its example printed, and a download prints where it
put the data, so a built gallery names the account that built it. The
examples' own prints are a minority of those lines: most come from the
downloader's progress line and from the citation writer, both of which
print absolute paths.

Nothing is deleted. Each path becomes a marked placeholder, so a reader
still sees the shape of the output, where a warning came from, and that
a version was recorded.

The per-run directory and the commit in the version string change on
every build; collapsing them lets one gallery rebuild be diffed
against the last.

Run after ``make html`` and before committing, then build again so the
HTML is rendered from the rewritten pages. ``docs/README.md`` gives the
sequence. The pass is idempotent.

Usage::

    normalise_gallery.py [<gallery directory>] [--root <example dir>]
"""

import argparse
import os
import re
from pathlib import Path

DEFAULT_GALLERY = Path(__file__).resolve().parent / "source" / "auto_examples"
DEFAULT_ROOT = Path.home() / ".cache" / "dnndatasets"
SUFFIXES = (".rst", ".ipynb", ".py", ".json", ".txt")

# A path is rewritten only where one starts: a URL such as
# https://example.org/data/esc50.zip carries the same characters in
# the middle of a word, and a source's own address is documentation.
BOUNDARY = r"(?<![\w.:/-])"

# Everything after site-packages is what a reader needs; what comes
# before it names the account that ran the build.
ENVIRONMENT = (re.compile(r"/[^\s:,'\"]*/site-packages/"),
               "<env>/site-packages/")

# setuptools-scm appends the commit it built from, which changes with
# every commit and identifies the clone.
COMMIT = (re.compile(r"\+g[0-9a-f]{7,}(?:\.d\d{8})?"), "+g<commit>")

ACCOUNT = (
    (re.compile(BOUNDARY + r"/home/[^/\s:,'\"]+"), "<home>"),
    (re.compile(BOUNDARY + r"/(?:data|raid|scratch)/[^/\s:,'\"]+"),
     "<scratch>"),
)


def run_directory_rule(root):
    """Collapse the directory one run of one example wrote into.

    Each run gets a directory of its own under ``root``, named with a
    random token, so the token says nothing to a reader and differs on
    every build. What follows it is the stimulus set's own name.
    """
    return (
        re.compile(BOUNDARY + re.escape(str(root)) + r"/[^/\s:,'\"]+"),
        "<data>",
    )


def rules(root):
    """The substitutions, most specific first."""
    return (run_directory_rule(root), ENVIRONMENT, COMMIT) + ACCOUNT


def normalise(text, root):
    """Return ``text`` with every local path replaced."""
    for pattern, replacement in rules(root):
        text = pattern.sub(replacement, text)
    return text


def pages(gallery):
    """The generated files a reader sees."""
    return sorted(
        path
        for path in gallery.rglob("*")
        if path.is_file() and path.suffix in SUFFIXES
    )


def main():
    """Rewrite every page of the gallery and report what changed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gallery", nargs="?", type=Path, default=DEFAULT_GALLERY,
        help="the generated gallery directory",
    )
    parser.add_argument(
        "--root", type=Path,
        default=Path(
            os.environ.get("DNNDATASETS_EXAMPLE_DIR", DEFAULT_ROOT)
        ),
        help="the directory the examples downloaded into",
    )
    arguments = parser.parse_args()

    if not arguments.gallery.is_dir():
        raise SystemExit(f"no gallery at {arguments.gallery}")

    changed = []
    for path in pages(arguments.gallery):
        before = path.read_text()
        after = normalise(before, arguments.root)
        if after != before:
            path.write_text(after)
            changed.append(path.name)

    print(f"root: {arguments.root}")
    print(f"pages read: {len(pages(arguments.gallery))}")
    print(f"pages rewritten: {len(changed)}")
    for name in changed:
        print(f"  {name}")


if __name__ == "__main__":
    main()
