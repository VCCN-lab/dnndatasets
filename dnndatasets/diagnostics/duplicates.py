"""Find the items two stimulus sets share.

Exclusion keeps two sets from holding the same *reference*, a position
or a filename in the source. Two different references can name the
same picture: a source holding an image twice, or the same image
re-encoded. Comparing references does not find such pairs.

Two measures answer different questions.
:func:`~dnndatasets.api.identical_items` reads the SHA-256 every
set's manifest carries, so identical bytes are found without opening
an image. :func:`~dnndatasets.api.near_duplicates` compares
perceptual hashes (pHash), which find the same picture at another
quality, size or encoding, where no checksum matches.
:func:`~dnndatasets.api.find_near_duplicates` reports both as one table.

Every pair is named by the ``stim_file`` the events files give, so it
can be looked at. Nothing is removed from either set.

The perceptual hash needs the ``duplicates`` extra::

    uv sync --extra duplicates
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dnndatasets.events import COMBINED, events_files

#: Largest Hamming distance between two 64-bit perceptual hashes that
#: still counts as the same picture. Zero is identical hashes, which
#: re-encoding usually preserves; a few bits allow for resizing. Every
#: pair is reported with its distance, so a caller can judge.
DEFAULT_MAX_DISTANCE = 4

#: How many rows of one set are compared against all of the other at
#: a time. A block against 25,000 stimuli is 256 x 25,000 x 8 bytes,
#: about fifty megabytes.
_BLOCK = 256

#: The number of set bits in every byte value.
_POPCOUNT = [bin(value).count("1") for value in range(256)]


def _imagehash():
    """Return ``imagehash``, reporting its absence.

    The check is skipped when the module is already loaded, since
    ``find_spec`` inspects an attribute a loaded module may not carry.
    """
    if (
        sys.modules.get("imagehash") is None
        and importlib.util.find_spec("imagehash") is None
    ):
        raise ImportError(
            "Comparing stimuli by perceptual hash requires imagehash, "
            "which is not installed. Install it with "
            "`uv sync --extra duplicates`."
        )

    import imagehash

    return imagehash


def _stimuli_of(dataset_dir: Any) -> List[str]:
    """The stimuli a set holds, as its events files name them."""
    from dnndatasets.data_loaders import DNNDatasetLoader

    root = Path(dataset_dir)
    loader = DNNDatasetLoader(root)
    found: List[str] = []
    for path in events_files(root):
        split = (
            "all"
            if path.name == COMBINED
            else path.name[len("events_") : -len(".tsv")]
        )
        found.extend(loader.load_events(split)["stim_file"])
    return found


def perceptual_hashes(dataset_dir: Any) -> Dict[str, Any]:
    """Hash every stimulus a set names, keyed by its ``stim_file``.

    The events files say what the set holds, so a stray file in the
    tree is not hashed.

    Raises
    ------
    ImportError
        If the ``duplicates`` extra is not installed.
    """
    imagehash = _imagehash()
    from PIL import Image

    root = Path(dataset_dir)
    return {
        relative: imagehash.phash(Image.open(root / relative))
        for relative in _stimuli_of(root)
    }


def _stimulus_digests(dataset_dir: Any) -> Dict[str, str]:
    """The manifest's digest for each of a set's stimuli, digest first.

    Raises
    ------
    ValueError
        If the set carries no manifest.
    """
    from dnndatasets.checksums import read_manifest

    manifest = read_manifest(dataset_dir)
    stimuli = set(_stimuli_of(dataset_dir))
    return {
        entry.sha256: relative
        for relative, entry in manifest.items()
        if relative in stimuli
    }


def identical_items(first: Any, second: Any) -> List[Tuple[str, str]]:
    """Pairs of stimuli whose bytes are the same.

    Read from the manifests, not from the images.

    Raises
    ------
    ValueError
        If either set carries no manifest.
    """
    left = _stimulus_digests(first)
    right = _stimulus_digests(second)
    return [
        (left[digest], right[digest])
        for digest in sorted(set(left) & set(right))
    ]


def _packed(hashes: Dict[str, Any]):
    """The hashes packed eight bits to a byte, one row per stimulus."""
    import numpy as np

    names = list(hashes)
    if not names:
        return names, np.zeros((0, 8), dtype=np.uint8)
    bits = np.stack(
        [hashes[name].hash.reshape(-1).astype(np.uint8) for name in names]
    )
    return names, np.packbits(bits, axis=1)


def hash_distances_within(
    left: Dict[str, Any],
    right: Dict[str, Any],
    max_distance: int,
) -> List[Tuple[str, str, int]]:
    """Every pair of hashes within ``max_distance`` bits, closest first.

    Compared a block of rows at a time: two sets of this size compared
    pair by pair are minutes each, and the whole product at once does
    not fit in memory.
    """
    import numpy as np

    left_names, left_bits = _packed(left)
    right_names, right_bits = _packed(right)
    table = np.asarray(_POPCOUNT, dtype=np.uint8)
    found = []
    for start in range(0, len(left_names), _BLOCK):
        block = left_bits[start : start + _BLOCK]
        differing = np.bitwise_xor(block[:, None, :], right_bits[None])
        distances = table[differing].sum(axis=2, dtype=np.uint16)
        for row, column in zip(*np.nonzero(distances <= max_distance)):
            found.append(
                (
                    left_names[start + row],
                    right_names[column],
                    int(distances[row, column]),
                )
            )
    return sorted(found, key=lambda pair: (pair[2], pair[0], pair[1]))


def near_duplicates(
    first: Any,
    second: Any,
    max_distance: int = DEFAULT_MAX_DISTANCE,
) -> List[Tuple[str, str, int]]:
    """Pairs of stimuli that look the same, with their distance.

    Parameters
    ----------
    first, second : path-like
        Two stimulus sets.
    max_distance : int
        Largest Hamming distance between two perceptual hashes that
        still counts as the same picture.

    Returns
    -------
    list of (str, str, int)
        The stimulus in each set and the distance between them,
        closest first.

    Raises
    ------
    ImportError
        If the ``duplicates`` extra is not installed.
    """
    return hash_distances_within(
        perceptual_hashes(first), perceptual_hashes(second), max_distance
    )


def find_near_duplicates(
    first: Any,
    second: Any,
    max_distance: int = DEFAULT_MAX_DISTANCE,
):
    """The items two stimulus sets share, as one table.

    Parameters
    ----------
    first, second : path-like
        Two stimulus sets, each with its events files and manifest.
    max_distance : int
        Largest Hamming distance between two perceptual hashes that
        still counts as the same picture.

    Returns
    -------
    pandas.DataFrame
        One row per shared pair: ``first`` and ``second``, the
        ``stim_file`` in each set; ``distance``, the Hamming distance
        between their perceptual hashes; and ``identical``, whether
        their bytes are the same.

    Raises
    ------
    ImportError
        If the ``duplicates`` extra is not installed.
    ValueError
        If either set carries no manifest.
    """
    import pandas as pd

    identical = set(identical_items(first, second))
    rows = [
        {
            "first": left,
            "second": right,
            "distance": distance,
            "identical": (left, right) in identical,
        }
        for left, right, distance in near_duplicates(
            first, second, max_distance
        )
    ]
    return pd.DataFrame(
        rows, columns=["first", "second", "distance", "identical"]
    )
