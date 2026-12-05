"""Per-class population counts used by :mod:`dnndatasets.diagnostics`."""

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

_DEFAULT_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


def compute_class_populations(labels: Sequence[int]) -> np.ndarray:
    """Return per-class image counts for a flat sequence of labels.

    Classes that fall between ``0`` and ``labels.max()`` but are not
    present in ``labels`` are reported as ``0``.

    Parameters
    ----------
    labels : sequence of int
        Per-image class-index labels.

    Returns
    -------
    np.ndarray, shape (labels.max() + 1,)
        Number of images assigned to each class label.  Empty array if
        ``labels`` is empty.
    """
    arr = np.asarray(labels)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    n_classes = int(arr.max()) + 1
    return np.bincount(arr, minlength=n_classes).astype(np.int64)


def compute_pool_populations(
    root: Path,
    class_names: Iterable[str],
    *,
    image_exts: Optional[Iterable[str]] = None,
) -> np.ndarray:
    """Count image files per class under ``root/<class_name>/``.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing one subdirectory per class.
    class_names : iterable of str
        Class-subdir names, in the order the counts should be returned.
    image_exts : iterable of str, optional
        Extensions to treat as image files (default: ``.jpg``, ``.jpeg``,
        ``.png``, ``.bmp``).  Comparison is case-insensitive.

    Returns
    -------
    np.ndarray, shape (len(class_names),)
        Number of image files in each class subdir.  Zero for
        subdirectories that do not exist.
    """
    root = Path(root)
    class_names = list(class_names)
    exts = (
        frozenset(e.lower() for e in image_exts)
        if image_exts is not None
        else _DEFAULT_IMAGE_EXTS
    )
    counts = np.zeros(len(class_names), dtype=np.int64)
    for idx, name in enumerate(class_names):
        cls_dir = root / name
        if not cls_dir.is_dir():
            continue
        counts[idx] = sum(
            1
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        )
    return counts
