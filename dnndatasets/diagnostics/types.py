"""Dataclasses returned by the diagnostics runners and filters."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence, Union

import numpy as np


@dataclass
class DatasetDiagnostics:
    """Per-image and per-class pixel-level statistics for one dataset.

    Attributes
    ----------
    name : str
        Human-readable dataset identifier.
    n_images : int
        Number of images the diagnostics were computed on (equals
        ``sample_size`` when subsampling was requested).
    n_classes : int
        Number of classes represented in the sample.
    paths : sequence of pathlib.Path, length ``n_images``
        Absolute paths of the images the diagnostics were computed on.
        Kept alongside so :mod:`~dnndatasets.diagnostics.filters` can
        return the surviving image list without needing the original
        source.
    resolutions_w : np.ndarray, shape (n_images,)
        Native image widths in pixels.
    resolutions_h : np.ndarray, shape (n_images,)
        Native image heights in pixels.
    file_sizes_kb : np.ndarray, shape (n_images,)
        On-disk file sizes in kilobytes.
    channel_means : np.ndarray, shape (n_images, 3)
        Per-channel pixel means in the ``[0, 255]`` range.
    sharpness : np.ndarray, shape (n_images,)
        Laplacian variance per image (higher = sharper).
    class_labels : np.ndarray, shape (n_images,)
        Integer class label per image.
    class_populations : np.ndarray, shape (n_classes,)
        Number of sampled images per class.
    """

    name: str
    n_images: int
    n_classes: int
    paths: Sequence[Path]
    resolutions_w: np.ndarray
    resolutions_h: np.ndarray
    file_sizes_kb: np.ndarray
    channel_means: np.ndarray
    sharpness: np.ndarray
    class_labels: np.ndarray
    class_populations: np.ndarray

    def summary(self) -> Dict[str, Any]:
        """Return a JSON-safe descriptive summary of the diagnostics.

        Includes means, extrema and standard deviations for each
        per-image scalar; the underlying arrays stay on the object.
        """
        return {
            "name": self.name,
            "n_images": int(self.n_images),
            "n_classes": int(self.n_classes),
            "resolution": {
                "mean_w": float(self.resolutions_w.mean()),
                "mean_h": float(self.resolutions_h.mean()),
                "min_w": int(self.resolutions_w.min()),
                "min_h": int(self.resolutions_h.min()),
                "max_w": int(self.resolutions_w.max()),
                "max_h": int(self.resolutions_h.max()),
            },
            "file_size_kb": {
                "mean": float(self.file_sizes_kb.mean()),
                "std": float(self.file_sizes_kb.std()),
                "min": float(self.file_sizes_kb.min()),
                "max": float(self.file_sizes_kb.max()),
            },
            "channel_means": {
                "R": float(self.channel_means[:, 0].mean()),
                "G": float(self.channel_means[:, 1].mean()),
                "B": float(self.channel_means[:, 2].mean()),
            },
            "sharpness": {
                "mean": float(self.sharpness.mean()),
                "std": float(self.sharpness.std()),
                "min": float(self.sharpness.min()),
                "max": float(self.sharpness.max()),
            },
            "class_populations": {
                "min": int(self.class_populations.min()),
                "max": int(self.class_populations.max()),
                "mean": float(self.class_populations.mean()),
            },
        }


@dataclass
class DatasetComparison:
    """Container for diagnostics across two or more datasets.

    Attributes
    ----------
    diagnostics : dict[str, DatasetDiagnostics]
        Mapping of dataset name to its
        :class:`DatasetDiagnostics`.
    """

    diagnostics: Dict[str, "DatasetDiagnostics"]

    def summary(self) -> Dict[str, Any]:
        """Return per-dataset summaries as a JSON-safe mapping."""
        return {
            name: diag.summary() for name, diag in self.diagnostics.items()
        }

    def to_json(self, path: Union[str, Path]) -> None:
        """Serialise :meth:`summary` to ``path`` as pretty-printed JSON."""
        Path(path).write_text(json.dumps(self.summary(), indent=2))


@dataclass
class FilterResult:
    """Result of applying a diagnostic-derived filter to a dataset.

    Attributes
    ----------
    paths : sequence of pathlib.Path
        Retained image paths after filtering.
    labels : np.ndarray, shape (len(paths),)
        Class labels for the retained images.
    kept_mask : np.ndarray, shape (n_original,)
        Boolean mask indicating which entries of the pre-filter dataset
        survived.
    dropped_summary : dict
        Mapping of drop reason to count.
    """

    paths: Sequence[Path]
    labels: np.ndarray
    kept_mask: np.ndarray
    dropped_summary: Dict[str, Any]
