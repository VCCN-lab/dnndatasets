"""Filters over :class:`DatasetDiagnostics`.

Each filter consumes a :class:`DatasetDiagnostics` (or two, for the
matching filter) and returns a :class:`FilterResult` with the kept
paths, kept labels, a boolean mask over the original entries, and a
per-reason drop summary. The mask indexes the diagnostics it was
computed from, so several filters can be combined before anything is
read.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from dnndatasets.diagnostics.types import DatasetDiagnostics, FilterResult

_PROPERTY_MAP = {
    "resolution_w": "resolutions_w",
    "resolution_h": "resolutions_h",
    "file_size_kb": "file_sizes_kb",
    "sharpness": "sharpness",
}


def _filter_result_from_mask(
    diagnostics: DatasetDiagnostics,
    kept_mask: np.ndarray,
    dropped_summary: Dict[str, Any],
) -> FilterResult:
    """Assemble a :class:`FilterResult` from a boolean mask."""
    kept_paths = [
        Path(p) for p, keep in zip(diagnostics.paths, kept_mask) if keep
    ]
    return FilterResult(
        paths=kept_paths,
        labels=diagnostics.class_labels[kept_mask].copy(),
        kept_mask=kept_mask,
        dropped_summary=dropped_summary,
    )


def filter_classes_by_population(
    diagnostics: DatasetDiagnostics,
    *,
    min_images: int,
) -> FilterResult:
    """Drop images belonging to classes with fewer than ``min_images``.

    Parameters
    ----------
    diagnostics : DatasetDiagnostics
    min_images : int
        Minimum number of sampled images a class must have to survive.

    Returns
    -------
    FilterResult
    """
    keep_class_mask = diagnostics.class_populations >= min_images
    kept_mask = keep_class_mask[diagnostics.class_labels]
    dropped_summary = {
        "classes_below_min": int((~keep_class_mask).sum()),
        "images_dropped": int((~kept_mask).sum()),
    }
    return _filter_result_from_mask(diagnostics, kept_mask, dropped_summary)


def filter_images_by_quality(
    diagnostics: DatasetDiagnostics,
    *,
    min_resolution: Optional[Tuple[int, int]] = None,
    min_file_size_kb: Optional[float] = None,
    min_sharpness_percentile: Optional[float] = None,
) -> FilterResult:
    """Drop images that fail any of the requested per-image thresholds.

    Parameters
    ----------
    diagnostics : DatasetDiagnostics
    min_resolution : (int, int), optional
        ``(min_w, min_h)`` pixel thresholds; images with either
        dimension below the corresponding threshold are dropped.
    min_file_size_kb : float, optional
        Drop images below this on-disk size (in KB).
    min_sharpness_percentile : float in [0, 100], optional
        Drop images whose sharpness lies below the given percentile of
        this dataset's sharpness distribution.

    Returns
    -------
    FilterResult
    """
    n = diagnostics.n_images
    kept_mask = np.ones(n, dtype=bool)
    dropped: Dict[str, Any] = {}
    if min_resolution is not None:
        min_w, min_h = min_resolution
        pass_mask = (diagnostics.resolutions_w >= min_w) & (
            diagnostics.resolutions_h >= min_h
        )
        dropped["below_min_resolution"] = int((~pass_mask).sum())
        kept_mask &= pass_mask
    if min_file_size_kb is not None:
        pass_mask = diagnostics.file_sizes_kb >= min_file_size_kb
        dropped["below_min_file_size"] = int((~pass_mask).sum())
        kept_mask &= pass_mask
    if min_sharpness_percentile is not None:
        threshold = float(
            np.percentile(diagnostics.sharpness, min_sharpness_percentile)
        )
        pass_mask = diagnostics.sharpness >= threshold
        dropped["below_sharpness_percentile"] = int((~pass_mask).sum())
        kept_mask &= pass_mask
    dropped["images_dropped"] = int((~kept_mask).sum())
    return _filter_result_from_mask(diagnostics, kept_mask, dropped)


def _downsample_larger(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly downsample the larger of the two arrays to match sizes.

    Returns boolean masks over each input.
    """
    rng = np.random.default_rng(seed)
    n_a, n_b = a_vals.size, b_vals.size
    a_mask = np.ones(n_a, dtype=bool)
    b_mask = np.ones(n_b, dtype=bool)
    if n_a > n_b:
        kept = rng.choice(n_a, size=n_b, replace=False)
        a_mask[:] = False
        a_mask[kept] = True
    elif n_b > n_a:
        kept = rng.choice(n_b, size=n_a, replace=False)
        b_mask[:] = False
        b_mask[kept] = True
    return a_mask, b_mask


def _match_bins(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_bins: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Match two 1-D property distributions bin-by-bin.

    Uses a shared ``n_bins`` histogram over the concatenated values;
    within each bin, downsamples both datasets to the per-bin minimum
    count.  Returns boolean masks over each input.
    """
    rng = np.random.default_rng(seed)
    edges = np.histogram_bin_edges(
        np.concatenate([a_vals, b_vals]),
        bins=n_bins,
    )
    a_mask = np.zeros(a_vals.size, dtype=bool)
    b_mask = np.zeros(b_vals.size, dtype=bool)
    last_bin = len(edges) - 2
    for i in range(len(edges) - 1):
        left, right = edges[i], edges[i + 1]
        if i == last_bin:
            a_in = np.flatnonzero((a_vals >= left) & (a_vals <= right))
            b_in = np.flatnonzero((b_vals >= left) & (b_vals <= right))
        else:
            a_in = np.flatnonzero((a_vals >= left) & (a_vals < right))
            b_in = np.flatnonzero((b_vals >= left) & (b_vals < right))
        target = min(a_in.size, b_in.size)
        if target == 0:
            continue
        a_keep = rng.choice(a_in, size=target, replace=False)
        b_keep = rng.choice(b_in, size=target, replace=False)
        a_mask[a_keep] = True
        b_mask[b_keep] = True
    return a_mask, b_mask


def match_datasets_by_property(
    diagnostics_a: DatasetDiagnostics,
    diagnostics_b: DatasetDiagnostics,
    *,
    property: str,
    method: str = "downsample_larger",
    n_bins: int = 10,
    seed: int = 42,
) -> Dict[str, FilterResult]:
    """Match two datasets on the distribution of a per-image property.

    Parameters
    ----------
    diagnostics_a, diagnostics_b : DatasetDiagnostics
    property : {"resolution_w", "resolution_h", "file_size_kb", "sharpness"}
        Per-image property to match on.
    method : {"downsample_larger", "match_bins"}
        Default ``"downsample_larger"``.
        ``"downsample_larger"`` random-samples the larger dataset down
        to the smaller's size (property choice is ignored for the
        sampling itself; the property is still validated).
        ``"match_bins"`` histograms both distributions into ``n_bins``
        shared bins and downsamples both to the per-bin minimum count.
    n_bins : int, default 10
        Number of shared bins for the ``"match_bins"`` method.
    seed : int, default 42
        Seed for the random subsampling.

    Returns
    -------
    dict
        Mapping of dataset name to :class:`FilterResult`.
    """
    if property not in _PROPERTY_MAP:
        raise ValueError(
            f"property must be one of {sorted(_PROPERTY_MAP)}; "
            f"got {property!r}"
        )
    attr = _PROPERTY_MAP[property]
    a_vals = np.asarray(getattr(diagnostics_a, attr))
    b_vals = np.asarray(getattr(diagnostics_b, attr))
    a_mask, b_mask = _matching_masks(a_vals, b_vals, method, n_bins, seed)
    return {
        diagnostics_a.name: _matched_result(
            diagnostics_a, a_mask, property, method
        ),
        diagnostics_b.name: _matched_result(
            diagnostics_b, b_mask, property, method
        ),
    }


def _matching_masks(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    method: str,
    n_bins: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the keep masks of both datasets for a matching method.

    Raises
    ------
    ValueError
        If ``method`` is neither ``"downsample_larger"`` nor
        ``"match_bins"``.
    """
    if method == "downsample_larger":
        return _downsample_larger(a_vals, b_vals, seed)
    if method == "match_bins":
        return _match_bins(a_vals, b_vals, n_bins, seed)
    raise ValueError(
        "method must be 'downsample_larger' or 'match_bins'; "
        f"got {method!r}"
    )


def _matched_result(
    diagnostics: DatasetDiagnostics,
    mask: np.ndarray,
    property: str,
    method: str,
) -> FilterResult:
    """Build one dataset's :class:`FilterResult` of a property match."""
    return _filter_result_from_mask(
        diagnostics,
        mask,
        {
            "matched_on": property,
            "method": method,
            "images_dropped": int((~mask).sum()),
        },
    )
