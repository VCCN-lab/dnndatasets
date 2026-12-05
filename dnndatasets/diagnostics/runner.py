"""Compose per-image + per-class diagnostics for one or more datasets."""

from pathlib import Path
from typing import (
    Any,
    Dict,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from dnndatasets.data_loaders import DNNDatasetLoader
from dnndatasets.diagnostics.class_population import (
    compute_class_populations,
)
from dnndatasets.diagnostics.image_stats import compute_image_stats
from dnndatasets.diagnostics.types import (
    DatasetComparison,
    DatasetDiagnostics,
)

SourceSpec = Union[
    DNNDatasetLoader,
    str,
    Path,
    Tuple[Sequence[Any], Sequence[int]],
]


def _resolve_dnn_loader(
    source: DNNDatasetLoader,
    split: str,
    name: Optional[str],
) -> Tuple[list, np.ndarray, str]:
    """Extract paths + integer labels + name from a ``DNNDatasetLoader``."""
    paths = [Path(p) for p in source.get_image_paths(split)]
    raw_labels = source.get_labels(split)
    mapping = source.get_label_mapping(split)
    labels = np.asarray([mapping[lbl] for lbl in raw_labels], dtype=np.int64)
    return paths, labels, name or source.dataset_dir.name


def _resolve_class_dir_tree(
    root: Path,
    name: Optional[str],
) -> Tuple[list, np.ndarray, str]:
    """Enumerate an ``<root>/<class>/<image>`` layout as paths + labels."""
    if not root.is_dir():
        raise FileNotFoundError(f"source path is not a directory: {root}")
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    paths: list = []
    labels: list = []
    for idx, cls_dir in enumerate(class_dirs):
        for img in sorted(cls_dir.iterdir()):
            if img.is_file():
                paths.append(img)
                labels.append(idx)
    return paths, np.asarray(labels, dtype=np.int64), name or root.name


def _resolve_paths_labels_tuple(
    source: Tuple[Sequence[Any], Sequence[int]],
    name: Optional[str],
) -> Tuple[list, np.ndarray, str]:
    """Return the paths, integer labels and name of a (paths, labels)
    pair.
    """
    paths_in, labels_in = source
    paths = [Path(p) for p in paths_in]
    labels = np.asarray(labels_in, dtype=np.int64)
    return paths, labels, name or "dataset"


def _resolve_source(
    source: SourceSpec,
    split: str,
    name: Optional[str],
) -> Tuple[list, np.ndarray, str]:
    """Return the paths, labels and name of a loader, a class-directory
    tree or a (paths, labels) pair.
    """
    if isinstance(source, DNNDatasetLoader):
        return _resolve_dnn_loader(source, split, name)
    if isinstance(source, (str, Path)):
        return _resolve_class_dir_tree(Path(source), name)
    return _resolve_paths_labels_tuple(source, name)


def run_diagnostics(
    source: SourceSpec,
    *,
    split: str = "train",
    name: Optional[str] = None,
    sample_size: Optional[int] = None,
    seed: int = 42,
) -> DatasetDiagnostics:
    """Compute pixel-level and per-class diagnostics for a single dataset.

    Parameters
    ----------
    source : DNNDatasetLoader, path-like or tuple
        The dataset to diagnose.  ``DNNDatasetLoader`` uses
        :meth:`~dnndatasets.data_loaders.DNNDatasetLoader.get_image_paths`
        and
        :meth:`~dnndatasets.data_loaders.DNNDatasetLoader.get_label_mapping`.
        A path is treated as the root of an
        ``<root>/<class>/<image>`` tree.  A ``(paths, labels)`` tuple is
        used verbatim.
    split : str, default ``"train"``
        Split name; only used for the ``DNNDatasetLoader`` source.
    name : str, optional
        Human-readable dataset identifier.  Defaults to the source's
        ``dataset_dir.name`` (``DNNDatasetLoader``), the directory's
        ``.name`` (path source), or ``"dataset"`` (tuple source).
    sample_size : int, optional
        If given and smaller than the resolved number of images,
        uniformly subsample this many (paths, labels) pairs.
    seed : int, default 42
        Seed used for both this runner's subsampling and the underlying
        :func:`~dnndatasets.diagnostics.image_stats.compute_image_stats`
        call.

    Returns
    -------
    DatasetDiagnostics
    """
    paths, labels, resolved_name = _resolve_source(source, split, name)
    if sample_size is not None and sample_size < len(paths):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=sample_size, replace=False)
        idx.sort()
        paths = [paths[i] for i in idx]
        labels = labels[idx]
    stats = compute_image_stats(paths, sample_size=None, seed=seed)
    class_populations = compute_class_populations(labels)
    return DatasetDiagnostics(
        name=resolved_name,
        n_images=len(paths),
        n_classes=int(class_populations.size),
        paths=paths,
        resolutions_w=stats["resolutions_w"],
        resolutions_h=stats["resolutions_h"],
        file_sizes_kb=stats["file_sizes_kb"],
        channel_means=stats["channel_means"],
        sharpness=stats["sharpness"],
        class_labels=labels,
        class_populations=class_populations,
    )


def compare_datasets(
    sources: Dict[str, SourceSpec],
    **kwargs: Any,
) -> DatasetComparison:
    """Run :func:`run_diagnostics` on every source and return a comparison.

    Parameters
    ----------
    sources : dict
        Mapping of dataset name to source spec.  Each key becomes the
        resulting :class:`DatasetDiagnostics`'s ``name``.
    **kwargs
        Forwarded to :func:`run_diagnostics` (``split``, ``sample_size``,
        ``seed``).  ``name`` is set per-source from the dict key and
        must not be passed here.

    Returns
    -------
    DatasetComparison
    """
    if "name" in kwargs:
        raise TypeError(
            "compare_datasets sets name from the sources dict key; "
            "do not pass name= as a keyword"
        )
    diagnostics = {
        key: run_diagnostics(source, name=key, **kwargs)
        for key, source in sources.items()
    }
    return DatasetComparison(diagnostics=diagnostics)
