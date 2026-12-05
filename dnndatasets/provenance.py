"""The record of how a stimulus set was constructed.

A stimulus set is reproducible when its description says what was asked
for, not only what came back: which classes and how they were chosen,
how many items per class, which splits and where each one's items
were read from, what was excluded, and under which seed. A record
that lists the resulting classes alone cannot be re-executed.

:func:`subset_info` names its fields in the capitalised style of the
surrounding metadata, and goes into ``dataset_description.json`` under
``SubsetInfo``. :func:`generated_by` keeps the Python parameter names
verbatim, so the configuration in the record names the keyword
arguments a caller passes.
"""

import dataclasses
import importlib.metadata
import importlib.util
from typing import Any, Dict, List, Optional, Sequence

CODE_URL = "https://github.com/VCCN-lab/dnndatasets"

# Configuration attribute paired with the name it is recorded under.
# Anything left unset is left out, so a record shows the specification
# that was given.
SPECIFICATION_FIELDS = (
    ("category_selection_mode", "SelectionMode"),
    ("random_seed", "RandomSeed"),
    ("num_categories", "NumCategories"),
    # DigiFace selects identities, and
    # the count is the defining parameter of that selection.
    ("num_identities", "NumIdentities"),
    ("files_per_category", "FilesPerCategory"),
    ("files_per_supercategory", "FilesPerSupercategory"),
    ("num_classes", "NumClasses"),
    ("clips_per_class", "ClipsPerClass"),
    ("sample_fraction", "SampleFraction"),
    ("total_files", "TotalFiles"),
    ("split", "Split"),
    ("splits", "Splits"),
    ("split_ratios", "SplitRatios"),
    ("folds", "Folds"),
    ("categories", "Categories"),
    ("classes", "Classes"),
    ("category_ids", "CategoryIds"),
    ("category_names", "CategoryNames"),
    ("semantic_categories", "SemanticCategories"),
    ("supercategories", "Supercategories"),
    ("parent_category", "ParentCategory"),
    ("max_depth", "MaxDepth"),
    ("exclude_categories", "ExcludeCategories"),
    ("exclude_content_types", "ExcludeContentTypes"),
    ("minimize_overlap", "MinimizeOverlap"),
    ("exclude_existing_dataset", "ExcludedDataset"),
    ("exclude_items_from", "ExcludedItemsFrom"),
    ("streaming", "Streaming"),
)


UNKNOWN_VERSION = "0+unknown"


def package_version() -> str:
    """Return the version of the package that is running.

    Distribution metadata first, then the version setuptools-scm writes
    at build time. A clone that was never installed has neither, and
    the version is recorded as unknown.
    """
    if importlib.util.find_spec("dnndatasets") is not None:
        installed = _installed_version()
        if installed:
            return installed

    built = _built_version()
    return built or UNKNOWN_VERSION


def _installed_version() -> Optional[str]:
    """Return the version from distribution metadata, if any."""
    distributions = importlib.metadata.packages_distributions()
    if "dnndatasets" not in distributions:
        return None
    return importlib.metadata.version("dnndatasets")


def _built_version() -> Optional[str]:
    """Return the version written at build time, if it is present."""
    if importlib.util.find_spec("dnndatasets._version") is None:
        return None
    from ._version import version

    return version


def _split_origin(
    subset_config: Any,
    source_splits: Optional[Sequence[str]],
    constructed_splits: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Where each requested split came from.

    For a source that publishes splits, ``split_ratios`` sets a
    per-class ceiling on each, so a split the source publishes is the
    source's own however the ceilings were set.

    A split is recorded as constructed only where the download reports
    cutting it, through ``constructed_splits``. A requested split that
    is neither published nor reported as cut gets no entry.
    """
    published = tuple(source_splits or ())
    cut = tuple(constructed_splits or ())
    requested = getattr(subset_config, "splits", None)
    if (not published and not cut) or not requested:
        return {}

    if isinstance(requested, str):
        requested = [requested]

    constructed = (
        "constructed:ratio"
        if getattr(subset_config, "split_ratios", None)
        else "constructed"
    )
    origin = {}
    for name in requested:
        if name in published:
            origin[name] = f"source:{name}"
        elif name in cut:
            origin[name] = constructed
    return origin


def subset_info(
    subset_config: Any,
    resolved_categories: Optional[Sequence[Any]] = None,
    source_splits: Optional[Sequence[str]] = None,
    item_selection: Optional[str] = None,
    constructed_splits: Optional[Sequence[str]] = None,
    excluded_items: Optional[int] = None,
) -> Dict[str, Any]:
    """Describe the specification a stimulus set was built from.

    Parameters
    ----------
    subset_config
        The configuration that was resolved.
    resolved_categories : sequence, optional
        The categories the selection produced, recorded alongside the
        query that produced them. Integer labels are recorded under
        ``CategoryIds`` and names under ``CategoryNames``: HMDB51 and
        UCF101 are selected by the name of a directory inside the
        archive, which identifies nothing outside it.
    item_selection : str, optional
        How the items of each class were chosen: ``"seeded"`` where
        they were drawn under ``random_seed``, ``"source-order"``
        where they are the first the source yielded. The two are not
        the same set and neither rebuilds the other, so a caller that
        does not say makes no claim. Reported by the code that made
        the selection.
    source_splits : sequence of str, optional
        The split names the source publishes, from
        ``DatasetInfo.available_splits`` where
        ``has_predefined_splits`` is set.
    excluded_items : int, optional
        How many items this download was told to leave out, read out
        of the set named by ``exclude_items_from``. Reported by the
        code that read them, as ``item_selection`` is.
    constructed_splits : sequence of str, optional
        The splits this download cut from the source's pool, reported
        by the code that cut them. ``SplitOrigin`` names each
        requested split as the source's own or as constructed here; a
        split that is neither gets no entry, and without either
        argument no such record is written.

    Returns
    -------
    dict
        The ``SubsetInfo`` section of ``dataset_description.json``.
    """
    record = _specification_record(subset_config)
    origin = _split_origin(subset_config, source_splits, constructed_splits)
    if origin:
        record["SplitOrigin"] = origin
    if item_selection:
        record["ItemSelection"] = item_selection
    if excluded_items is not None:
        record["ExcludedItems"] = excluded_items
    if resolved_categories is not None:
        record.update(_category_record(resolved_categories))
    return record


def _specification_record(subset_config: Any) -> Dict[str, Any]:
    """Return the set fields of ``SPECIFICATION_FIELDS`` by record name.

    Parameters
    ----------
    subset_config
        The configuration that was resolved.

    Returns
    -------
    dict
        Each configured attribute that is not None, under its name in
        ``SubsetInfo``.
    """
    record: Dict[str, Any] = {}
    for attribute, name in SPECIFICATION_FIELDS:
        value = getattr(subset_config, attribute, None)
        if value is not None:
            record[name] = value
    return record


def _category_record(resolved_categories: Sequence[Any]) -> Dict[str, Any]:
    """Return the resolved categories under ``CategoryIds`` or names.

    Parameters
    ----------
    resolved_categories : sequence
        The categories the selection produced.

    Returns
    -------
    dict
        One entry: ``CategoryIds`` when every value is an integer,
        ``CategoryNames`` otherwise.
    """
    resolved = list(resolved_categories)
    identifiers = all(isinstance(value, int) for value in resolved)
    return {"CategoryIds" if identifiers else "CategoryNames": resolved}


def generated_by(subset_config: Any) -> List[Dict[str, Any]]:
    """Describe the software and configuration that produced a set.

    The configuration is recorded under the names its own class uses,
    so that it can be passed back as keyword arguments.
    """
    configuration = (
        dataclasses.asdict(subset_config)
        if dataclasses.is_dataclass(subset_config)
        else dict(vars(subset_config))
    )
    return [
        {
            "Name": "DNNDatasets",
            "Version": package_version(),
            "CodeURL": CODE_URL,
            "ConfigurationClass": type(subset_config).__name__,
            "Configuration": configuration,
        }
    ]
