"""
BIDS-like naming utilities for dataset organization.

This module provides functions for generating and parsing BIDS-inspired
dataset names that encode subset information in the directory structure.
"""

from pathlib import Path
from typing import Any, Dict, Optional, List, Sequence, Tuple, Union
import dataclasses
import hashlib
import json
import math
import re

#: What a key and a value are joined with, and what joins the parts.
#: A value holding either of them makes the name say something it did
#: not mean, so they are removed from values.
_SEPARATORS = re.compile(r"[^A-Za-z0-9]")


def entity_value(value: Any) -> str:
    """One value, as a directory name can carry it.

    A constructed dataset's directory name is a run of ``key-value``
    parts joined by underscores, so it reads back only if no value
    holds either separator: ``node-living_thing`` splits into
    ``node-living`` and a stray ``thing``, and the query that chose
    the classes is no longer recoverable from the path. BIDS
    restricts entity values to alphanumerics for the same reason.

    Raises
    ------
    ValueError
        If nothing is left.
    """
    kept = _SEPARATORS.sub("", str(value))
    if not kept:
        raise ValueError(
            f"{value!r} holds no characters a directory name can "
            f"carry. Pass a value with at least one letter or digit."
        )
    return kept


def split_entity(splits: Any) -> str:
    """The ``split-`` part naming the splits a set holds.

    Each split is written in full, and several are joined with ``+``
    in the order they were requested, as ``cat-`` joins categories.

    Parameters
    ----------
    splits : str or sequence of str
        One split name, or several.

    Returns
    -------
    str
        The part, e.g. ``split-train+validation``.

    Raises
    ------
    ValueError
        If no split is given.
    """
    if isinstance(splits, str):
        splits = [splits]
    if not splits:
        raise ValueError("a split- part needs at least one split to name.")
    return "split-" + "+".join(entity_value(name) for name in splits)


def category_entity(categories: Sequence[Any], named: int = 3) -> str:
    """The ``cat-`` part naming the categories a set keeps.

    The first ``named`` categories are written, joined with ``+`` in
    the order given, and any past them are counted as ``+Nmore``.

    Parameters
    ----------
    categories : sequence
        The category names or identifiers, at least one.
    named : int, optional
        How many categories are written out.

    Returns
    -------
    str
        The part, e.g. ``cat-dog+rooster`` or ``cat-a+b+c+2more``.
    """
    joined = "+".join(entity_value(name) for name in categories[:named])
    if len(categories) > named:
        joined += f"+{len(categories) - named}more"
    return f"cat-{joined}"


def fraction_entity(fraction: float) -> str:
    """The ``frac-`` part naming a sample fraction in whole percent.

    The percent is the fraction times 100, rounded to the nearest
    whole number, so 0.29 is named ``frac-29pct``.

    Returns
    -------
    str
        The part, e.g. ``frac-10pct`` for 0.1.

    Raises
    ------
    ValueError
        If the fraction is not a whole percent, such as 0.005 or
        0.125: its name would be that of the whole percent nearest it.
    """
    percent = round(fraction * 100)
    if not math.isclose(fraction * 100, percent, abs_tol=1e-9):
        raise ValueError(
            f"sample_fraction={fraction} is not a whole percent, and a "
            f"set is named by the whole percent it takes; give a "
            f"fraction in hundredths, such as 0.01 or 0.29"
        )
    return f"frac-{percent}pct"


def group_entity(groups: Any) -> str:
    """The ``group-`` part naming the semantic groups a set drew from.

    The groups are sorted, so one selection is named one way whatever
    order it was given in, and joined with ``+``.

    Parameters
    ----------
    groups : str or sequence of str
        One group name, or several.

    Returns
    -------
    str
        The part, e.g. ``group-birds+fish``.

    Raises
    ------
    ValueError
        If no group is given.
    """
    if isinstance(groups, str):
        groups = [groups]
    if not groups:
        raise ValueError("a group- part needs at least one group to name.")
    return "group-" + "+".join(sorted(entity_value(name) for name in groups))


#: Request fields naming an earlier set by its path. The request id
#: reads the set's directory name, so a request is identified alike
#: wherever the earlier set is kept.
_SET_PATH_FIELDS = ("exclude_existing_dataset", "exclude_items_from")

#: Hex digits of the request digest an ``id-`` part carries.
REQUEST_ID_LENGTH = 8


def seed_entity(seed: int) -> str:
    """The ``seed-`` part naming the seed a request was given."""
    return f"seed-{int(seed)}"


def request_fields(
    dataset: str, subset_config: Any = None, revision: Optional[str] = None
) -> Dict[str, Any]:
    """The fields a request for a set is identified by.

    Parameters
    ----------
    dataset : str
        The source dataset's name.
    subset_config : dataclass, optional
        The selection asked for. Every field holding a value is kept;
        ``split`` is left out where ``splits`` states it, and an earlier
        set given by its path is given by its directory name.
    revision : str, optional
        The source revision asked for.

    Returns
    -------
    dict
        The dataset, the revision where one was asked for, and the
        selection's fields.
    """
    fields = {"dataset": dataset}
    if revision is not None:
        fields["revision"] = revision
    if subset_config is not None:
        fields.update(_subset_fields(subset_config))
    return fields


def _subset_fields(subset_config: Any) -> Dict[str, Any]:
    """The fields of a subset configuration that hold a value."""
    fields = {
        key: value
        for key, value in dataclasses.asdict(subset_config).items()
        if value is not None
    }
    if fields.get("splits"):
        fields.pop("split", None)
    for key in _SET_PATH_FIELDS:
        if key in fields:
            fields[key] = _set_names(fields[key])
    return fields


def _set_names(paths: Union[str, Path, Sequence[str]]) -> Any:
    """The directory name of each earlier set ``paths`` gives."""
    if isinstance(paths, (str, Path)):
        return Path(paths).name
    return [Path(path).name for path in paths]


def request_id(fields: Dict[str, Any]) -> str:
    """The ``id-`` part identifying a request.

    The first eight hex digits of the SHA-256 of ``fields`` written as
    JSON with sorted keys, so one request is given one id in every run
    and on every machine.
    """
    text = json.dumps(
        fields, sort_keys=True, separators=(",", ":"), default=str
    )
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"id-{digest[:REQUEST_ID_LENGTH]}"


def request_parts(
    dataset: str, subset_config: Any = None, revision: Optional[str] = None
) -> List[str]:
    """The parts ending a set's name.

    ``seed-`` where the selection was given a seed, then the ``id-``
    of the whole request, as :func:`request_fields` states it.
    """
    parts = []
    seed = getattr(subset_config, "random_seed", None)
    if seed is not None:
        parts.append(seed_entity(seed))
    parts.append(request_id(request_fields(dataset, subset_config, revision)))
    return parts


def create_dataset_name(
    dataset: str,
    subset_start: Optional[int] = None,
    subset_end: Optional[int] = None,
    num_identities: Optional[int] = None,
    categories: Optional[List[str]] = None,
    split: Optional[Union[str, List[str]]] = None,
    prefix: str = "ds",
) -> str:
    """Create a BIDS-like dataset name with subset information.

    Parameters
    ----------
    dataset : str
        Base dataset name (e.g., 'digiface1m', 'cifar100').
    subset_start, subset_end : int, optional
        Starting and ending identity/sample ID.
    num_identities : int, optional
        Number of identities (alternative to start/end).
    categories : List[str], optional
        List of category names.
    split : str or list of str, optional
        Split name, or several in the order requested (e.g., 'train',
        or ['train', 'test']).
    prefix : str, optional
        Dataset prefix (default: 'ds').

    Returns
    -------
    str
        BIDS-like dataset name string.

    Examples:
        >>> create_dataset_name('digiface1m')
        'ds-digiface1m'

        >>> create_dataset_name('digiface1m', num_identities=2000)
        'ds-digiface1m_subset-0to2000'

        >>> create_dataset_name('digiface1m', subset_start=1000,
        ...                      subset_end=3000)
        'ds-digiface1m_subset-1000to3000'

        >>> create_dataset_name('cifar100',
        ...                      categories=['vehicles', 'animals'])
        'ds-cifar100_cat-vehicles+animals'

        >>> create_dataset_name('imagenet', split='train',
        ...                      num_identities=1000)
        'ds-imagenet_split-train_subset-0to1000'
    """
    parts = [f"{prefix}-{dataset}"]
    if split:
        parts.append(split_entity(split))
    subset = _subset_part(subset_start, subset_end, num_identities)
    if subset:
        parts.append(subset)
    if categories:
        parts.append(_category_part(categories))
    return "_".join(parts)


def _subset_part(
    subset_start: Optional[int],
    subset_end: Optional[int],
    num_identities: Optional[int],
) -> Optional[str]:
    """Return the ``subset-`` part of a dataset name, or None.

    Parameters
    ----------
    subset_start, subset_end : int or None
        Bounds of the range; both must be given to be used.
    num_identities : int or None
        Size of a range starting at 0, used without both bounds.

    Returns
    -------
    str or None
        The part, or None when no range is given.
    """
    if subset_start is not None and subset_end is not None:
        return f"subset-{subset_start}to{subset_end}"
    elif num_identities is not None:
        # Default to starting from 0
        return f"subset-0to{num_identities}"
    return None


def _category_part(categories: List[str]) -> str:
    """Return the ``cat-`` part naming up to five categories.

    Parameters
    ----------
    categories : List[str]
        Category names; any past the fifth are counted, not named.

    Returns
    -------
    str
        The part, e.g. ``cat-vehicles+animals``.
    """
    cat_str = "+".join(categories[:5])
    if len(categories) > 5:
        cat_str += f"+{len(categories)-5}more"
    return f"cat-{cat_str}"


def structural_problem(name: str) -> Optional[str]:
    """Describe what stops ``name`` being read back, or return None.

    :func:`parse_dataset_name` raises this and
    :func:`validate_dataset_name` returns it, so a caller asking
    either way is told the same thing about their name.
    """
    if "-" in name and "-" not in name.split("_")[0]:
        return (
            f"{name!r} carries components but no 'ds-' or 'dataset-' "
            "prefix, so there is no dataset name to read"
        )
    for part in name.split("_")[1:]:
        seed = part[len("seed-") :] if part.startswith("seed-") else None
        if seed is not None and not seed.isdigit():
            return f"seed {seed!r} in {name!r} is not a whole number"
        if not part.startswith("subset-"):
            continue
        span = part[len("subset-") :]
        if "to" not in span:
            continue
        start, end = span.split("to", 1)
        if not (start.isdigit() and end.isdigit()):
            return (
                f"subset range {span!r} in {name!r} is not two whole "
                "numbers separated by 'to'"
            )
    return None


def parse_dataset_name(name: str) -> Dict[str, any]:
    """
    Parse a BIDS-like dataset name into components.

    Parameters
    ----------
    name : str
        BIDS-like dataset name.

    Returns
    -------
    Dict[str, Any]
        Dictionary with parsed components.

    Examples
    --------
    >>> parse_dataset_name('ds-digiface1m_subset-0to2000')
    {'prefix': 'ds', 'dataset': 'digiface1m',
     'subset_start': 0, 'subset_end': 2000}

    >>> parse_dataset_name('ds-cifar100_cat-vehicles+animals')
    {'prefix': 'ds', 'dataset': 'cifar100',
     'categories': ['vehicles', 'animals']}

    >>> parse_dataset_name('ds-food101_split-train+test')
    {'prefix': 'ds', 'dataset': 'food101', 'splits': ['train', 'test']}
    """
    problem = structural_problem(name)
    if problem:
        raise ValueError(problem)

    result = {}

    # Extract prefix (ds, dataset) and base dataset name
    if "-" in name:
        prefix_dataset = name.split("_")[0]
        prefix, dataset = prefix_dataset.split("-", 1)
        result["prefix"] = prefix
        result["dataset"] = dataset
    else:
        # No prefix, just dataset name
        result["dataset"] = name.split("_")[0]

    # Parse remaining underscore-separated components
    parts = name.split("_")[1:]

    for part in parts:
        _parse_component(part, result)

    return result


def _parse_component(part: str, result: Dict[str, Any]) -> None:
    """Read one ``key-value`` part of a dataset name into ``result``.

    Parameters
    ----------
    part : str
        One underscore-separated part after the dataset name.
    result : Dict[str, Any]
        Parsed components, updated in place. Unknown keys are ignored.
    """
    # Parse subset range (e.g., subset-0to2000)
    if part.startswith("subset-"):
        range_str = part.replace("subset-", "")
        if "to" in range_str:
            start, end = range_str.split("to", 1)
            result["subset_start"] = int(start)
            result["subset_end"] = int(end)

    # Parse categories (e.g., cat-vehicles+animals)
    elif part.startswith("cat-"):
        cat_str = part.replace("cat-", "")
        # Remove "Xmore" suffix if present
        cat_str = re.sub(r"\+\d+more$", "", cat_str)
        result["categories"] = cat_str.split("+")

    # Parse split names (e.g., split-train+validation)
    elif part.startswith("split-"):
        result["splits"] = part[len("split-") :].split("+")

    # Parse sample fraction (e.g., frac-10pct)
    elif part.startswith("frac-"):
        frac_str = part.replace("frac-", "").replace("pct", "")
        result["sample_fraction"] = int(frac_str) / 100.0

    # Parse sample count (e.g., samples-5000)
    elif part.startswith("samples-"):
        result["num_samples"] = int(part.replace("samples-", ""))

    # Parse the seed and the request id (e.g., seed-42, id-3f9a2c1e)
    elif part.startswith("seed-"):
        result["random_seed"] = int(part[len("seed-") :])
    elif part.startswith("id-"):
        result["request_id"] = part[len("id-") :]


def validate_dataset_name(name: str) -> Tuple[bool, Optional[str]]:
    """
    Validate a BIDS-like dataset name.

    Parameters
    ----------
    name : str
        Dataset name to validate.

    Returns
    -------
    Tuple[bool, Optional[str]]
        Tuple of (is_valid, error_message).

    Examples:
        >>> validate_dataset_name('ds-digiface1m_subset-0to2000')
        (True, None)

        >>> validate_dataset_name('invalid name with spaces')
        (False, 'Dataset name cannot contain spaces')
    """
    # Check for spaces (not allowed in filenames)
    if " " in name:
        return False, "Dataset name cannot contain spaces"

    # Check for invalid characters (only alphanumeric, underscore, dash, plus)
    if not re.match(r"^[a-zA-Z0-9_\-+]+$", name):
        return False, "Dataset name contains invalid characters"

    # Check if it starts with valid BIDS-style prefix
    if not name.startswith(("ds-", "dataset-")) and "_" in name:
        return False, "Dataset name should start with 'ds-' or 'dataset-'"

    # Verify the structure is one the parser can read
    problem = structural_problem(name)
    if problem:
        return False, problem

    if "dataset" not in parse_dataset_name(name):
        return False, "Could not extract dataset name"

    return True, None


def get_dataset_summary(path: Path) -> Dict[str, any]:
    """
    Get summary information from a dataset directory name.

    Parameters
    ----------
    path : Path
        Path to dataset directory.

    Returns
    -------
    Dict[str, Any]
        Dictionary with dataset summary.

    Examples
    --------
    >>> get_dataset_summary(
    ...     Path('data/ds-digiface1m_subset-0to2000')
    ... )
    {'name': 'digiface1m', 'has_subset': True,
     'subset_size': 2000,
     'path': Path('data/ds-digiface1m_subset-0to2000')}
    """
    name = path.name
    parsed = parse_dataset_name(name)

    # Build base summary with common fields
    summary = {
        "name": parsed.get("dataset"),
        "path": path,
        # Check if any subset indicators are present
        "has_subset": any(
            k in parsed
            for k in [
                "subset_start",
                "subset_end",
                "categories",
                "num_samples",
            ]
        ),
    }

    # Calculate subset size if range is available
    if "subset_start" in parsed and "subset_end" in parsed:
        summary["subset_size"] = parsed["subset_end"] - parsed["subset_start"]

    # Copy additional parsed fields to summary
    for key in ["categories", "splits", "sample_fraction"]:
        if key in parsed:
            summary[key] = parsed[key]

    return summary


def list_dataset_variants(base_dir: Path, dataset: str) -> List[Dict]:
    """
    List all variants (subsets) of a dataset in a directory.

    Parameters
    ----------
    base_dir : Path
        Base directory containing datasets.
    dataset : str
        Dataset name to search for.

    Returns
    -------
    List[Dict]
        List of dictionaries with variant information.

    Examples
    --------
    >>> list_dataset_variants(Path('data'), 'digiface1m')
    [
        {'path': Path('data/ds-digiface1m'), 'type': 'full'},
        {'path': Path('data/ds-digiface1m_subset-0to2000'),
         'type': 'subset', 'subset_size': 2000}
    ]
    """
    variants = []

    # Return empty list if directory doesn't exist
    if not base_dir.exists():
        return variants

    # Search for directories matching the dataset name
    pattern = f"*{dataset}*"
    for path in base_dir.glob(pattern):
        if not path.is_dir() or structural_problem(path.name):
            continue
        summary = get_dataset_summary(path)
        # The pattern matches anywhere in the name, so a directory of
        # another dataset can match: 'imagenet1k-scratch_notes' reads
        # as the dataset 'scratch'.
        if summary["name"] != dataset:
            continue
        variant_type = "subset" if summary["has_subset"] else "full"
        variants.append({"path": path, "type": variant_type, **summary})

    # Sort by path for consistent ordering
    return sorted(variants, key=lambda x: str(x["path"]))
