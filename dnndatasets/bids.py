"""
BIDS (Brain Imaging Data Structure) utilities for dataset organization.

This module provides functions to create and manage BIDS-inspired
dataset structures for stimulus datasets.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from .events import CATEGORY_COLUMN, events_files
from .provenance import CODE_URL, package_version


def create_bids_structure(
    dataset_dir: Path,
    create_stimuli_dir: bool = True,
    create_derivatives_dir: bool = False,
) -> Dict[str, Path]:
    """
    Create the BIDS-inspired directory structure.

    Parameters
    ----------
    dataset_dir : Path
        Root directory for the dataset.
    create_stimuli_dir : bool, optional
        Create stimuli/ subdirectory (default: True).
    create_derivatives_dir : bool, optional
        Create derivatives/ subdirectory (default: False).

    Returns
    -------
    Dict[str, Path]
        Dictionary mapping directory names to paths.

    Example:
        >>> structure = create_bids_structure(Path('data/ds-digiface1m'))
        >>> print(structure['stimuli'])
        data/ds-digiface1m/stimuli
    """
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    dirs = {"root": dataset_dir}

    if create_stimuli_dir:
        stimuli_dir = dataset_dir / "stimuli"
        stimuli_dir.mkdir(exist_ok=True)
        dirs["stimuli"] = stimuli_dir

    if create_derivatives_dir:
        derivatives_dir = dataset_dir / "derivatives"
        derivatives_dir.mkdir(exist_ok=True)
        dirs["derivatives"] = derivatives_dir

    return dirs


def create_dataset_description(
    name: str,
    description: str,
    bids_version: str = None,
    dataset_type: str = None,
    authors: Optional[List[str]] = None,
    license: Optional[str] = None,
    homepage: Optional[str] = None,
    citation: Optional[str] = None,
    version: Optional[str] = None,
    subset_info: Optional[Dict[str, Any]] = None,
    generated_by: Optional[List[Dict[str, Any]]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Create the dataset_description.json content.

    Parameters
    ----------
    name : str
        Dataset name.
    description : str
        Dataset description.
    bids_version : str, optional
        BIDS specification version (default: None).
    dataset_type : str, optional
        'raw', 'derivative', or 'atlas' (default: None).
    authors : List[str], optional
        List of authors. Without any, the record has no Authors.
    license : str, optional
        Dataset license. Without one, the record has no License.
    homepage, citation, version : str, optional
        Dataset homepage URL, how to cite, and dataset version.
    subset_info : Dict[str, Any], optional
        Information about subset (if applicable).
    generated_by : List[Dict[str, Any]], optional
        ``GeneratedBy`` entries. When not given, one entry naming
        DNNDatasets, its version and its code URL is written.
    **kwargs
        Additional fields.

    Returns
    -------
    Dict[str, Any]
        Dictionary with dataset description.

    Example:
        >>> desc = create_dataset_description(
        ...     name='digiface1m', description='Synthetic faces')
    """
    dataset_desc = _required_description_fields(
        name, description, license, authors, generated_by
    )
    _add_optional_description_fields(
        dataset_desc,
        bids_version,
        dataset_type,
        homepage,
        citation,
        version,
        subset_info,
    )
    # Add any additional fields
    dataset_desc.update(kwargs)
    return dataset_desc


def _required_description_fields(
    name: str,
    description: str,
    license: Optional[str],
    authors: Optional[List[str]],
    generated_by: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Return the fields a dataset description carries.

    Parameters
    ----------
    name, description : str
        Dataset name and description.
    license : str or None
        Dataset license, written only when given.
    authors : list of str or None
        Authors, written only when the list names at least one.
    generated_by : list of dict or None
        ``GeneratedBy`` entries, or None for the DNNDatasets entry.

    Returns
    -------
    Dict[str, Any]
        Description holding Name, Description, GeneratedBy and
        Created, and License and Authors where given.
    """
    fields = {
        "Name": name,
        "Description": description,
        "GeneratedBy": _generated_by_entries(generated_by),
        "Created": datetime.now().isoformat(),
    }
    if license:
        fields["License"] = license
    if authors:
        fields["Authors"] = list(authors)
    return fields


def _generated_by_entries(
    generated_by: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Return the ``GeneratedBy`` entries, naming DNNDatasets by default.

    Parameters
    ----------
    generated_by : list of dict or None
        ``GeneratedBy`` entries, or None for the DNNDatasets entry.

    Returns
    -------
    list of dict
        The entries to write.
    """
    if generated_by:
        return generated_by
    return [
        {
            "Name": "DNNDatasets",
            "Version": package_version(),
            "Description": (
                "Downloads datasets and builds stimulus sets "
                "with recorded provenance"
            ),
            "CodeURL": CODE_URL,
        }
    ]


def _add_optional_description_fields(
    dataset_desc: Dict[str, Any],
    bids_version: Optional[str],
    dataset_type: Optional[str],
    homepage: Optional[str],
    citation: Optional[str],
    version: Optional[str],
    subset_info: Optional[Dict[str, Any]],
) -> None:
    """Add each optional description field that was given a value.

    Parameters
    ----------
    dataset_desc : Dict[str, Any]
        Description, updated in place.
    bids_version, dataset_type, homepage, citation, version : str or None
        Values for BIDSVersion, DatasetType, ReferencesAndLinks,
        HowToAcknowledge and DatasetVersion.
    subset_info : Dict[str, Any] or None
        Value for SubsetInfo.
    """
    # Named only when a value was given. The layout follows BIDS
    # without being assessed as a BIDS dataset.
    if bids_version:
        dataset_desc["BIDSVersion"] = bids_version
    if dataset_type:
        dataset_desc["DatasetType"] = dataset_type

    # Add optional fields
    if homepage:
        dataset_desc["ReferencesAndLinks"] = [homepage]

    if citation:
        dataset_desc["HowToAcknowledge"] = citation

    if version:
        dataset_desc["DatasetVersion"] = version

    if subset_info:
        dataset_desc["SubsetInfo"] = subset_info


def write_dataset_description(
    dataset_dir: Path, dataset_desc: Dict[str, Any]
) -> Path:
    """
    Write dataset_description.json file.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root directory.
    dataset_desc : Dict[str, Any]
        Dataset description dictionary.

    Returns
    -------
    Path
        Path to created file.
    """
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    desc_path = dataset_dir / "dataset_description.json"
    with open(desc_path, "w") as f:
        json.dump(dataset_desc, f, indent=2)

    return desc_path


def create_events_metadata(
    dataset_name: str = "unknown",
) -> Dict[str, Dict[str, str]]:
    """
    Create metadata dictionary for events.json sidecar.

    Parameters
    ----------
    dataset_name : str, optional
        Name of the dataset (default: 'unknown').

    Returns
    -------
    Dict[str, Dict[str, str]]
        Dictionary with column descriptions for events file.
    """
    metadata = {
        "source_ref": {
            "Description": (
                "Where this item is in the source, in the form this "
                "dataset's source_ref_form names"
            ),
            "LongName": "Source Reference",
        },
        "identifier": {
            "Description": "Unique identifier for each identity/subject",
            "LongName": "Identity Identifier",
        },
        "image": {
            "Description": "Image filename within the identity folder",
            "LongName": "Image Filename",
        },
        "database": {
            "Description": "Name of the source database/dataset",
            "LongName": "Source Database",
        },
        "stim_file": {
            "Description": (
                "Relative path to the stimulus image file from dataset root"
            ),
            "LongName": "Stimulus File Path",
        },
        "split": {
            "Description": "Dataset split (train/val/test)",
            "LongName": "Dataset Split",
        },
        "identity_folder": {
            "Description": "Name of the identity folder",
            "LongName": "Identity Folder Name",
        },
    }
    return metadata


def create_events_files(
    dataset_dir: Path,
    split: str,
    subset_id: Optional[str] = None,
    events_data: Optional[List[Dict]] = None,
    metadata: Optional[Dict[str, Dict[str, str]]] = None,
    *,
    category_original_name: str,
) -> Dict[str, Path]:
    """Create BIDS-style events files (JSON sidecar and TSV data).

    Every row names its stimulus's category in
    :data:`~dnndatasets.events.CATEGORY_COLUMN`, and the sidecar
    describes that column with what the source calls it, as
    :func:`category_description` writes it.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root directory.
    split : str
        Dataset split (train, val, test).
    subset_id : str, optional
        Accepted and not used: the file names depend on ``split``
        only.
    events_data : List[Dict], optional
        List of event dictionaries.
    metadata : Dict[str, Dict[str, str]], optional
        Column descriptions for JSON sidecar.
    category_original_name : str
        What the source dataset calls a stimulus's category, recorded
        as ``OriginalName`` of the category column.

    Returns
    -------
    Dict[str, Path]
        Dictionary with paths to created files.

    Raises
    ------
    ValueError
        If a row names no category.

    Example:
        >>> files = create_events_files(
        ...     Path('dnndatasets/ds-digiface1m_subset-0to2000'),
        ...     split='train',
        ...     subset_id='subset-0to2000',
        ...     category_original_name='identity',
        ... )
        >>> print(files['json'])
        dnndatasets/ds-digiface1m_subset-0to2000/events_train.json
    """
    dataset_dir = Path(dataset_dir)

    base_name = f"events_{split}" if split else "events"

    json_path = dataset_dir / f"{base_name}.json"
    tsv_path = dataset_dir / f"{base_name}.tsv"

    # Create JSON sidecar with column descriptions
    if metadata is None:
        metadata = create_events_metadata()
    metadata = {
        **metadata,
        CATEGORY_COLUMN: category_description(
            category_original_name, metadata.get(CATEGORY_COLUMN)
        ),
    }

    if events_data is None:
        events_data = []
    _reject_rows_without_category(events_data)

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    _write_events_tsv(tsv_path, events_data, metadata)

    return {"json": json_path, "tsv": tsv_path}


def category_description(
    original_name: str, given: Optional[Dict[str, str]] = None
) -> Dict[str, str]:
    """The sidecar description of the category column.

    Parameters
    ----------
    original_name : str
        What the source dataset calls a stimulus's category.
    given : dict, optional
        A description the dataset gives the column; its
        ``Description`` is kept.

    Returns
    -------
    dict
        ``LongName``, ``Description`` and ``OriginalName``.
    """
    description = (given or {}).get(
        "Description",
        "The category of the stimulus, as the source dataset assigns it",
    )
    return {
        "LongName": "Category",
        "Description": description,
        "OriginalName": original_name,
    }


def _reject_rows_without_category(events_data: List[Dict]) -> None:
    """Refuse event rows that do not name their category.

    Raises
    ------
    ValueError
        Naming the first such row by its position.
    """
    for position, event in enumerate(events_data):
        if CATEGORY_COLUMN not in event:
            raise ValueError(
                f"Events row {position} names no {CATEGORY_COLUMN!r}; "
                f"every row of an events file names its stimulus's "
                f"category."
            )


def _events_columns(events_data: List[Dict]) -> List[str]:
    """Return the events columns in their written order.

    Class information comes first, then the split, then the file
    information, then any remaining columns in sorted order.

    Parameters
    ----------
    events_data : List[Dict]
        Event rows whose keys name the columns.

    Returns
    -------
    List[str]
        Column names.
    """
    all_keys = set()
    for event in events_data:
        all_keys.update(event.keys())

    # Preferred column order
    priority_columns = [
        "identity_folder",
        "label",
        "synset_id",
        CATEGORY_COLUMN,
        "split",
        "identifier",
        "image",
        "database",
        "stim_file",
    ]

    # Use priority order for columns that exist, then add any extras
    keys = [k for k in priority_columns if k in all_keys]
    keys.extend([k for k in sorted(all_keys) if k not in priority_columns])
    return keys


def _write_events_tsv(
    tsv_path: Path,
    events_data: List[Dict],
    metadata: Dict[str, Dict[str, str]],
) -> None:
    """Write event rows to a TSV file.

    Without rows, only a header naming the metadata keys is written.

    Parameters
    ----------
    tsv_path : Path
        File to write.
    events_data : List[Dict]
        Event rows.
    metadata : Dict[str, Dict[str, str]]
        Column descriptions, whose keys head an empty file.
    """
    with open(tsv_path, "w") as f:
        if events_data:
            keys = _events_columns(events_data)
            f.write("\t".join(keys) + "\n")
            for event in events_data:
                f.write("\t".join(str(event.get(k, "")) for k in keys) + "\n")
        else:
            # Write basic header based on metadata keys
            keys = list(metadata.keys())
            f.write("\t".join(keys) + "\n")


def create_participants_file(
    dataset_dir: Path, participants_data: Optional[List[Dict]] = None
) -> Path:
    """
    Create BIDS participants.tsv file.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root directory.
    participants_data : List[Dict], optional
        List of participant dictionaries.

    Returns
    -------
    Path
        Path to participants.tsv file.
    """
    dataset_dir = Path(dataset_dir)
    tsv_path = dataset_dir / "participants.tsv"

    if participants_data is None:
        participants_data = []

    with open(tsv_path, "w") as f:
        if participants_data:
            keys = participants_data[0].keys()
            f.write("\t".join(keys) + "\n")
            for participant in participants_data:
                f.write("\t".join(str(participant[k]) for k in keys) + "\n")
        else:
            # Write basic header
            f.write("participant_id\n")

    return tsv_path


def create_readme(
    dataset_dir: Path,
    name: str,
    description: str,
    additional_info: Optional[str] = None,
) -> Path:
    """
    Create README file for the dataset.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root directory.
    name : str
        Dataset name.
    description : str
        Dataset description.
    additional_info : str, optional
        Additional information to include.

    Returns
    -------
    Path
        Path to README file.
    """
    dataset_dir = Path(dataset_dir)
    readme_path = dataset_dir / "README"
    content = _readme_content(name, description, additional_info)

    with open(readme_path, "w") as f:
        f.write(content)

    return readme_path


def _readme_content(
    name: str, description: str, additional_info: Optional[str]
) -> str:
    """Return the README text for a dataset.

    Parameters
    ----------
    name : str
        Dataset name.
    description : str
        Dataset description.
    additional_info : str or None
        Text placed between the structure and generation sections.

    Returns
    -------
    str
        README content.
    """
    content = f"""# {name}

{description}

## Dataset Structure

The layout takes its conventions from the Brain Imaging Data Structure
(BIDS): a dataset_description.json at the root, one events file per
split with a JSON sidecar beside it, the items under stimuli/, and the
citation material under sourcedata/. BIDS does not yet define what a
constructed stimulus set should look like, so conformance is not
claimed and has not been assessed.

"""

    if additional_info:
        content += f"{additional_info}\n\n"

    content += f"""## Generated

Constructed with the DNNDatasets package. The specification it was
built from is recorded under SubsetInfo and GeneratedBy in
dataset_description.json, and rendered as prose under sourcedata/.
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

For more information, visit:
{CODE_URL}
"""
    return content


def validate_bids_structure(dataset_dir: Path) -> Dict[str, Any]:
    """
    Validate BIDS dataset structure.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root directory.

    Returns
    -------
    Dict[str, Any]
        Dictionary with validation results: ``valid``, and lists of
        ``warnings``, ``errors`` and ``files_found``.

    Raises
    ------
    json.JSONDecodeError
        If dataset_description.json exists and is not valid JSON.
    """
    dataset_dir = Path(dataset_dir)

    results = {"valid": True, "warnings": [], "errors": [], "files_found": []}

    desc_path = dataset_dir / "dataset_description.json"
    if desc_path.exists():
        results["files_found"].append(desc_path.name)
        results["warnings"].extend(_description_warnings(desc_path))
    else:
        results["errors"].append(f"Missing required file: {desc_path.name}")
        results["valid"] = False

    # Check for stimuli directory
    stimuli_dir = dataset_dir / "stimuli"
    if stimuli_dir.exists():
        results["files_found"].append("stimuli/")
    else:
        results["warnings"].append(
            "No stimuli/ directory found (optional but recommended)"
        )

    return results


def _description_warnings(desc_path: Path) -> List[str]:
    """Return a warning where a description lacks its Name.

    Parameters
    ----------
    desc_path : Path
        Path to dataset_description.json.

    Returns
    -------
    List[str]
        One message if Name is missing, otherwise none.

    Raises
    ------
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    with open(desc_path) as f:
        desc = json.load(f)
    return [
        f"Missing recommended field in dataset_description.json: {field}"
        for field in ("Name",)
        if field not in desc
    ]


def get_bids_summary(dataset_dir: Path) -> Dict[str, Any]:
    """
    Get summary of BIDS dataset.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root directory.

    Returns
    -------
    Dict[str, Any]
        Dictionary with dataset summary.
    """
    dataset_dir = Path(dataset_dir)

    summary = {
        "path": dataset_dir,
        "name": dataset_dir.name,
        "exists": dataset_dir.exists(),
    }

    if not dataset_dir.exists():
        return summary

    # Read dataset_description.json if it exists
    desc_path = dataset_dir / "dataset_description.json"
    if desc_path.exists():
        with open(desc_path) as f:
            desc = json.load(f)
        summary["dataset_description"] = desc

    # Check for key directories
    summary["has_stimuli"] = (dataset_dir / "stimuli").exists()
    summary["has_derivatives"] = (dataset_dir / "derivatives").exists()

    # Count stimuli files
    if summary["has_stimuli"]:
        stimuli_dir = dataset_dir / "stimuli"
        summary["num_stimuli_files"] = sum(
            1 for _ in stimuli_dir.rglob("*") if _.is_file()
        )

    # List events files
    events_files = list(dataset_dir.glob("events_*.json"))
    summary["events_files"] = [f.name for f in events_files]

    return summary


def count_stimuli(dataset_dir: Any) -> int:
    """Return how many stimuli a written stimulus set holds.

    The events files carry one row per stimulus, so they are counted:
    a file not listed in them is not part of the set. A set written
    across several splits has one ``events_<split>.tsv`` per split,
    and a set written without splits has ``events.tsv``; the files
    are listed by :func:`dnndatasets.events.events_files`.

    Parameters
    ----------
    dataset_dir : str or Path
        Root of the stimulus set.

    Returns
    -------
    int
        Rows across the set's events files, headers aside.

    Raises
    ------
    ValueError
        If the set holds both ``events_all.tsv`` and ``events.tsv``.
    """
    total = 0
    for events in events_files(dataset_dir):
        with open(events, encoding="utf-8") as handle:
            rows = sum(1 for line in handle if line.strip())
        total += max(rows - 1, 0)
    return total


_ELBOW, _TEE, _PIPE, _SPACE = "└── ", "├── ", "│   ", "    "


def _visible_entries(directory: Path) -> List[Path]:
    """Return a directory's entries, directories first, then files."""
    return sorted(
        (
            entry
            for entry in directory.iterdir()
            if not entry.name.startswith(".")
        ),
        key=lambda entry: (entry.is_file(), entry.name.lower()),
    )


def _render_tree(directory, prefix, lines, max_entries, max_depth, depth):
    """Append one directory's entries to ``lines``, recursing as allowed."""
    children = _visible_entries(directory)
    shown = children[:max_entries]
    hidden = len(children) - len(shown)

    for index, child in enumerate(shown):
        last = index == len(shown) - 1 and not hidden
        marker = "/" if child.is_dir() else ""
        lines.append(f"{prefix}{_ELBOW if last else _TEE}{child.name}{marker}")
        if not child.is_dir():
            continue
        step = prefix + (_SPACE if last else _PIPE)
        if depth + 1 < max_depth:
            _render_tree(child, step, lines, max_entries, max_depth, depth + 1)
            continue
        # A branch cut by the depth bound reports its size.
        held = len(_visible_entries(child))
        if held:
            lines.append(f"{step}{_ELBOW}... ({held} entries)")

    if hidden:
        lines.append(f"{prefix}{_ELBOW}... ({hidden} more entries)")


def dataset_tree(
    dataset_dir: Any, max_entries: int = 8, max_depth: int = 4
) -> str:
    """Render a constructed dataset's layout as an indented tree.

    The layout is the same for every dataset the package writes, which
    is easier to see than to describe. Crowded directories are
    summarised.

    Parameters
    ----------
    dataset_dir : path-like
        Root of the constructed dataset.
    max_entries : int, optional
        Entries listed per directory before the rest are summarised.
    max_depth : int, optional
        Levels descended before a branch is reported by size instead.

    Returns
    -------
    str
        The tree, one entry per line, directories marked with a
        trailing slash.
    """
    root = Path(dataset_dir)
    lines = [f"{root.name}/"]
    _render_tree(root, "", lines, max_entries, max_depth, 0)
    return "\n".join(lines)
