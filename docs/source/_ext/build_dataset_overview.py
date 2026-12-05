"""Generate the filterable dataset overview table.

Writes one row per registered dataset, holding the fields a reader
filters by (modality, tasks, classes, size, splits, licence type,
access and retrieval) and the licence each dataset is released
under, into ``_generated/dataset_overview.html``, which
``datasets/overview.rst`` includes.

Every row links to the dataset's section on its modality page. The
anchors are written by hand in ``datasets/*.rst``, and a modality
without a known page is refused.

The filter panel is built from the column metadata written beside the
table, so a column added here appears in the panel with no change to
the JavaScript.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

#: Element ids the vendored JavaScript looks for.
TABLE_ID = "dnndatasets-table"
FILTER_PANEL_ID = "dnndatasets-filters"
COLUMN_METADATA_ID = "dnndatasets-columns"

_GENERATED_DIRNAME = "_generated"
_GENERATED_FILENAME = "dataset_overview.html"

#: The columns, in the order they are shown.
COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("dataset", "Dataset"),
    ("modality", "Modality"),
    ("tasks", "Tasks"),
    ("classes", "Classes"),
    ("size_gb", "Size (GB)"),
    ("splits", "Splits"),
    ("licence", "License"),
    ("licence_id", "License type"),
    ("access", "Access"),
    ("retrieval", "Retrieval"),
)

#: How each column is filtered. A column absent from this is free
#: text only, reachable through the table's own search box.
FILTER_TYPES: Dict[str, str] = {
    "modality": "categorical",
    "tasks": "categorical_multi",
    "splits": "categorical",
    "licence_id": "categorical",
    "access": "categorical",
    "retrieval": "categorical_multi",
    "classes": "numeric",
    "size_gb": "numeric",
}

#: Which page carries each modality's dataset sections.
MODALITY_PAGES: Dict[str, str] = {
    "image": "vision",
    "audio": "audition",
    "video": "video",
}

#: Columns whose value is a list, so the panel lists each value
#: separately.
_MULTI_VALUED = ("tasks", "retrieval")


def _anchor(name: str, modality: str) -> str:
    """The href of one dataset's section on its modality page.

    Relative to ``datasets/``, where the page including this table
    lives, so the modality pages are siblings of it.

    Raises
    ------
    ValueError
        If the modality has no page to link to.
    """
    if modality not in MODALITY_PAGES:
        raise ValueError(
            f"{name!r} is {modality!r}, and no documentation page is "
            f"known for that modality. Known: "
            f"{', '.join(sorted(MODALITY_PAGES))}."
        )
    return f"{MODALITY_PAGES[modality]}.html#dataset-{name}"


def anchor_for(info: Any) -> str:
    """Where a dataset's own section lives."""
    return _anchor(info.name, info.modality)


def licence_id_cell(info: Any) -> str:
    """The licence identifier, the value the licence filter groups by."""
    return info.license_id or "unstated"


def licence_url(info: Any) -> Any:
    """Where the terms of a dataset's licence are published.

    The dataset's own ``license_url`` where it declares one, and the
    canonical deed of its licence identifier otherwise; ``None`` where
    neither is known.

    Raises
    ------
    ValueError
        If a licence that names no terms by itself carries no URL.
    """
    from dnndatasets.vocabulary import (
        LICENSE_DEEDS,
        LICENSE_IDS_REQUIRING_URL,
    )

    identifier = licence_id_cell(info)
    url = info.license_url or LICENSE_DEEDS.get(identifier)
    if identifier in LICENSE_IDS_REQUIRING_URL and not url:
        raise ValueError(
            f"{info.name!r} is licensed {identifier!r}, which names no "
            f"terms by itself, and carries no license_url to link to."
        )
    return url


def licence_cell(info: Any) -> str:
    """The licence as the dataset states it, linked to its terms.

    The text is the dataset's ``license``; a dataset that states none
    shows its licence identifier.

    Raises
    ------
    ValueError
        If a licence that names no terms by itself carries no URL.
    """
    url = licence_url(info)
    text = _escape(info.license or licence_id_cell(info))
    if not url:
        return text
    return f'<a href="{_escape(url)}" rel="noopener">{text}</a>'


def access_cell(info: Any) -> str:
    """What a reader needs before they can fetch the dataset."""
    requirement = info.access
    if requirement is None:
        return "open"
    return str(requirement.credential)


def _splits_cell(info: Any) -> str:
    """Whether the publisher's own splits are kept."""
    if not info.has_predefined_splits:
        return "none"
    return ", ".join(info.available_splits or ()) or "predefined"


def info_to_row(name: str, info: Any) -> Dict[str, Any]:
    """One dataset, as the table shows it.

    Numeric columns carry the number, so a sort on classes puts 51
    before 1000.
    """
    return {
        "dataset_name": name,
        "dataset": name,
        "href": _anchor(name, info.modality),
        "homepage": info.homepage,
        "modality": info.modality,
        "tasks": list(info.tasks or ()),
        "classes": info.num_classes,
        "size_gb": info.size_gb,
        "splits": _splits_cell(info),
        "licence": licence_cell(info),
        "licence_id": licence_id_cell(info),
        "access": access_cell(info),
        "retrieval": list(info.retrieval_modes or ()),
    }


def build_rows(info_by_name: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every registered dataset, one row each, sorted by name."""
    return [
        info_to_row(name, info_by_name[name])
        for name in sorted(info_by_name)
    ]


def categorical_values(
    rows: Iterable[Mapping[str, Any]], column: str
) -> List[str]:
    """Every value a column takes, once each, sorted.

    The values are read off the rows, so the panel offers each value a
    row holds and no other.
    """
    found = set()
    for row in rows:
        value = row.get(column)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            found.update(str(entry) for entry in value)
        else:
            found.add(str(value))
    return sorted(found)


def _escape(text: Any) -> str:
    """Enough escaping for the values a registry holds."""
    import html

    return html.escape("" if text is None else str(text), quote=True)


def _cell(row: Mapping[str, Any], key: str) -> str:
    """One cell, rendered."""
    if key == "dataset":
        return (
            f'<a href="{row["href"]}">{_escape(row["dataset_name"])}</a>'
        )
    if key == "licence":
        # Already HTML, built by licence_cell.
        return row["licence"]
    value = row.get(key)
    if value is None:
        return '<span class="dnndatasets-unstated">--</span>'
    if isinstance(value, (list, tuple)):
        return _escape(", ".join(str(entry) for entry in value))
    return _escape(value)


def _sort_value(row: Mapping[str, Any], key: str) -> str:
    """What the table sorts a numeric column on."""
    value = row.get(key)
    return "" if value is None else str(value)


def render_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """The table itself."""
    head = "".join(
        f"<th>{_escape(label)}</th>" for _, label in COLUMNS
    )
    body = []
    for row in rows:
        cells = []
        for key, _ in COLUMNS:
            if FILTER_TYPES.get(key) == "numeric":
                cells.append(
                    f'<td data-order="{_escape(_sort_value(row, key))}">'
                    f"{_cell(row, key)}</td>"
                )
            else:
                cells.append(f"<td>{_cell(row, key)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f'<table id="{TABLE_ID}" class="display dnndatasets-table">'
        f"<thead><tr>{head}</tr></thead>"
        f'<tbody>{"".join(body)}</tbody></table>'
    )


def render_column_metadata() -> str:
    """Column indices and filter kinds, for the table's JavaScript.

    Every column is described, filterable or not, because the script
    addresses columns by index.
    """
    described = [
        {
            "index": index,
            "key": key,
            "label": label,
            "filterable": key in FILTER_TYPES,
            "filter_kind": FILTER_TYPES.get(key),
        }
        for index, (key, label) in enumerate(COLUMNS)
    ]
    return (
        f'<script id="{COLUMN_METADATA_ID}" type="application/json">'
        f"{json.dumps(described)}</script>"
    )


def _categorical_filter(key: str, label: str, values: Sequence[str]) -> str:
    """One multi-select, holding every value the column takes."""
    options = "".join(
        f'<option value="{_escape(value)}">{_escape(value)}</option>'
        for value in values
    )
    return (
        f'<div class="dnndatasets-filter" '
        f'data-filter-kind="categorical" '
        f'data-categorical-mode="multi" '
        f'data-column-key="{key}">'
        f'<label for="filter-{key}">{_escape(label)}</label>'
        f'<select id="filter-{key}" multiple size="4">{options}</select>'
        "</div>"
    )


def _numeric_filter(key: str, label: str) -> str:
    """One min/max pair. A blank bound does not constrain."""
    return (
        f'<div class="dnndatasets-filter" '
        f'data-filter-kind="numeric" '
        f'data-column-key="{key}">'
        f"<label>{_escape(label)}</label>"
        f'<div class="dnndatasets-numeric-range">'
        f'<input type="number" placeholder="min" '
        f'data-numeric-bound="min" data-column-key="{key}" />'
        f'<span class="dnndatasets-numeric-separator">to</span>'
        f'<input type="number" placeholder="max" '
        f'data-numeric-bound="max" data-column-key="{key}" />'
        "</div></div>"
    )


def render_filter_panel(rows: Sequence[Mapping[str, Any]]) -> str:
    """The panel above the table, built from the rows themselves.

    Raises
    ------
    ValueError
        If a column names a filter kind nothing renders.
    """
    parts = [
        f'<div id="{FILTER_PANEL_ID}" class="dnndatasets-filter-panel">',
        '<div class="dnndatasets-filter-toolbar">'
        '<button type="button" class="dnndatasets-filter-reset">'
        "Reset filters</button></div>",
    ]
    for key, label in COLUMNS:
        kind = FILTER_TYPES.get(key)
        if kind is None:
            continue
        if kind in ("categorical", "categorical_multi"):
            parts.append(
                _categorical_filter(key, label, categorical_values(rows, key))
            )
        elif kind == "numeric":
            parts.append(_numeric_filter(key, label))
        else:
            raise ValueError(
                f"column {key!r} names filter kind {kind!r}, which "
                f"nothing renders."
            )
    parts.append("</div>")
    return "".join(parts)


def render_html(rows: Sequence[Mapping[str, Any]]) -> str:
    """Everything the page includes."""
    return "\n".join(
        [
            render_filter_panel(rows),
            render_column_metadata(),
            render_table(rows),
        ]
    )


def registered_datasets() -> Dict[str, Any]:
    """Every built-in dataset, as the docs build sees them."""
    from dnndatasets.api import get_all_dataset_info
    from dnndatasets.builtin import register_builtin_datasets

    register_builtin_datasets()
    return get_all_dataset_info()


def write_overview(app: Any) -> None:
    """Write the generated table into the source tree."""
    rows = build_rows(registered_datasets())
    destination = (
        Path(app.srcdir) / _GENERATED_DIRNAME / _GENERATED_FILENAME
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_html(rows) + "\n", encoding="utf-8")


def setup(app: Any) -> Dict[str, Any]:
    """Register the builder with Sphinx."""
    app.connect("builder-inited", write_overview)
    return {
        "version": "0.1",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
