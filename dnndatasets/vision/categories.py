"""Resolution of category names and indices to dataset identifiers.

Image datasets number their classes, and a sample carries only that
number. A selection given as names therefore has to
become identifiers before it can be compared against anything, and a
name that does not resolve has to be reported: dropping it yields a
smaller selection than was asked for, and dropping all of them yields
an empty one, which reads as "no filter" wherever a selection is
tested for truth (``if selection:``).
"""

from typing import List, Sequence, Union

Entry = Union[int, str]


def category_id(
    entry: Entry, names: Sequence[str], dataset: str, max_id: int
) -> int:
    """Map one category name or index to its identifier.

    Parameters
    ----------
    entry : int or str
        A category index, or a name as the dataset publishes it.
    names : sequence of str
        The published class names, in published order.
    dataset : str
        The dataset's name, for the error message.
    max_id : int
        The largest identifier the dataset publishes.

    Returns
    -------
    int
        The category identifier.

    Raises
    ------
    ValueError
        If the index is out of range, or the name is not published.
    """
    if isinstance(entry, int):
        if not 0 <= entry <= max_id:
            raise ValueError(
                f"{dataset} category index {entry} is outside 0-{max_id}"
            )
        return entry

    if entry not in names:
        raise ValueError(
            f"'{entry}' is not a category published by {dataset}. The "
            f"published names are returned by get_category_names()."
        )
    return names.index(entry)


def category_ids(
    entries: Sequence[Entry],
    names: Sequence[str],
    dataset: str,
    max_id: int,
) -> List[int]:
    """Map category names or indices to sorted identifiers.

    Duplicates collapse, so the number of identifiers returned is the
    number of distinct categories that will be downloaded.

    Raises
    ------
    ValueError
        If the selection is empty, or an entry does not resolve.
    """
    if not entries:
        raise ValueError(
            f"No {dataset} categories were selected. An empty selection "
            f"downloads every category."
        )
    return sorted(
        {category_id(entry, names, dataset, max_id) for entry in entries}
    )
