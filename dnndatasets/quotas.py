"""How a per-category budget is divided between the splits.

``files_per_category`` is the number of items of each class a request
asks for. ``split_ratios`` names each split's share of that number,
and the splits it does not name divide what the named shares leave.
The budget is a ceiling, so the shares sum to it at most.

:func:`split_shares` takes the three values. :func:`split_file_limits`
reads them off a subset configuration, which is the form a downloader
holds them in. How many of a single category's entries to keep is
``per_category_quota`` in :mod:`dnndatasets.base`.
"""

from typing import Any, Dict, List, Optional, Sequence, Union


def _requested(splits: Optional[Union[str, Sequence[str]]]) -> List[str]:
    """The requested splits, which reach a downloader as a string or
    as a list of them."""
    if splits is None:
        return []
    if isinstance(splits, str):
        return [splits]
    return list(splits)


def _reject_overshoot(shares: Dict[str, int], budget: int) -> None:
    """Refuse ratios asking for more than the budget holds.

    Raises
    ------
    ValueError
        If the named shares together exceed ``files_per_category``,
        which states two counts for one budget.
    """
    asked = sum(shares.values())
    if asked <= budget:
        return
    raise ValueError(
        f"split_ratios ask for more items per category than "
        f"files_per_category={budget} holds: {shares} sums to {asked}"
    )


def _reject_unrequested(
    requested: List[str], split_ratios: Dict[str, float]
) -> None:
    """Refuse a ratio named for a split that is not being downloaded.

    Raises
    ------
    ValueError
        If ``split_ratios`` names a split outside ``requested``.
    """
    unrequested = sorted(
        split for split in split_ratios if split not in requested
    )
    if unrequested:
        raise ValueError(
            f"split_ratios names {unrequested}, which are not among the "
            f"requested splits {requested}"
        )


def _reject_empty(shares: Dict[str, int], budget: int) -> None:
    """Refuse a share too small to reach a single item.

    Raises
    ------
    ValueError
        If a split's share of ``budget`` truncates to no items.
    """
    empty = sorted(split for split, count in shares.items() if count < 1)
    if empty:
        raise ValueError(
            f"the splits {empty} take no items of any category: their "
            f"share of files_per_category={budget} is below one whole "
            f"item. Raise files_per_category or their split_ratios."
        )


def _reject_budget_below_one(budget: Optional[int]) -> None:
    """Refuse a per-category budget that takes no item.

    Raises
    ------
    ValueError
        If ``files_per_category`` is given and below one.
    """
    if budget is not None and budget < 1:
        raise ValueError(
            f"files_per_category must be at least 1 when given; got "
            f"{budget}. Leave it unset to take every item."
        )


def split_shares(
    files_per_category: Optional[int],
    splits: Optional[Union[str, Sequence[str]]],
    split_ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, int]:
    """How many items of each category each split may take.

    Without a budget there is nothing to divide. Without ratios each
    split takes the whole budget. With ratios each named split takes
    its share of the budget, truncated, and the splits the ratios do
    not name divide what the named shares leave. That remainder is
    counted in whole items: ``1.0 - 0.9`` is 0.09999999999999998, and
    a tenth of a hundred items computed that way truncates to nine.

    Parameters
    ----------
    files_per_category : int or None
        How many items of each class the request asks for in all.
    splits : str or sequence of str or None
        The splits being downloaded.
    split_ratios : dict of str to float, optional
        Each split's share of ``files_per_category``.

    Returns
    -------
    dict of str to int
        The ceiling for each requested split, in the order requested.

    Raises
    ------
    ValueError
        If ``files_per_category`` is below one, or the ratios ask for
        more items per category than the budget holds, name a split
        that is not requested, or leave a split with no items.
    """
    _reject_budget_below_one(files_per_category)
    requested = _requested(splits)
    if files_per_category is None or not requested:
        return {}
    if not split_ratios:
        return {split: files_per_category for split in requested}

    _reject_unrequested(requested, split_ratios)
    shares = {
        split: int(files_per_category * split_ratios[split])
        for split in requested
        if split in split_ratios
    }
    _reject_overshoot(shares, files_per_category)

    unnamed = [split for split in requested if split not in split_ratios]
    if unnamed:
        leftover = files_per_category - sum(shares.values())
        shares.update({split: leftover // len(unnamed) for split in unnamed})

    _reject_empty(shares, files_per_category)
    return {split: shares[split] for split in requested}


def split_file_limits(
    subset_config: Any,
    splits: Optional[Union[str, Sequence[str]]] = None,
) -> Dict[str, int]:
    """The per-split ceilings a subset configuration asks for.

    Parameters
    ----------
    subset_config : object or None
        A configuration carrying ``files_per_category`` and
        ``split_ratios``. ``download()`` may be called without one.
    splits : str or sequence of str, optional
        The resolved splits a download is about to read. Without it
        the configuration's own ``splits`` field is used.

    Returns
    -------
    dict of str to int
        The ceiling for each requested split.
    """
    if subset_config is None:
        return {}
    if splits is None:
        splits = getattr(subset_config, "splits", None)
    return split_shares(
        getattr(subset_config, "files_per_category", None),
        splits,
        getattr(subset_config, "split_ratios", None),
    )
