"""DigiFace-1M72 dataset downloader.

This module provides functionality for downloading and managing the
DigiFace-1M72 dataset, which contains 10,000 synthetic face identities
with 72 images each, 720,000 images in all.

``DigiFace1M72SubsetConfig`` configures a subset of DigiFace-1M72, and
``DigiFace1M72Downloader`` downloads one, with subset and split
support.
"""

import copy
import random
import warnings
from typing import Dict, List, Optional, Tuple, Union
from ..base import (
    DownloadConfig,
    DatasetInfo,
    require_choice,
)
from ..utils import (
    download_file_with_progress,
)

from .digiface_base import (
    DEFAULT_SEED,
    DIGIFACE_AUTHORS,
    BaseDigiFaceSubsetConfig,
    BaseDigiFaceDownloader,
    archive_cache_dir,
    as_subset_list,
    extract_member,
    reject_counts_below_one,
    subset_numbers,
)

from ..naming import split_entity
from ..provenance import generated_by, subset_info

from dataclasses import dataclass

#: How a subset configuration chooses its archive and identities.
SUBSET_SELECTION_MODES = ("sequential", "random")

#: The identities each DigiFace-1M72 archive holds.
IDENTITIES_PER_SUBSET = 2000

#: The images each DigiFace-1M72 identity holds.
IMAGES_PER_IDENTITY = 72


def identity_from_member(
    member: str,
) -> Optional[Tuple[str, int, str]]:
    """Read an archive member as an identity folder, id and image.

    DigiFace-1M72's archives have been published in three layouts:
    ``part_1/id_000001/00.jpg``, ``id_000001/00.jpg``, and
    ``000001/00.jpg``. A member that names none of them (an archive
    also carries other files) is reported as ``None``.

    Returns
    -------
    tuple of (str, int, str), or None
        The identity folder as this package names it, the identity,
        and the image name; or None where the member does not name an
        identity image.
    """
    parts = member.split("/")
    if len(parts) >= 3 and parts[1].startswith("id_"):
        folder, image = parts[1], parts[2]
    elif len(parts) >= 2 and parts[0].startswith("id_"):
        folder, image = parts[0], parts[1]
    elif len(parts) >= 2 and parts[0].isdigit():
        identity = int(parts[0])
        return f"id_{identity:06d}", identity, parts[1]
    else:
        return None

    identity = identity_from_directory_name(folder)
    if identity is None or not image:
        return None
    return folder, identity, image


def identity_from_directory_name(name: str) -> Optional[int]:
    """Read an identity directory name as an identity.

    Both ``id_000001`` and a plain ``000001`` are written, and a
    directory that is neither is reported as ``None``.
    """
    number = name[len("id_") :] if name.startswith("id_") else name
    if not number.isdigit():
        return None
    return int(number)


# Each published subset of DigiFace-1M72 holds 2,000 identities,
# numbered consecutively.
_SUBSET_RANGES = {
    1: (0, 1999),
    2: (2000, 3999),
    3: (4000, 5999),
    4: (6000, 7999),
    5: (8000, 9999),
}


@dataclass
class DigiFace1M72SubsetConfig(BaseDigiFaceSubsetConfig):
    """Subset configuration for DigiFace1M72 (variable images per identity)."""

    digiface72_subsets: Optional[Union[int, List[int]]] = None
    files_per_category: Optional[int] = (
        72  # Images per identity (default: all 72)
    )
    splits: Optional[List[str]] = (
        None  # Split names like ["train", "validation"]
    )
    split_ratios: Optional[Dict[str, float]] = None  # Custom split ratios
    selection_mode: Optional[str] = (
        "random"  # How to select subsets: "random" or "sequential"
    )

    def __post_init__(self) -> None:
        """Refuse counts below one and an unknown selection mode.

        A ``selection_mode`` of None reads as ``"random"``.

        Raises
        ------
        ValueError
            If a count is below one, or ``selection_mode`` is neither
            ``"sequential"`` nor ``"random"``.
        """
        super().__post_init__()
        self.selection_mode = subset_selection_mode(self)

    @classmethod
    def from_simple_spec(cls, spec: Union[int, List[int]]):
        """Build a configuration from a terse specification.

        An integer is a number of identities; a list names the archive
        numbers to take them from.

        Raises
        ------
        ValueError
            If ``spec`` is neither form.
        """
        if isinstance(spec, int):
            return cls(num_identities=spec)
        if isinstance(spec, list):
            return cls(digiface72_subsets=spec)
        raise ValueError(f"Unsupported subset specification: {spec}")

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        ``subset-`` names the archives the identities come from (none
        where all five are), ``split-`` the splits the set is cut
        into, ``ids-`` how many identities were asked for and ``fpc-``
        how many images each contributes, where that is fewer than
        all 72.
        """
        parts = []
        if self.digiface72_subsets:
            subset_nums = sorted(set(as_subset_list(self.digiface72_subsets)))
            if subset_nums != [1, 2, 3, 4, 5]:
                # Subsets 1, 3 and 5 read subset-135.
                parts.append("subset-" + "".join(str(n) for n in subset_nums))
        if include_split and self.splits:
            parts.append(split_entity(self.splits))
        if self.num_identities is not None:
            parts.append(f"ids-{self.num_identities}")
        if self.files_per_category not in (None, IMAGES_PER_IDENTITY):
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)


class DigiFace1M72Downloader(BaseDigiFaceDownloader):
    """
    Downloader for DigiFace1M72 (72 images per identity, 10k identities).
    Selects subsets and identities, names sets in BIDS style, and
    reuses cached archives.
    """

    #: The configuration class this dataset selects by.
    subset_config_class = DigiFace1M72SubsetConfig

    #: What DigiFace-1M calls a stimulus's category.
    category_original_name = "identity"

    def get_subset_urls(self) -> Dict[int, str]:
        """Return mapping of subset numbers to download URLs.

        Provides URLs for downloading DigiFace-1M72 dataset subsets from
        Microsoft Azure storage.

        Returns
        -------
        dict of {int: str}
            Mapping of subset numbers (1-5) to their download URLs.
            Each subset contains 2,000 identities with up to 72 images
            per identity.
        """
        base_url = (
            "https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023"
        )
        return {
            1: f"{base_url}/subjects_0-1999_72_imgs.zip",
            2: f"{base_url}/subjects_2000-3999_72_imgs.zip",
            3: f"{base_url}/subjects_4000-5999_72_imgs.zip",
            4: f"{base_url}/subjects_6000-7999_72_imgs.zip",
            5: f"{base_url}/subjects_8000-9999_72_imgs.zip",
        }

    def get_subset_ranges(self) -> Dict[int, tuple]:
        """Return mapping of subset numbers to identity ranges.

        Returns
        -------
        dict of {int: tuple of (int, int)}
            Mapping of subset numbers (1-5) to identity ID ranges.
            - Subset 1: 0-1999 (2,000 identities)
            - Subset 2: 2000-3999 (2,000 identities)
            - Subset 3: 4000-5999 (2,000 identities)
            - Subset 4: 6000-7999 (2,000 identities)
            - Subset 5: 8000-9999 (2,000 identities)
        """
        # A copy, so a caller reading the ranges cannot edit the
        # table the selection reads.
        return dict(_SUBSET_RANGES)

    def _get_subset_attribute_name(self) -> str:
        """Return the attribute name for subset specification.

        Returns
        -------
        str
            The configuration attribute name for specifying subsets
            ('digiface72_subsets').
        """
        return "digiface72_subsets"

    def _get_urls_for_num_identities(
        self, num_identities: int, subset_urls: Dict[int, str]
    ) -> List[str]:
        """Get URLs needed to download a specific number of identities.

        Parameters
        ----------
        num_identities : int
            Target number of identities to download.
        subset_urls : dict of {int: str}
            Available subset URLs.

        Returns
        -------
        list of str
            URLs required to obtain the requested number of identities.
            Each subset contains 2,000 identities.
        """
        # Calculate subsets needed (each contains 2,000 identities)
        num_subsets = (num_identities + 1999) // 2000
        return [
            subset_urls[i]
            for i in range(1, min(num_subsets + 1, 6))
            if i in subset_urls
        ]

    def _get_urls_for_id_range(
        self, start_id: int, end_id: int, subset_urls: Dict[int, str]
    ) -> List[str]:
        """Get URLs needed for a specific identity range.

        Parameters
        ----------
        start_id : int
            Starting identity ID (inclusive).
        end_id : int
            Ending identity ID (inclusive).
        subset_urls : dict of {int: str}
            Available subset URLs.

        Returns
        -------
        list of str
            URLs containing identities in the specified range.
        """
        urls = []
        for subset_num, (
            subset_start,
            subset_end,
        ) in self.get_subset_ranges().items():
            if start_id <= subset_end and end_id >= subset_start:
                urls.append(subset_urls[subset_num])
        return urls

    def __init__(
        self,
        subset_spec: Optional[Union[int, List[int]]] = None,
        config: Optional[DownloadConfig] = None,
        digiface72_subsets=None,
        selection_mode: Optional[str] = None,
        **kwargs,
    ):
        """Describe DigiFace1M72 and set up the requested selection.

        ``selection_mode`` is the mode of the subset configuration
        built from ``subset_spec`` or ``digiface72_subsets``, and
        ``"sequential"`` when not given. Beside a configuration that
        already carries a subset configuration it must name that
        configuration's mode.

        Raises
        ------
        ValueError
            If ``selection_mode`` is neither ``"sequential"`` nor
            ``"random"``, or names a mode other than that of a subset
            configuration passed in ``config``.
        """
        self._initialize_common(
            config=config,
            subset_spec=subset_spec,
            subset_config_class=DigiFace1M72SubsetConfig,
            digiface_subsets=digiface72_subsets,
            selection_mode=selection_mode or "sequential",
            dataset_info=_dataset_info(),
            **kwargs,
        )
        _settle_selection_mode(
            self.config.subset_config,
            selection_mode,
            terse=subset_spec is not None or digiface72_subsets is not None,
        )

    def get_download_urls(self) -> List[str]:
        """Choose the archives a request downloads.

        The archives are those holding the identities the request
        selects (see :meth:`_select_target_identities`), in subset
        order, so every identity drawn is in an archive fetched. They
        are read from the plan :meth:`_planned_download` keeps, so
        they are the archives this downloader's download fetches.

        Raises
        ------
        ValueError
            If a named subset is not published, the count exceeds the
            identities of the named subsets or of the release,
            ``files_per_category`` exceeds the 72 images of an
            identity, several splits are requested without
            ``split_ratios``, or every identity the request selects is
            held out, before any archive is chosen.
        """
        return list(self._planned_download()[0])

    #: The archives and identities this downloader draws, kept from the
    #: first call that chooses them.
    _plan = None

    def _planned_download(self):
        """The archives and identities this downloader draws, chosen once.

        The first call chooses them as :meth:`_plan_download`
        describes, and every later call returns that same choice, so
        the name, the archive list, the existence checks and the
        download of one downloader agree, an unseeded draw included,
        and the choice is reported once. The plan is fixed at the
        first call: a configuration changed afterwards is not read
        again.

        Returns
        -------
        tuple
            The archive URLs, and the selected identities as a set.

        Raises
        ------
        ValueError
            As :meth:`get_download_urls` describes. A refused request
            keeps no plan.
        """
        if self._plan is None:
            self._plan = self._plan_download()
        return self._plan

    def _plan_download(self):
        """Select the identities and the archives holding them.

        Returns
        -------
        tuple
            The archive URLs, and the selected identities as a set.

        Raises
        ------
        ValueError
            As :meth:`get_download_urls` describes.
        """
        subset_urls = self.get_subset_urls()
        subset_config = self.config.subset_config
        if not subset_config:
            return [subset_urls[1]], set(range(IDENTITIES_PER_SUBSET))
        self._reject_identity_range(subset_config)
        self._reject_splits_without_ratios(subset_config)
        images_per_identity(subset_config)
        _refuse_unmet_request(subset_config)
        target_ids = self._select_target_identities(subset_config)
        if not target_ids:
            raise ValueError(
                "every identity the request selects is held out, so "
                "there are no identities left to download"
            )
        urls = [subset_urls[num] for num in _subsets_holding(target_ids)]
        return urls, target_ids

    def _identities_to_avoid(self, subset_config):
        """Return the held identities a download should avoid.

        Parameters
        ----------
        subset_config : DigiFace1M72SubsetConfig or None
            Configuration that may carry ``_exclude_identity_ids``.

        Returns
        -------
        set of int
            The identities to avoid, empty when none are held.
        """
        exclude_ids = set()
        if (
            hasattr(subset_config, "_exclude_identity_ids")
            and subset_config._exclude_identity_ids
        ):
            exclude_ids = set(subset_config._exclude_identity_ids)
            self.log(
                f"Avoiding subsets overlapping with "
                f"{len(exclude_ids)} existing identities"
            )
        return exclude_ids

    def _select_minimal_subsets(
        self, subset_config, subset_ranges, subset_urls, exclude_ids
    ):
        """Select minimal subsets for small identity requests.

        Finds a single subset that can satisfy the request for a small number
        of identities, avoiding unnecessary downloads.

        Parameters
        ----------
        subset_config : DigiFace1M72SubsetConfig
            Configuration with num_identities and selection mode.
        subset_ranges : dict
            Mapping of subset numbers to identity ranges.
        subset_urls : dict
            Mapping of subset numbers to download URLs.
        exclude_ids : set of int
            Identity IDs to exclude from selection.

        Returns
        -------
        list of str
            Minimal list of URLs needed for the request.

        Notes
        -----
        Considers only subsets holding enough identities outside the
        held-out set, and raises when none does.
        """
        return [
            subset_urls[
                self._choose_single_subset(
                    subset_config, subset_ranges, exclude_ids
                )
            ]
        ]

    def _choose_single_subset(self, subset_config, subset_ranges, exclude_ids):
        """Choose the one subset a small request draws from.

        The candidates are the named subsets, or every published
        subset when none is named, holding ``num_identities``
        identities outside ``exclude_ids``. The configuration's mode
        picks among them: the first, or one drawn under
        ``random_seed``.

        Raises
        ------
        ValueError
            If no candidate holds enough identities outside the
            held-out set.
        """
        num_ids = subset_config.num_identities
        named = getattr(subset_config, "digiface72_subsets", None)
        available_subsets = (
            as_subset_list(named) if named else sorted(_SUBSET_RANGES)
        )
        suitable_subsets = self._suitable_subsets(
            available_subsets, subset_ranges, exclude_ids, num_ids
        )
        if not suitable_subsets:
            _refuse_unsuitable_subsets(
                available_subsets, subset_ranges, exclude_ids, num_ids
            )
        selected_subset, available_count = self._choose_suitable_subset(
            suitable_subsets,
            subset_selection_mode(subset_config),
            subset_config,
        )
        self.log(
            f"Downloading only subset {selected_subset} "
            f"(has {available_count} available identities)"
        )
        return selected_subset

    def _suitable_subsets(
        self, available_subsets, subset_ranges, exclude_ids, num_ids
    ):
        """List the subsets holding enough identities outside the exclusion.

        Parameters
        ----------
        available_subsets : list of int
            Subsets to consider, in order.
        subset_ranges : dict
            Mapping of subset numbers to identity ranges.
        exclude_ids : set of int
            Identity IDs that do not count as available.
        num_ids : int
            Identities the request asks for.

        Returns
        -------
        list of tuple
            ``(subset, available count)`` for each suitable subset.
        """
        suitable_subsets = []
        for subset_num in available_subsets:
            if subset_num in subset_ranges:
                start_id, end_id = subset_ranges[subset_num]
                subset_ids = set(range(start_id, end_id + 1))
                available_ids = subset_ids - exclude_ids

                if len(available_ids) >= num_ids:
                    suitable_subsets.append((subset_num, len(available_ids)))
                    self.log(
                        f"Subset {subset_num} has "
                        f"{len(available_ids)} available identities "
                        f"(need {num_ids})"
                    )
        return suitable_subsets

    def _choose_suitable_subset(
        self, suitable_subsets, selection_mode, subset_config
    ):
        """Pick one suitable subset, seeded when the mode is random.

        Parameters
        ----------
        suitable_subsets : list of tuple
            ``(subset, available count)`` pairs, at least one.
        selection_mode : str
            ``"random"`` draws under the configured seed; any other
            mode takes the first.
        subset_config : DigiFace1M72SubsetConfig
            Supplies ``random_seed``.

        Returns
        -------
        tuple
            The chosen ``(subset, available count)`` pair.
        """
        if selection_mode == "random":
            # As above: the recorded seed decides the archive.
            chooser = random.Random(
                getattr(subset_config, "random_seed", None)
            )
            choice = chooser.choice(suitable_subsets)
            selected_subset, available_count = choice
            self.log(f"Randomly selected subset {selected_subset}")
        else:  # sequential
            selected_subset, available_count = suitable_subsets[0]
            self.log(f"Sequentially selected subset {selected_subset}")
        return selected_subset, available_count

    def _replace_excluded_identities(
        self,
        target_ids,
        subset_config,
        num_identities,
        all_ids,
    ):
        """Remove held-out identities, and replace what was removed.

        Replacements come from the same subsets the request named, so
        ``all_ids`` is None when it named none and there is nothing to
        draw from. In random mode the replacements are drawn from a
        generator seeded with ``random_seed`` when the configuration's
        mode is random and the request names subsets; otherwise they
        are the lowest identities available.

        Raises
        ------
        ValueError
            If fewer than ``num_identities`` identities remain once the
            held-out ones are removed and replaced.
        """
        exclude_ids = set(
            getattr(subset_config, "_exclude_identity_ids", None) or ()
        )
        if not exclude_ids:
            return target_ids
        remaining = target_ids - exclude_ids
        if len(remaining) < len(target_ids):
            self.log(
                f"Excluded {len(target_ids) - len(remaining)} overlapping "
                f"identities, {len(remaining)} remaining"
            )
        target_ids = remaining
        if num_identities is None or len(target_ids) >= num_identities:
            return target_ids

        available_ids = set(all_ids or ()) - exclude_ids - target_ids
        needed = num_identities - len(target_ids)
        if len(available_ids) < needed:
            raise ValueError(
                f"only {len(target_ids) + len(available_ids)} identities "
                f"remain outside the held-out set; {num_identities} were "
                f"requested"
            )
        if _draws_at_random(subset_config):
            generator = random.Random(
                getattr(subset_config, "random_seed", None)
            )
            additional_ids = set(
                generator.sample(sorted(available_ids), needed)
            )
        else:
            additional_ids = set(sorted(available_ids)[:needed])
        self.log(f"Added {len(additional_ids)} replacement identities")
        return target_ids | additional_ids

    def _select_target_identities(self, subset_config) -> set:
        """The identities a request selects.

        The subset configuration's ``selection_mode`` decides the
        draw. A count with named subsets takes the first identities
        of each named subset in turn in sequential mode, and samples
        across them under ``random_seed`` in random mode. A count
        alone of up to 2,000 takes the first identities of one
        archive, chosen as :meth:`_choose_single_subset` describes; a
        larger count alone takes the first identities of the release.
        Subsets alone take all of their identities, and a request
        with neither takes subset 1. Identities held out through
        ``_exclude_identity_ids`` are removed afterwards, and replaced
        from the same pool where the request named a count.

        Raises
        ------
        ValueError
            If a subset is not published, a count exceeds the
            identities of the named subsets, or no archive holds a
            count alone outside the held-out set.
        """
        # Both are bound by the branch that reads a count, and read
        # again when the exclusion below decides whether to replace
        # what it removed.
        num_identities = None
        all_ids = None
        target_ids = set()
        if (
            subset_config
            and hasattr(subset_config, "num_identities")
            and subset_config.num_identities
        ):
            num_identities = subset_config.num_identities
            target_ids, all_ids = self._select_counted_identities(
                subset_config, num_identities
            )
        elif (
            subset_config
            and hasattr(subset_config, "digiface72_subsets")
            and subset_config.digiface72_subsets
        ):
            target_ids = set(_subset_identities(_named_subsets(subset_config)))
        else:
            # Default: the identities of subset 1
            target_ids = set(range(IDENTITIES_PER_SUBSET))

        # Apply existing dataset exclusion for held-out analysis
        target_ids = self._replace_excluded_identities(
            target_ids, subset_config, num_identities, all_ids
        )
        return target_ids

    def _select_counted_identities(self, subset_config, num_identities):
        """Select ``num_identities`` identities and the pool they came from.

        The identities are drawn from the pool
        :meth:`_pool_subsets` names, as
        :meth:`_select_target_identities` describes.

        Parameters
        ----------
        subset_config : DigiFace1M72SubsetConfig
            Supplies the named subsets, the mode and the seed.
        num_identities : int
            Identities the request asks for.

        Returns
        -------
        tuple
            The selected identities as a set, and the list of
            identities replacements may be drawn from.

        Raises
        ------
        ValueError
            If a subset is not published, or ``num_identities``
            exceeds the identities of the named subsets, or of the
            release when none is named.
        """
        subset_nums = self._pool_subsets(subset_config, num_identities)
        all_ids = _subset_identities(subset_nums)
        _refuse_count_beyond(num_identities, len(all_ids), subset_nums)
        if _draws_at_random(subset_config):
            target_ids = _seeded_sample(all_ids, num_identities, subset_config)
        else:  # the first identities, each subset in turn
            target_ids = set(all_ids[:num_identities])
        return target_ids, all_ids

    def _pool_subsets(self, subset_config, num_identities):
        """The subsets a counted request draws its identities from.

        The named subsets; for a count alone of up to 2,000, the one
        subset :meth:`_choose_single_subset` chooses; for a larger
        count alone, every published subset.
        """
        if getattr(subset_config, "digiface72_subsets", None):
            return _named_subsets(subset_config)
        if num_identities > IDENTITIES_PER_SUBSET:
            return sorted(_SUBSET_RANGES)
        return [
            self._choose_single_subset(
                subset_config,
                self.get_subset_ranges(),
                self._identities_to_avoid(subset_config),
            )
        ]

    def _extract_identities(
        self,
        zip_paths,
        target_ids,
        stimuli_dir,
        extracted_ids,
        events_data,
        files_per_identity,
        identity_image_counts,
    ):
        """Copy the selected identities out of the archives.

        ``extracted_ids`` and ``events_data`` are added to in
        place, which is how the caller reads the result.
        """
        import zipfile

        for zip_path in zip_paths:
            self.log(f"Processing {zip_path.name}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                all_members = zf.namelist()

                for member in all_members:
                    read = identity_from_member(member)
                    if read is None:
                        continue
                    identity_folder, identity_id, image_name = read
                    if identity_id in target_ids:
                        # Check if we've extracted enough images for this ID
                        current_count = identity_image_counts.get(
                            identity_id, 0
                        )
                        if current_count >= files_per_identity:
                            continue  # Skip if enough images for this ID

                        # Keep original structure: id_XXXXXX/image.jpg
                        # An image already on disk is kept and counted.
                        out_path = stimuli_dir / identity_folder / image_name
                        extract_member(zf, member, out_path)
                        identity_image_counts[identity_id] = current_count + 1
                        extracted_ids.add(identity_id)
                        events_data.append(_identity_event(member, read))
            msg = f"Extracted {len(extracted_ids)} identities"
            self.log(f"{msg} from {zip_path.name}")

    def _describe_and_record(
        self,
        dataset_dir,
        subset_config,
        extracted_ids,
        events_data,
    ):
        """Write the description and the events files."""
        from ..bids import (
            create_dataset_description,
            create_events_files,
            write_dataset_description,
        )

        cut = self._assign_splits(events_data, subset_config)

        desc = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=list(DIGIFACE_AUTHORS),
            license=self.info.stated_license,
            homepage=self.info.homepage,
            citation=self.info.citation,
            version=self.info.version,
            subset_info=(
                subset_info(
                    self.config.subset_config,
                    source_splits=self.source_splits,
                    constructed_splits=cut,
                )
                if self.config.subset_config
                else None
            ),
            generated_by=(
                generated_by(self.config.subset_config)
                if self.config.subset_config
                else None
            ),
        )
        write_dataset_description(dataset_dir, desc)

        if events_data:
            # Sort events by identity_folder to group images by identity
            events_data.sort(
                key=lambda x: (x["identity_folder"], x["identifier"])
            )

            for split in cut or [None]:
                create_events_files(
                    dataset_dir=dataset_dir,
                    split=split,
                    events_data=[
                        row
                        for row in events_data
                        if split is None or row["split"] == split
                    ],
                    category_original_name=self.category_original_name,
                )

    def _subset_numbers_by_filename(self):
        """Which subset each archive's filename belongs to.

        Derived from the published URLs, so an archive cannot be in
        one table and missing from the other.
        """
        return {
            url.rsplit("/", 1)[-1]: number
            for number, url in self.get_subset_urls().items()
        }

    def _subsets_of(self, urls) -> List[int]:
        """The subsets whose archives ``urls`` name, sorted."""
        url_to_subset = self._subset_numbers_by_filename()
        return sorted(
            url_to_subset[url.split("/")[-1]]
            for url in urls
            if url.split("/")[-1] in url_to_subset
        )

    def _naming_subset_config(self):
        """The subset configuration naming the archives drawn from.

        A copy of this dataset's own subset configuration whose
        ``digiface72_subsets`` are the subsets
        :meth:`_planned_download` chooses. The choice reads only the
        configuration, so nothing is fetched, and the configuration
        itself is left as the caller passed it. The directory named
        before a download is therefore the one the download writes.

        Raises
        ------
        ValueError
            As :meth:`get_download_urls` describes.
        """
        subset_config = super()._naming_subset_config()
        if subset_config is None:
            return None
        named = copy.copy(subset_config)
        subsets = self._subsets_of(self._planned_download()[0])
        if subsets:
            named.digiface72_subsets = subsets
        return named

    def _record_downloaded_subsets(self, urls, subset_config):
        """Note which archives were fetched, for the dataset's record.

        The description records the subsets a dataset holds, so it
        has to state the subsets actually downloaded.
        """
        downloaded_subsets = self._subsets_of(urls)

        # Without a subset configuration nothing is recorded.
        if downloaded_subsets and subset_config is not None:
            subset_config.digiface72_subsets = downloaded_subsets
            self.log(
                f"Updated config to reflect downloaded subsets: "
                f"{subset_config.digiface72_subsets}"
            )

    def download(self, *args, **kwargs):
        """Retrieve the selected stimuli and write the dataset.

        Returns the result dictionary, which carries ``dataset_dir`` and
        this dataset's own counts. The wrapper installed by
        ``BaseDatasetDownloader.__init_subclass__`` adds ``num_stimuli``,
        the README, the citation material and, on request, version
        control, so a subclass is responsible only for the retrieval.
        """
        from pathlib import Path
        from ..bids import create_bids_structure

        config = self.config
        subset_config = config.subset_config

        # Step 1: Select the identities and their archives once, BEFORE
        # creating the directory (the archives affect naming)
        urls, target_ids = self._planned_download()

        # Map filenames to subset numbers for config updates
        self._record_downloaded_subsets(urls, subset_config)

        dataset_dir = Path(self.get_dataset_dir())

        # Check if dataset already exists to avoid re-download
        if not self.check_existing_dataset(kwargs.get("force_download", None)):
            self.log(f"Skipping download. Dataset exists at: {dataset_dir}")
            return {"dataset_dir": str(dataset_dir)}

        cache_dir = archive_cache_dir(config)
        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        stimuli_dir = structure["stimuli"]

        # 2. Download required zip files to cache
        zip_paths = self._fetch_archives(
            urls, cache_dir, download_file_with_progress
        )

        # 2. Extract only requested identities/images
        extracted_ids, events_data, files_per_identity = (
            self._extract_selected(
                zip_paths, subset_config, stimuli_dir, target_ids
            )
        )

        # 3. Create the dataset metadata
        self._describe_and_record(
            dataset_dir,
            subset_config,
            extracted_ids,
            events_data,
        )
        self.log(f"Download complete. Dataset stored at: {dataset_dir}")

        return {
            "dataset_dir": str(dataset_dir),
            "num_identities": len(extracted_ids),
            "files_per_identity": files_per_identity,
            "split": "n/a",
        }

    def _extract_selected(
        self, zip_paths, subset_config, stimuli_dir, target_ids=None
    ):
        """Select the identities and extract their images.

        Parameters
        ----------
        zip_paths : list of Path
            The cached archives.
        subset_config : DigiFace1M72SubsetConfig
            Supplies the selection and ``files_per_category``.
        stimuli_dir : Path
            Directory the images are written under.
        target_ids : set of int, optional
            The identities to extract; selected from ``subset_config``
            when not given.

        Returns
        -------
        tuple
            The extracted identities, the events rows, and the number
            of images kept per identity.
        """
        if target_ids is None:
            target_ids = self._select_target_identities(subset_config)

        extracted_ids = set()
        events_data = []

        files_per_identity = images_per_identity(subset_config)
        identity_image_counts = {}  # Track images per identity

        self._extract_identities(
            zip_paths,
            target_ids,
            stimuli_dir,
            extracted_ids,
            events_data,
            files_per_identity,
            identity_image_counts,
        )
        return extracted_ids, events_data, files_per_identity


def _refuse_unsuitable_subsets(
    available_subsets, subset_ranges, exclude_ids, num_ids
):
    """Refuse a request no single subset can hold.

    Parameters
    ----------
    available_subsets : list of int
        Subsets that were considered.
    subset_ranges : dict
        Mapping of subset numbers to identity ranges.
    exclude_ids : set of int
        Identity IDs that do not count as available.
    num_ids : int
        Identities the request asks for.

    Raises
    ------
    ValueError
        Naming the subset with the most available identities, or
        saying that every subset is fully excluded.
    """
    # Fallback: find subset with most available identities
    best_subset = None
    best_available = 0
    for subset_num in available_subsets:
        if subset_num in subset_ranges:
            start_id, end_id = subset_ranges[subset_num]
            subset_ids = set(range(start_id, end_id + 1))
            available_ids = subset_ids - exclude_ids

            if len(available_ids) > best_available:
                best_subset = subset_num
                best_available = len(available_ids)

    if best_subset:
        raise ValueError(
            f"no archive holds {num_ids} identities that are not "
            f"excluded; the most is {best_available}, in subset "
            f"{best_subset}"
        )
    raise ValueError(
        "every archive is fully excluded, so there are no "
        "identities left to download"
    )


def _dataset_info() -> DatasetInfo:
    """The catalogue entry for DigiFace-1M72."""
    return DatasetInfo(
        name="digiface1m72",
        description="DigiFace1M72: 72 images per identity, 10k identities",
        license="Research Use Only",
        license_id="custom",
        license_url=("https://github.com/microsoft/DigiFace1M"),
        homepage="https://microsoft.github.io/DigiFace1M/",
        citation=(
            "Bae et al. DigiFace-1M: 1 Million Digital Face Images "
            "for Face Recognition. WACV 2023"
        ),
        size_gb=14.7,
        num_samples=720000,
        num_classes=10000,
        modality="image",
        # The first published archive: the prefix alone is a
        # directory and answers 404.
        source_urls=(
            "https://facesyntheticspubwedata.z6.web.core."
            "windows.net/wacv-2023/subjects_0-1999_72_imgs.zip",
        ),
        source_ref_form="identity-path",
        retrieval_modes=("bulk",),
        tasks=["face-recognition"],
        tags=["synthetic", "faces", "identity", "large_scale"],
        has_predefined_splits=False,
        available_splits=[],
    )


def _draws_at_random(subset_config) -> bool:
    """Whether a request draws its identities under ``random_seed``.

    True when the configuration names subsets and its mode is
    ``"random"``.
    """
    named = getattr(subset_config, "digiface72_subsets", None)
    return bool(named) and subset_selection_mode(subset_config) == "random"


def _subsets_holding(identities) -> List[int]:
    """The published subsets holding any of ``identities``, in order."""
    return [
        num
        for num, (start, end) in sorted(_SUBSET_RANGES.items())
        if any(start <= identity <= end for identity in identities)
    ]


def _settle_selection_mode(subset_config, mode, terse) -> None:
    """Apply a downloader's ``selection_mode`` to its subset configuration.

    A configuration built from a terse selection takes ``mode``, or
    ``"sequential"`` when it is None. A configuration passed in keeps
    its own mode, which a given ``mode`` must name. A ``mode`` given
    with no subset configuration selects nothing and warns.

    Raises
    ------
    ValueError
        If ``mode`` is neither ``"sequential"`` nor ``"random"``, or
        differs from the mode of a configuration passed in.
    """
    if terse:
        subset_config.selection_mode = mode or "sequential"
        subset_selection_mode(subset_config)
        return
    if mode is None:
        return
    require_choice("selection_mode", mode, SUBSET_SELECTION_MODES)
    if subset_config is None:
        warnings.warn(
            f"selection_mode={mode!r} has no subset configuration to "
            f"apply to; the request takes subset 1 whole",
            stacklevel=3,
        )
        return
    held = subset_selection_mode(subset_config)
    if held != mode:
        raise ValueError(
            f"selection_mode={mode!r} differs from the subset "
            f"configuration's selection_mode={held!r}; name the mode "
            f"once, on the subset configuration"
        )


def subset_selection_mode(subset_config) -> str:
    """How a subset configuration chooses among the archives.

    A mode left unset, or a configuration without one, reads as
    ``"random"``.

    Raises
    ------
    ValueError
        If the mode is neither ``"sequential"`` nor ``"random"``.
    """
    mode = getattr(subset_config, "selection_mode", None)
    if mode is None:
        return "random"
    require_choice("selection_mode", mode, SUBSET_SELECTION_MODES)
    return mode


def images_per_identity(subset_config) -> int:
    """How many images of each identity a request takes.

    ``files_per_category`` left unset takes all 72.

    Raises
    ------
    ValueError
        If ``files_per_category`` is given and below one, or above the
        72 images each identity holds.
    """
    reject_counts_below_one(subset_config)
    count = getattr(subset_config, "files_per_category", None)
    if count is None:
        return IMAGES_PER_IDENTITY
    if count > IMAGES_PER_IDENTITY:
        raise ValueError(
            f"files_per_category={count} exceeds the "
            f"{IMAGES_PER_IDENTITY} images DigiFace-1M72 holds of each "
            f"identity"
        )
    return count


def _named_subsets(subset_config) -> List[int]:
    """The subsets a configuration names, sorted and without repeats."""
    return subset_numbers(as_subset_list(subset_config.digiface72_subsets))


def _subset_identities(subset_nums) -> List[int]:
    """The identities of the named subsets, in subset order.

    Raises
    ------
    ValueError
        If a subset is not one of the published subsets.
    """
    unknown = [num for num in subset_nums if num not in _SUBSET_RANGES]
    if unknown:
        raise ValueError(
            f"subsets {unknown} do not exist; the published subsets "
            f"are {sorted(_SUBSET_RANGES)}"
        )
    return [
        identity
        for num in subset_nums
        for identity in range(
            _SUBSET_RANGES[num][0], _SUBSET_RANGES[num][1] + 1
        )
    ]


def _refuse_count_beyond(num_identities, held, subset_nums):
    """Refuse a count larger than the subsets it is drawn from hold.

    Raises
    ------
    ValueError
        If ``num_identities`` exceeds ``held``, naming the count.
    """
    if num_identities and num_identities > held:
        raise ValueError(
            f"num_identities={num_identities} exceeds the {held} "
            f"identities of subsets {subset_nums}"
        )


def _refuse_unmet_request(subset_config):
    """Refuse a request the published subsets cannot meet.

    The named subsets, or every published subset when none is named,
    are read through :func:`_subset_identities`, so an unpublished
    subset raises.

    Raises
    ------
    ValueError
        If a named subset is not published, or ``num_identities``
        exceeds the identities the subsets hold.
    """
    named = getattr(subset_config, "digiface72_subsets", None)
    subset_nums = (
        _named_subsets(subset_config) if named else sorted(_SUBSET_RANGES)
    )
    held = len(_subset_identities(subset_nums))
    _refuse_count_beyond(
        getattr(subset_config, "num_identities", None), held, subset_nums
    )


def _seeded_sample(all_ids, num_identities, subset_config):
    """Draw identities from a generator seeded with ``random_seed``.

    The global ``random`` state is left as it was.

    Parameters
    ----------
    all_ids : list of int
        Identities to draw from.
    num_identities : int
        Identities to draw, at most ``len(all_ids)``.
    subset_config : DigiFace1M72SubsetConfig
        Supplies ``random_seed``.

    Returns
    -------
    set of int
        The drawn identities.
    """
    generator = random.Random(getattr(subset_config, "random_seed", None))
    return set(generator.sample(all_ids, num_identities))


def _identity_event(member, read):
    """Return the events row of one extracted image.

    Parameters
    ----------
    member : str
        The image's path inside the archive.
    read : tuple
        ``(identity folder, identity, image name)`` read from
        ``member``.

    Returns
    -------
    dict
        The image's events row.
    """
    identity_folder, identity_id, image_name = read
    return {
        "source_ref": member,
        "identifier": identity_id,
        "image": image_name,
        "database": "DigiFace1M72",
        "stim_file": (f"stimuli/{identity_folder}/{image_name}"),
        "split": "n/a",
        "identity_folder": identity_folder,
        "label": identity_id,
        "category": str(identity_id),
    }


def _identities_in(directory) -> set:
    """The identities named by the subdirectories of ``directory``."""
    return {
        identity
        for entry in directory.iterdir()
        if entry.is_dir()
        for identity in [identity_from_directory_name(entry.name)]
        if identity is not None
    }


def _get_existing_digiface_identities(dataset_dir):
    """Extract identity IDs from an existing DigiFace dataset directory.

    Identities are read from ``stimuli/`` itself and from every
    directory beneath it, whatever its split is called.

    Parameters
    ----------
    dataset_dir : str or Path
        Path to existing DigiFace dataset directory.

    Returns
    -------
    set of int
        Set of identity IDs found in the dataset.

    Raises
    ------
    FileNotFoundError
        If the directory or its ``stimuli/`` tree does not exist.
    """
    from pathlib import Path

    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"the dataset to exclude does not exist: {dataset_dir}"
        )

    stimuli_dir = dataset_path / "stimuli"
    if not stimuli_dir.exists():
        raise FileNotFoundError(
            f"the dataset to exclude has no stimuli directory: "
            f"{stimuli_dir}"
        )

    existing_identities = _identities_in(stimuli_dir)
    for split_dir in stimuli_dir.iterdir():
        if (
            split_dir.is_dir()
            and identity_from_directory_name(split_dir.name) is None
        ):
            existing_identities.update(_identities_in(split_dir))
    return existing_identities


def get_digiface1m72_config(
    subsets: Optional[Union[int, List[int]]] = None,
    n_ids: int = 2000,
    files_per_identity: int = 72,
    splits: Optional[List[str]] = None,
    split_ratios: Optional[Dict[str, float]] = None,
    selection_mode: str = "random",
    exclude_existing_dataset: Optional[str] = None,
    random_seed: Optional[int] = DEFAULT_SEED,
) -> "DownloadConfig":
    """
    Create configuration for DigiFace1M72 download.

    Parameters
    ----------
    subsets : int or list of int, optional
        Subset numbers to download (1-5). When not given, no subsets
        are named: a count of 2,000 or fewer identities is taken from
        one archive, chosen by ``selection_mode`` and ``random_seed``,
        and a larger count from the fewest archives that hold it.
    n_ids : int, default=2000
        Number of identities to select.
    files_per_identity : int, default=72
        Number of images to download per identity (max 72).
    splits : list of str, optional
        List of splits to create, e.g., ["train", "validation"].
    split_ratios : dict, optional
        Split proportions, e.g., {"train": 0.8, "validation": 0.2}.
    selection_mode : str, default="random"
        How to select identities: "random" or "sequential".
    exclude_existing_dataset : str, optional
        Path to existing dataset directory. If provided, identities from
        this dataset will be excluded from selection for held-out analysis.
    random_seed : int, default=42
        Seed for the random selection of subsets, identities and splits.

    Returns
    -------
    DownloadConfig
        Configuration object for dataset download.
    """
    if isinstance(subsets, int):
        subsets = [subsets]
    exclude_identity_ids = _identity_ids_to_exclude(exclude_existing_dataset)

    subset_config = DigiFace1M72SubsetConfig(
        digiface72_subsets=subsets,
        num_identities=n_ids,
        files_per_category=files_per_identity,  # Consistent with ImageNet
        splits=splits,
        split_ratios=split_ratios,
        selection_mode=selection_mode,
        random_seed=random_seed,
    )

    _attach_exclusion(subset_config, exclude_identity_ids)
    return DownloadConfig(subset_config=subset_config)


def _attach_exclusion(subset_config, exclude_identity_ids):
    """Record the identities to exclude on the configuration.

    Parameters
    ----------
    subset_config : DigiFace1M72SubsetConfig
        Configuration that receives ``_exclude_identity_ids``.
    exclude_identity_ids : list of int or None
        Identities to exclude; nothing is recorded when empty.
    """
    if exclude_identity_ids:
        subset_config._exclude_identity_ids = exclude_identity_ids


def _identity_ids_to_exclude(exclude_existing_dataset):
    """Read the identities of an existing dataset to exclude.

    Parameters
    ----------
    exclude_existing_dataset : str or None
        Path to an existing DigiFace dataset, or None.

    Returns
    -------
    list of int or None
        The identities found, sorted, or None when no path was given
        or the dataset holds none. A dataset holding none gives a
        ``UserWarning`` naming it.
    """
    if not exclude_existing_dataset:
        return None
    existing_identities = _get_existing_digiface_identities(
        exclude_existing_dataset
    )
    if not existing_identities:
        warnings.warn(
            f"the dataset to exclude, {exclude_existing_dataset}, holds "
            f"no identities, so no identities are excluded",
            stacklevel=3,
        )
        return None
    return sorted(existing_identities)
