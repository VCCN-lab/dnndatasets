"""DigiFace-1M5 dataset downloader.

This module provides functionality for downloading and managing the
DigiFace-1M5 dataset, which contains 99,999 synthetic face identities
with 5 images per identity.

``DigiFace1M5SubsetConfig`` configures a subset of DigiFace-1M5, and
``DigiFace1M5Downloader`` downloads one, with subset support.
"""

from typing import Dict, List, Optional, Tuple, Union
from ..base import (
    DownloadConfig,
    DatasetInfo,
)

from .digiface_base import (
    DIGIFACE_AUTHORS,
    BaseDigiFaceDownloader,
    BaseDigiFaceSubsetConfig,
    archive_cache_dir,
    as_subset_list,
    extract_member,
    reject_counts_below_one,
    subset_number,
    subset_numbers,
)
from ..naming import split_entity
from ..provenance import generated_by, subset_info

from dataclasses import dataclass


def identity_from_member(member: str) -> Optional[Tuple[int, str]]:
    """Read an archive member as an identity and an image name.

    DigiFace-1M5 stores images as ``100000/0.png``, one directory per
    identity. An archive also carries members that are not identity
    images, and those are reported as ``None``.

    Returns
    -------
    tuple of (int, str), or None
        The identity and the image name, or None where the member does
        not name an identity image.
    """
    parts = member.split("/")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1]:
        return None
    return int(parts[0]), parts[1]


#: Images the release holds of each identity.
IMAGES_PER_IDENTITY = 5


def images_per_identity(subset_config) -> int:
    """How many images of each identity a request takes.

    ``files_per_category`` left unset takes all five.

    Raises
    ------
    ValueError
        If ``files_per_category`` is below one or above the five
        images each identity holds.
    """
    reject_counts_below_one(subset_config)
    count = getattr(subset_config, "files_per_category", None)
    if count is None:
        return IMAGES_PER_IDENTITY
    if count > IMAGES_PER_IDENTITY:
        raise ValueError(
            f"files_per_category={count} exceeds the "
            f"{IMAGES_PER_IDENTITY} images DigiFace-1M5 holds of each "
            f"identity"
        )
    return count


def _identity_event(member: str, identity_id: int, image_name: str):
    """The events row of one extracted image."""
    return {
        "source_ref": member,
        "identifier": identity_id,
        "image": image_name,
        "database": "DigiFace1M",
        "stim_file": f"stimuli/{member}",
        "split": "n/a",
        "identity_folder": str(identity_id),
        "category": str(identity_id),
    }


# The published archives, and the identities each holds. Inclusive,
# and non-overlapping: each identity is in exactly one archive.
_SUBSET_RANGES = {
    1: (100000, 133332),  # 33,333 identities
    2: (133333, 166665),  # 33,333 identities
    3: (166666, 199998),  # 33,333 identities
}


def _sized_subset(spec: Union[str, int]) -> Optional[Tuple[int, int]]:
    """Read ``"500_2"`` as ``(500, 2)``, 500 identities of subset 2.

    A specification naming a whole subset gives None.
    """
    size, _, number = str(spec).partition("_")
    if size.isdigit() and number.isdigit():
        return int(size), int(number)
    return None


def _subsets_label(subsets: Union[str, int, List]) -> str:
    """The ``subset-`` value naming a subset specification.

    Whole subsets are written as their numbers run together, so
    subsets 1, 3 and 5 read ``135``. Where any specification takes
    part of a subset, each is written apart, sorted by subset and
    joined with ``+``, a part as ``<size>of<subset>``: ``["500_2",
    "3"]`` reads ``500of2+3``.
    """
    specs = as_subset_list(subsets)
    sized = [_sized_subset(spec) for spec in specs]
    if not any(sized):
        return "".join(str(n) for n in subset_numbers(specs))
    labels = sorted(
        (
            (part[1], f"{part[0]}of{part[1]}")
            if part
            else (subset_number(spec), str(subset_number(spec)))
        )
        for spec, part in zip(specs, sized)
    )
    return "+".join(label for _, label in labels)


@dataclass
class DigiFace1M5SubsetConfig(BaseDigiFaceSubsetConfig):
    """Subset configuration for DigiFace1M5.

    5 images per identity, 99,999 identities.
    """

    digiface5_subsets: Optional[Union[int, str, List[Union[int, str]]]] = None

    @classmethod
    def from_simple_spec(cls, spec: Union[int, str, List[Union[int, str]]]):
        """Build a configuration from a terse specification.

        An integer is a number of identities; a string, or a list of
        subset numbers or strings, names the subsets to take them
        from.

        Raises
        ------
        ValueError
            If ``spec`` is none of these forms.
        """
        if isinstance(spec, int):
            return cls(num_identities=spec)
        if isinstance(spec, (str, list)):
            return cls(digiface5_subsets=as_subset_list(spec))
        raise ValueError(f"Unsupported subset specification: {spec}")

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        ``subset-`` names the archives the identities come from (none
        where every archive is), ``split-`` the splits the set is cut
        into, ``ids-`` how many identities were asked for and ``fpc-``
        how many images each contributes, where that is fewer than all
        five.
        """
        parts = []
        if self.digiface5_subsets:
            subset_nums = subset_numbers(
                as_subset_list(self.digiface5_subsets)
            )
            if subset_nums and subset_nums != sorted(_SUBSET_RANGES):
                label = _subsets_label(self.digiface5_subsets)
                parts.append(f"subset-{label}")
        if include_split and self.splits:
            parts.append(split_entity(self.splits))
        if self.num_identities is not None:
            parts.append(f"ids-{self.num_identities}")
        if self.files_per_category not in (None, IMAGES_PER_IDENTITY):
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)


class DigiFace1M5Downloader(BaseDigiFaceDownloader):
    """
    Downloader for DigiFace1M5 (5 images per identity, 99,999 identities).
    Selects subsets and identities, names sets in BIDS style, and
    reuses cached archives.
    """

    #: The configuration class this dataset selects by.
    subset_config_class = DigiFace1M5SubsetConfig

    #: What DigiFace-1M calls a stimulus's category.
    category_original_name = "identity"

    def get_subset_urls(self) -> Dict[int, str]:
        """Return mapping of subset numbers to download URLs.

        Provides URLs for downloading DigiFace-1M5 dataset subsets from
        Microsoft Azure storage.

        Returns
        -------
        dict of {int: str}
            Mapping of subset numbers (1-3) to their download URLs.
            Each subset contains approximately 33,000 identities with
            5 images per identity.
        """
        base_url = (
            "https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023"
        )
        return {
            1: f"{base_url}/subjects_100000-133332_5_imgs.zip",
            2: f"{base_url}/subjects_133333-166665_5_imgs.zip",
            3: f"{base_url}/subjects_166666-199998_5_imgs.zip",
        }

    def get_subset_ranges(self) -> Dict[int, tuple]:
        """Return mapping of subset numbers to identity ranges.

        Returns
        -------
        dict of {int: tuple of (int, int)}
            Mapping of subset numbers (1-3) to identity ID ranges (start, end).
            - Subset 1: 100000-133332 (33,333 identities)
            - Subset 2: 133333-166665 (33,333 identities)
            - Subset 3: 166666-199998 (33,333 identities)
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
            ('digiface5_subsets').
        """
        return "digiface5_subsets"

    def get_download_urls(self) -> List[str]:
        """Choose the archives a request downloads.

        Raises
        ------
        ValueError
            If a named subset is not published, the count exceeds the
            identities the subset specifications name or the release
            holds, ``files_per_category`` exceeds the five images of
            an identity, or several splits are requested without
            ``split_ratios``, before any archive is chosen.
        """
        subset_config = self.config.subset_config
        if subset_config:
            self._refuse_unmet_request(subset_config)
        return super().get_download_urls()

    def _refuse_unmet_request(self, subset_config) -> None:
        """Refuse a request the published subsets cannot meet.

        The identities a count is drawn from are those
        :meth:`_pool` names, so an unpublished subset raises and a
        sized specification such as ``"500_2"`` bounds the count.

        Raises
        ------
        ValueError
            As :meth:`get_download_urls` describes.
        """
        images_per_identity(subset_config)
        self._reject_splits_without_ratios(subset_config)
        held = len(self._pool(subset_config))
        count = getattr(subset_config, "num_identities", None)
        if count and count > held:
            raise ValueError(
                f"num_identities={count} exceeds the {held} "
                f"identities of {self._pool_label(subset_config)}"
            )

    def _pool(self, subset_config) -> list:
        """The identities a count is drawn from, in subset order.

        Those the subset specifications name, a sized one such as
        ``"500_2"`` contributing the first 500 of its subset, or the
        whole release when none is named.

        Raises
        ------
        ValueError
            If a specification names an unpublished subset, or a size
            beyond what its subset holds.
        """
        subsets = getattr(subset_config, "digiface5_subsets", None)
        if not subsets:
            return self._subset_identities(sorted(self.get_subset_ranges()))
        specs = sorted(as_subset_list(subsets), key=subset_number)
        identities = [
            identity
            for spec in specs
            for identity in self._identities_of_spec(spec)
        ]
        return list(dict.fromkeys(identities))

    @staticmethod
    def _pool_label(subset_config) -> str:
        """How :meth:`_pool` names what it draws from, in a message."""
        subsets = getattr(subset_config, "digiface5_subsets", None)
        if not subsets:
            return "the release"
        return f"subsets {as_subset_list(subsets)}"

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
            Each subset contains 33,333 identities.
        """
        # Calculate how many subsets needed (each has 33,333 identities)
        num_subsets = (num_identities + 33332) // 33333
        return [
            subset_urls[i]
            for i in range(1, min(num_subsets + 1, 4))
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
        # Check overlap with each subset's ID range
        if start_id < 133333:  # Subset 1: 100000-133332
            urls.append(subset_urls[1])
        if start_id < 166666 and end_id >= 133333:  # Subset 2: 133333-166665
            urls.append(subset_urls[2])
        if end_id >= 166666:  # Subset 3: 166666-199998
            urls.append(subset_urls[3])
        return urls

    def __init__(
        self,
        subset_spec: Optional[Union[str, int, List[Union[str, int]]]] = None,
        config: Optional[DownloadConfig] = None,
        digiface5_subsets=None,
        selection_mode: str = "sequential",
        **kwargs,
    ):
        """Describe DigiFace1M5 and set up the selection the arguments give."""
        dataset_info = DatasetInfo(
            name="digiface1m5",
            description=(
                "DigiFace1M5: 5 images per identity, 99,999 identities "
                "(Microsoft Research)"
            ),
            license="Research Use Only",
            license_id="custom",
            license_url=("https://github.com/microsoft/DigiFace1M"),
            homepage="https://microsoft.github.io/DigiFace1M/",
            citation=(
                "Bae et al. DigiFace-1M: 1 Million Digital Face Images "
                "for Face Recognition. WACV 2023"
            ),
            size_gb=10.2,
            num_samples=499995,
            num_classes=99999,
            modality="image",
            # The first published archive: the prefix alone is a
            # directory and answers 404.
            source_urls=(
                "https://facesyntheticspubwedata.z6.web.core."
                "windows.net/wacv-2023/subjects_100000-133332_5_imgs.zip",
            ),
            source_ref_form="identity-path",
            retrieval_modes=("bulk",),
            tasks=["face-recognition"],
            tags=["synthetic", "faces", "identity", "large_scale"],
            has_predefined_splits=False,
            available_splits=[],
        )

        self._initialize_common(
            config=config,
            subset_spec=subset_spec,
            subset_config_class=DigiFace1M5SubsetConfig,
            digiface_subsets=digiface5_subsets,
            selection_mode=selection_mode,
            dataset_info=dataset_info,
            **kwargs,
        )

    def _subset_identities(self, subset_nums) -> list:
        """The identities of the named subsets, in subset order.

        Raises
        ------
        ValueError
            If a subset is not one of the published subsets.
        """
        subset_ranges = self.get_subset_ranges()
        unknown = [num for num in subset_nums if num not in subset_ranges]
        if unknown:
            raise ValueError(
                f"subsets {unknown} do not exist; the published subsets "
                f"are {sorted(subset_ranges)}"
            )
        return [
            identity
            for num in subset_nums
            for identity in range(
                subset_ranges[num][0], subset_ranges[num][1] + 1
            )
        ]

    def _select_target_identities(self, subset_config) -> set:
        """The identities a request selects.

        A count alone takes the first identities of the release,
        from the start of subset 1; a count with subsets fills each
        named specification in subset order, or samples across them
        under ``random_seed`` when the mode is random, a sized
        specification contributing only its size; a subset named alone
        takes all of it, and ``\"500_2\"`` takes 500 from subset 2; a
        request with neither takes subset 1.

        Raises
        ------
        ValueError
            If a count exceeds the identities it is drawn from, or a
            subset is not published.
        """
        target_ids = set()
        # Case 1: num_identities specified - select N identities
        if (
            subset_config
            and hasattr(subset_config, "num_identities")
            and subset_config.num_identities
        ):
            num_identities = subset_config.num_identities
            # Check if specific subsets are requested
            if (
                hasattr(subset_config, "digiface5_subsets")
                and subset_config.digiface5_subsets
            ):
                target_ids = self._select_from_named_subsets(
                    subset_config, num_identities
                )
            else:
                target_ids = self._first_identities(num_identities)
        # Case 2: Only specific subsets requested (all identities from
        # those subsets)
        elif (
            subset_config
            and hasattr(subset_config, "digiface5_subsets")
            and subset_config.digiface5_subsets
        ):
            for subset in as_subset_list(subset_config.digiface5_subsets):
                target_ids.update(self._identities_of_spec(subset))
        else:
            # Default: first 33K identities from subset 1
            subset_ranges = self.get_subset_ranges()
            start_id, end_id = subset_ranges[1]
            target_ids = set(range(start_id, end_id + 1))
        return target_ids

    def _first_identities(self, num_identities):
        """The first ``num_identities`` identities of the release.

        Identities are taken in order from the start of subset 1.

        Raises
        ------
        ValueError
            If the release holds fewer than ``num_identities``.
        """
        all_ids = self._subset_identities(sorted(self.get_subset_ranges()))
        if num_identities > len(all_ids):
            raise ValueError(
                f"num_identities={num_identities} exceeds the "
                f"{len(all_ids)} identities DigiFace-1M5 holds"
            )
        return set(all_ids[:num_identities])

    def _select_from_named_subsets(self, subset_config, num_identities):
        """Select ``num_identities`` identities from the named subsets.

        Parameters
        ----------
        subset_config : DigiFace1M5SubsetConfig
            Supplies the named subsets and the seed.
        num_identities : int
            Identities the request asks for.

        Returns
        -------
        set of int
            A seeded sample when the mode is random, otherwise the
            first identities of the specifications in subset order.
            Either is drawn from :meth:`_pool`, so ``"500_2"`` bounds
            the draw to the first 500 identities of subset 2.

        Raises
        ------
        ValueError
            If the specifications name fewer than ``num_identities``.
        """
        import random

        all_ids = self._pool(subset_config)
        if num_identities > len(all_ids):
            raise ValueError(
                f"num_identities={num_identities} exceeds the "
                f"{len(all_ids)} identities of "
                f"{self._pool_label(subset_config)}"
            )
        if self.selection_mode == "random":
            generator = random.Random(
                getattr(subset_config, "random_seed", None)
            )
            return set(generator.sample(all_ids, num_identities))
        return set(all_ids[:num_identities])

    def _identities_of_spec(self, subset):
        """Return the identities one subset specification names.

        Parameters
        ----------
        subset : int or str
            A subset number or name, or ``"<size>_<subset>"`` for the
            first ``size`` identities of that subset.

        Returns
        -------
        list of int
            The identities named.

        Raises
        ------
        ValueError
            If ``size`` exceeds what the subset holds.
        """
        sized = _sized_subset(subset)
        if sized:
            size, subset_num = sized
            held = self._subset_identities([subset_num])
            if size > len(held):
                raise ValueError(
                    f"{subset!r} asks for {size} identities; "
                    f"subset {subset_num} holds {len(held)}"
                )
            return held[:size]
        return self._subset_identities([subset_number(subset)])

    def _extract_identities(
        self,
        zip_paths,
        target_ids,
        stimuli_dir,
        extracted_ids,
        events_data,
        files_per_identity=IMAGES_PER_IDENTITY,
    ):
        """Copy the selected identities out of the archives.

        Each identity contributes at most ``files_per_identity``
        images, the first the archive holds of it. ``extracted_ids``
        and ``events_data`` are added to in place, which is how the
        caller reads the result.
        """
        import zipfile

        taken = {}
        for zip_path in zip_paths:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    read = identity_from_member(member)
                    if read is None or read[0] not in target_ids:
                        continue
                    identity_id, image_name = read
                    if taken.get(identity_id, 0) >= files_per_identity:
                        continue
                    taken[identity_id] = taken.get(identity_id, 0) + 1
                    extract_member(zf, member, stimuli_dir / member)
                    extracted_ids.add(identity_id)
                    events_data.append(
                        _identity_event(member, identity_id, image_name)
                    )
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

    def download(self, *args, **kwargs):
        """Retrieve the selected stimuli and write the dataset.

        Returns the result dictionary, which carries ``dataset_dir`` and
        this dataset's own counts. The wrapper installed by
        ``BaseDatasetDownloader.__init_subclass__`` adds ``num_stimuli``,
        the README, the citation material and, on request, version
        control, so a subclass is responsible only for the retrieval.

        Raises
        ------
        FileExistsError
            If the dataset directory holds a set and ``force_download``
            is False, before any archive is fetched.
        """
        from ..bids import create_bids_structure
        from ..utils import download_file_with_progress
        from pathlib import Path

        config = self.config
        subset_config = config.subset_config
        # Refuses a request it cannot meet before anything is created
        urls = self.get_download_urls()
        dataset_dir = Path(self.get_dataset_dir())
        if not self.check_existing_dataset(kwargs.get("force_download")):
            self.log(f"Skipping download. Dataset exists at: {dataset_dir}")
            return {"dataset_dir": str(dataset_dir)}
        cache_dir = archive_cache_dir(config)
        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        stimuli_dir = structure["stimuli"]

        # Step 1: Download required zip files to cache, reusing cached ones
        zip_paths = self._fetch_archives(
            urls, cache_dir, download_file_with_progress
        )

        # Step 2: Determine which identity IDs to extract
        target_ids = self._select_target_identities(subset_config)

        # Step 3: Extract matching files from zip archives
        extracted_ids = set()
        events_data = []
        files_per_identity = images_per_identity(subset_config)
        self._extract_identities(
            zip_paths,
            target_ids,
            stimuli_dir,
            extracted_ids,
            events_data,
            files_per_identity,
        )

        # Step 4: Create the dataset metadata files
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
