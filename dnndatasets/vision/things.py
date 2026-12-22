"""THINGS: 1,854 object concepts and their naturalistic images.

The OSF repository publishes two image sets under different terms,
and ``edition`` chooses between them.

``"cc0"`` is THINGSplus: one image per concept, 1,854 in all, CC0,
drawn from Flickr, Pexels, Pikrepo, Pixabay and Wikimedia Commons. A
set built from it may be shared.

``"full"`` is THINGS: 26,107 images across the same concepts, roughly
fourteen each. Their copyright belongs to their owners, and the
repository releases them for research and educational use under fair
use, with commercial use, reproduction, distribution and modification
not permitted without the owners' consent. Two things follow. The
archive is read entry by entry and each image is written byte for
byte, since re-encoding one is a modification. A set built from it
carries a warning that it may not be redistributed.

The archive password is published on OSF beside a note reading "By
using this password for unzipping the images, I confirm that I have
read and agree to the license agreement". Using it is the act of
agreeing, so it is not carried here: the user accepts the terms,
takes the password, and supplies it as
``DownloadConfig(password=...)``.

Only the images the selection asks for are fetched. The archives are
read over HTTP byte ranges, so fifty concepts at five images each
transfer 250 images out of roughly five gigabytes.
"""

import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..access import AccessRequirement, resolve_credential
from ..base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    category_count,
    coerce_subset_config,
    per_category_quota,
)
from ..bids import (
    create_bids_structure,
    create_dataset_description,
    create_events_files,
    write_dataset_description,
)
from ..naming import entity_value
from ..provenance import generated_by, subset_info
from ..remote_zip import RemoteZip, http_range_fetcher, remote_size

#: The OSF repository both editions and all the metadata come from.
THINGS_HOMEPAGE = "https://osf.io/jum2f/"

#: Where the licence and the password note are read and accepted.
THINGS_LICENSE_URL = "https://osf.io/jum2f/"

#: The archives, by edition.
ARCHIVE_URLS = {
    "cc0": "https://osf.io/download/wb36u/",
    "full": "https://osf.io/download/rdxy2/",
}

#: The directory each edition keeps its images under.
CC0_PREFIX = "object_images_CC0"
FULL_PREFIX = "object_images"
PREFIXES = {"cc0": CC0_PREFIX, "full": FULL_PREFIX}

#: The editions the repository publishes.
EDITIONS = ("cc0", "full")

#: How many concepts the database covers, and how many images each
#: edition holds of them.
NUM_CONCEPTS = 1854
NUM_SAMPLES = {"cc0": 1854, "full": 26107}
ARCHIVE_SIZE_GB = {"cc0": 1.18, "full": 5.02}

#: What each edition's images may be used for.
LICENSES = {
    "cc0": "CC0 1.0 Universal (THINGSplus images)",
    "full": (
        "Owners' copyright; research and educational use under fair "
        "use. Commercial use, reproduction, distribution and "
        "modification are not permitted without the owners' consent."
    ),
}
LICENSE_IDS = {"cc0": "CC0-1.0", "full": "LicenseRef-THINGS-research-only"}

THINGS_CITATION = (
    "Hebart, M. N., Dickter, A. H., Kidder, A., Kwok, W. Y., "
    "Corriveau, A., Van Wicklin, C., & Baker, C. I. (2019). THINGS: "
    "A database of 1,854 object concepts and more than 26,000 "
    "naturalistic object images. PLoS ONE, 14(10), e0223792."
)
THINGSPLUS_CITATION = (
    "Stoinski, L. M., Perkuhn, J., & Hebart, M. N. (2024). THINGSplus: "
    "New norms and metadata for the THINGS database of 1854 object "
    "concepts and 26,107 natural object images. Behavior Research "
    "Methods, 56, 1583-1603."
)

#: The authors of the publication each edition's images come from.
AUTHORS = {
    "cc0": ("Stoinski, L. M.", "Perkuhn, J.", "Hebart, M. N."),
    "full": (
        "Hebart, M. N.",
        "Dickter, A. H.",
        "Kidder, A.",
        "Kwok, W. Y.",
        "Corriveau, A.",
        "Van Wicklin, C.",
        "Baker, C. I.",
    ),
}


@dataclass
class ThingsSubsetConfig(SubsetConfig):
    """Which THINGS images to take.

    Attributes
    ----------
    edition
        ``"cc0"`` for the 1,854 CC0 images, one per concept, which may
        be shared; ``"full"`` for the 26,107 images released for
        research use only. See the module docstring.
    num_categories
        How many concepts to take, when ``categories`` names none.
    """

    edition: str = "cc0"
    num_categories: Optional[int] = None

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        ``edition-`` names the edition, followed by the parts the
        generic configuration writes, such as ``cat-`` counting the
        concepts, whether they are named or counted, and ``fpc-`` for
        the images taken per concept.
        """
        parts = [f"edition-{entity_value(self.edition)}"]
        selection = super().to_suffix(include_split=include_split)
        if selection != "full":
            parts.append(selection)
        if self.num_categories is not None and not self.categories:
            parts.append(f"cat-{self.num_categories}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)

    def __post_init__(self) -> None:
        """Refuse an edition the repository does not publish."""
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()
        if self.edition not in EDITIONS:
            raise ValueError(
                f"{self.edition!r} is not a THINGS edition. Available: "
                f"{', '.join(EDITIONS)}."
            )


def parse_entry_name(name: str, edition: str) -> Optional[Tuple[str, str]]:
    """The concept and filename an archive entry holds, or None.

    The editions are laid out differently (the CC0 archive is flat
    and the full archive holds a directory per concept), so a name is
    read under one edition's rules and not the other's. A name that is
    not an image of this edition is not one.
    """
    prefix = PREFIXES[edition]
    parts = name.strip("/").split("/")
    if not name.endswith(".jpg") or parts[0] != prefix:
        return None
    if edition == "cc0":
        if len(parts) != 2:
            return None
        return parts[1][: -len(".jpg")], parts[1]
    if len(parts) != 3:
        return None
    return parts[1], parts[2]


def concepts_in(entries: Sequence[Any], edition: str) -> List[str]:
    """The concepts an archive holds images of, read off the archive."""
    found = set()
    for entry in entries:
        parsed = parse_entry_name(entry.name, edition)
        if parsed:
            found.add(parsed[0])
    return sorted(found)


def select_concepts(
    available: Sequence[str],
    categories: Optional[Sequence[str]] = None,
    num_categories: Optional[int] = None,
    random_seed: Optional[int] = None,
) -> List[str]:
    """Choose which concepts to keep.

    An explicit list wins over a count: naming concepts is the more
    specific request.

    Raises
    ------
    ValueError
        If a named concept is not one the archive holds, or
        ``num_categories`` is below one or above the concepts the
        archive holds.
    """
    if categories:
        unknown = sorted(set(categories) - set(available))
        if unknown:
            raise ValueError(
                f"THINGS has no concepts named {unknown}. Concepts are "
                f"the object words, such as 'aardvark' or 'zucchini'."
            )
        return sorted(categories)

    count = category_count(num_categories, len(available), len(available))
    pool = sorted(available)
    if count == len(pool):
        return pool
    if random_seed is None:
        return pool[:count]
    return sorted(random.Random(random_seed).sample(pool, count))


def select_entries(
    entries: Sequence[Any],
    edition: str,
    concepts: Optional[Sequence[str]] = None,
    files_per_category: Optional[int] = None,
    random_seed: Optional[int] = None,
    exclude: Iterable[str] = (),
) -> List[Any]:
    """The entries to fetch, capped per concept.

    ``exclude`` names entries to leave out by the archive path an
    events row records as its ``source_ref``, and they are dropped
    before the cap is applied, so a concept short by an excluded image
    fills from the ones that remain.

    The draw is seeded where a seed is given, so a request rebuilds to
    the same images; without one the first the archive lists are
    taken.
    """
    wanted = set(concepts) if concepts else None
    excluded = set(exclude)

    grouped: Dict[str, List[Any]] = {}
    for entry in entries:
        if getattr(entry, "is_dir", False) or entry.name in excluded:
            continue
        parsed = parse_entry_name(entry.name, edition)
        if not parsed:
            continue
        concept, _ = parsed
        if wanted is not None and concept not in wanted:
            continue
        grouped.setdefault(concept, []).append(entry)

    chosen: List[Any] = []
    for concept in sorted(grouped):
        held = sorted(grouped[concept], key=lambda item: item.name)
        quota = per_category_quota(len(held), files_per_category)
        if quota >= len(held):
            chosen.extend(held)
            continue
        if random_seed is None:
            chosen.extend(held[:quota])
            continue
        drawn = random.Random(f"{random_seed}:{concept}").sample(held, quota)
        chosen.extend(sorted(drawn, key=lambda item: item.name))
    return chosen


def _write_entries(
    archive: RemoteZip,
    wanted: Sequence[Any],
    edition: str,
    password: Optional[bytes],
    stimuli_dir: Path,
    labels: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Write the selected images byte for byte and return their rows.

    Parameters
    ----------
    archive : RemoteZip
        The archive of the edition.
    wanted : sequence of entries
        The selected archive entries, in the order written.
    edition : str
        The edition the entry names are read for.
    password : bytes or None
        The archive password, or None for the CC0 edition.
    stimuli_dir : Path
        Directory the images are written under, by concept.
    labels : Dict[str, int]
        Integer label of each selected concept.

    Returns
    -------
    List[Dict[str, Any]]
        One events row per image.
    """
    rows: List[Dict[str, Any]] = []
    for entry in wanted:
        concept, filename = parse_entry_name(entry.name, edition)
        target = stimuli_dir / concept
        target.mkdir(parents=True, exist_ok=True)
        (target / filename).write_bytes(archive.read(entry, pwd=password))
        rows.append(
            {
                "source_ref": entry.name,
                "identity_folder": concept,
                "label": labels[concept],
                "category": concept,
                "split": "n/a",
                "image": filename,
                "database": "THINGS",
                "stim_file": f"stimuli/{concept}/{filename}",
            }
        )
    return rows


class ThingsDownloader(BaseDatasetDownloader):
    """Fetch THINGS images from the OSF repository."""

    #: The configuration class this dataset selects by.
    subset_config_class = ThingsSubsetConfig

    #: What THINGS calls a stimulus's category.
    category_original_name = "concept"

    @property
    def edition(self) -> str:
        """Which edition this download reads.

        A configuration without an edition reads the CC0 edition.

        Raises
        ------
        ValueError
            If the edition given is not one the repository publishes.
        """
        subset_config = getattr(self.config, "subset_config", None)
        edition = getattr(subset_config, "edition", None)
        if edition is None:
            return "cc0"
        if edition not in EDITIONS:
            raise ValueError(
                f"{edition!r} is not a THINGS edition. Available: "
                f"{', '.join(EDITIONS)}."
            )
        return edition

    @property
    def info(self) -> DatasetInfo:
        """Describe the edition this download reads.

        The licence and the gate differ between the editions, so the
        record describes what is on disk. The CC0 edition declares no
        access requirement.
        """
        edition = self.edition
        return DatasetInfo(
            name="things",
            description=(
                "1,854 object concepts with naturalistic images, "
                "selected for concreteness and nameability and used "
                "to compare human and model representations."
            ),
            homepage=THINGS_HOMEPAGE,
            license=LICENSES[edition],
            license_id=LICENSE_IDS[edition],
            citation=(
                THINGSPLUS_CITATION if edition == "cc0" else THINGS_CITATION
            ),
            size_gb=ARCHIVE_SIZE_GB[edition],
            num_samples=NUM_SAMPLES[edition],
            num_classes=NUM_CONCEPTS,
            modality="image",
            source_urls=(ARCHIVE_URLS[edition],),
            source_ref_form="archive-path",
            retrieval_modes=("bulk",),
            tasks=["image-classification"],
            tags=["vision", "object-concepts", "representational-similarity"],
            has_predefined_splits=False,
            access=(
                None
                if edition == "cc0"
                else AccessRequirement(
                    credential="password",
                    obtain_url=THINGS_LICENSE_URL,
                    instructions=(
                        "Read LICENSE.txt in the OSF repository and the "
                        "note in password_images.txt; using the password "
                        "it gives is how the licence is accepted."
                    ),
                )
            ),
        )

    def get_download_urls(self) -> List[str]:
        """The archive this edition reads."""
        return [ARCHIVE_URLS[self.edition]]

    def warn_about_redistribution(self) -> None:
        """Report that the full edition's images may not be shared.

        Said where the set is built. The CC0 edition says nothing:
        a warning that fires
        either way teaches the reader to ignore it.
        """
        if self.edition == "cc0":
            return
        warnings.warn(
            "the THINGS images may not be redistributed, reproduced or "
            "modified without their owners' consent, so this set must "
            "not go into a container, a published dataset or a shared "
            "archive. Build it from edition='cc0' for a set that may "
            "be shared.",
            stacklevel=2,
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Fetch the requested concepts and images.

        For the full edition the credential is resolved first, so a
        download without one refuses before the archive is contacted.
        Each image is written byte for byte; its licence does not
        permit modification.
        """
        config = self.config or DownloadConfig()
        edition = self.edition
        password = (
            None
            if edition == "cc0"
            else resolve_credential(self.info, config).encode("utf-8")
        )
        self.warn_about_redistribution()

        subset = coerce_subset_config(config.subset_config, ThingsSubsetConfig)
        url = ARCHIVE_URLS[edition]
        timeout = getattr(config, "timeout", 300)
        archive = RemoteZip(
            http_range_fetcher(url, timeout=timeout),
            remote_size(url, timeout=timeout),
        )
        entries = archive.entries()

        concepts = select_concepts(
            concepts_in(entries, edition),
            categories=subset.categories,
            num_categories=subset.num_categories,
            random_seed=subset.random_seed,
        )
        wanted = select_entries(
            entries,
            edition,
            concepts=concepts,
            files_per_category=subset.files_per_category,
            random_seed=subset.random_seed,
            exclude=self.excluded_item_refs,
        )

        dataset_dir = self.get_dataset_dir()
        paths = create_bids_structure(dataset_dir)
        labels = {concept: index for index, concept in enumerate(concepts)}

        rows = _write_entries(
            archive, wanted, edition, password, paths["stimuli"], labels
        )

        self._describe_and_record(dataset_dir, subset, concepts, rows)
        return {
            "dataset_dir": str(dataset_dir),
            "edition": edition,
            "concepts": len(concepts),
            "images": len(rows),
        }

    def _describe_and_record(
        self, dataset_dir, subset, concepts, rows
    ) -> None:
        """Write the description and the events file."""
        write_dataset_description(
            dataset_dir,
            create_dataset_description(
                name=self.info.name,
                description=self.info.description,
                authors=list(AUTHORS[self.edition]),
                license=self.info.stated_license,
                homepage=self.info.homepage,
                citation=self.info.citation,
                version=self.info.version,
                subset_info=(
                    subset_info(
                        subset,
                        resolved_categories=concepts,
                        source_splits=self.source_splits,
                        item_selection=(
                            "seeded"
                            if subset.random_seed is not None
                            else "source-order"
                        ),
                    )
                    if subset
                    else None
                ),
                generated_by=generated_by(subset) if subset else None,
            ),
        )
        if rows:
            rows.sort(key=lambda row: (row["identity_folder"], row["image"]))
            create_events_files(
                dataset_dir=dataset_dir,
                split=None,
                events_data=rows,
                category_original_name=self.category_original_name,
            )
