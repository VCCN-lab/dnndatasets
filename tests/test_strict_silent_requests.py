"""Requests that are honoured as given or refused before any fetch.

DigiFace-1M5 takes at most ``files_per_category`` of the five images
of each identity, refuses more than five, and names such a set apart.
A size given in a subset specification such as ``"500_2"`` bounds the
identities a count is drawn from, and a count beyond it raises before
an archive is fetched. A request for several splits without
``split_ratios`` raises before an archive is fetched, and one with
ratios cuts each identity's images by them. DigiFace-1M72 refuses more
than its 72 images per identity before an archive is fetched.

ESC-50 keeps only the categories named, refuses a name the source does
not hold, names such a set apart, and reads ``categories`` from a
generic subset configuration. FSD50K and Natural-Sounds-165 read a
generic subset configuration as their own. FSD50K refuses
``categories``, which it does not read, and Natural-Sounds-165
refuses a ``random_seed``.

ImageNet-1K leaves a previous set's classes out of a counted
selection, and refuses a listed class the previous set holds. Food-101
never pads a listed selection, and refuses a listed class the previous
set holds, naming it.
"""

import csv
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dnndatasets import utils
from dnndatasets.audition import fsd50k
from dnndatasets.vision import digiface1m72
from dnndatasets.audition.esc50 import (
    Esc50Downloader,
    Esc50SubsetConfig,
    _write_stimuli,
)
from dnndatasets.audition.fsd50k import Fsd50kDownloader, Fsd50kSubsetConfig
from dnndatasets.audition.natural_sounds_165 import (
    NaturalSounds165Downloader,
    NaturalSounds165SubsetConfig,
)
from dnndatasets.base import DownloadConfig, SubsetConfig
from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)
from dnndatasets.vision.food101 import Food101Downloader, Food101SubsetConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

#: The first identity of DigiFace-1M5 subsets 1 and 2.
SUBSET_1_START = 100000
SUBSET_2_START = 133333

#: Every identity of DigiFace-1M5 subset 2.
SUBSET_2 = set(range(SUBSET_2_START, 166666))

#: The file name of the first DigiFace-1M5 archive.
FIVE_ARCHIVE = "subjects_100000-133332_5_imgs.zip"

#: Identities in the stand-in archive, each with five images.
FIVE_IDENTITIES = list(range(SUBSET_1_START, SUBSET_1_START + 3))

#: Stimuli per Natural-Sounds-165 category, as the assignment names them.
NS165_ASSIGNMENT = {
    "EngSpeech": ["stim12_background_speech", "stim45_conversation"],
    "Music": ["stim28_big_band_music", "stim33_bluegrass"],
    "AniVoc": ["stim116_dog_barking", "stim138_duck_quack"],
}

#: A commit the stand-in Hub reports as the head of every repository.
HUB_HEAD = "1" * 40

SAMPLE_RATE = 8000


class _Stopped(Exception):
    """Raised by a stand-in to end a download once it has been seen."""


class _Stream:
    """A stand-in for a Hugging Face dataset."""

    def __init__(self, rows):
        """Hold the rows to yield."""
        self.rows = rows

    def cast_column(self, *args, **kwargs):
        """Return the stream unchanged for any cast."""
        return self

    def __iter__(self):
        """Iterate over the rows."""
        return iter(self.rows)


def _wav_bytes():
    """A short silent clip, encoded as 16-bit WAV."""
    buffer = io.BytesIO()
    sf.write(
        buffer,
        np.zeros(SAMPLE_RATE // 10, dtype=np.float32),
        SAMPLE_RATE,
        format="WAV",
        subtype="PCM_16",
    )
    return buffer.getvalue()


def _events_rows(dataset_dir):
    """Every row of every events file at the root of ``dataset_dir``."""
    rows = []
    for events in sorted(Path(dataset_dir).glob("events*.tsv")):
        with open(events, newline="") as handle:
            rows.extend(csv.DictReader(handle, delimiter="\t"))
    return rows


# DigiFace-1M5.


@pytest.fixture
def fetched(monkeypatch):
    """Record every archive fetch; each reports that nothing arrived."""
    calls = []

    def _fetch(url, path, *args, **kwargs):
        """Record the URL and report that nothing was written."""
        calls.append(url)
        return False

    monkeypatch.setattr(utils, "download_file_with_progress", _fetch)
    monkeypatch.setattr(digiface1m72, "download_file_with_progress", _fetch)
    return calls


@pytest.fixture
def five_archive(tmp_path):
    """Cache the first DigiFace-1M5 archive, holding three identities
    of five images each, in the order the release numbers them."""
    cache = tmp_path / "cache"
    cache.mkdir()
    with zipfile.ZipFile(cache / FIVE_ARCHIVE, "w") as zf:
        for identity in FIVE_IDENTITIES:
            for image in range(5):
                zf.writestr(f"{identity}/{image}.png", b"image")
    return cache / FIVE_ARCHIVE


def _five(tmp_path, subset_config=None, **kwargs):
    """A quiet DigiFace-1M5 downloader writing under ``tmp_path``."""
    return DigiFace1M5Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path / "data"),
            cache_dir=str(tmp_path / "cache"),
            subset_config=subset_config,
            verbose=False,
        ),
        **kwargs,
    )


def test_digiface5_takes_at_most_files_per_category_of_each_identity(
    tmp_path, five_archive, fetched
):
    """Two images per identity give two images of each on disk, the
    first two the archive holds, and two events rows each."""
    subset_config = DigiFace1M5SubsetConfig(
        num_identities=3, files_per_category=2
    )

    result = _five(tmp_path, subset_config).download()

    stimuli = Path(result["dataset_dir"]) / "stimuli"
    taken = {
        identity: sorted(p.name for p in (stimuli / str(identity)).iterdir())
        for identity in FIVE_IDENTITIES
    }
    assert fetched == []
    assert taken == {
        identity: ["0.png", "1.png"] for identity in FIVE_IDENTITIES
    }
    assert len(_events_rows(result["dataset_dir"])) == 6


def test_digiface5_names_a_per_identity_count_apart():
    """Sets differing only in the images taken per identity are
    written under different directory names."""
    capped = DigiFace1M5SubsetConfig(num_identities=3, files_per_category=2)
    whole = DigiFace1M5SubsetConfig(num_identities=3)

    assert capped.to_suffix() != whole.to_suffix()


#: Requests DigiFace-1M5 cannot honour as given: the subset fields
#: (None for none), the downloader keywords, and what the refusal
#: names.
_FIVE_REFUSALS = [
    pytest.param(
        {"num_identities": 3, "files_per_category": 6},
        {},
        "files_per_category",
        id="more-images-than-published",
    ),
    pytest.param(
        {"digiface5_subsets": ["500_2"], "num_identities": 501},
        {},
        r"\b500\b",
        id="count-beyond-a-sized-subset",
    ),
    pytest.param(
        {"digiface5_subsets": ["500_1", "2"], "num_identities": 33834},
        {},
        r"\b33833\b",
        id="count-beyond-a-sized-and-a-whole-subset",
    ),
    pytest.param(
        None,
        {"subset_spec": 501, "digiface5_subsets": "500_2"},
        r"\b500\b",
        id="spec-count-beyond-a-sized-subset",
    ),
    pytest.param(
        {"num_identities": 3, "splits": ["train", "test"]},
        {},
        "split_ratios",
        id="several-splits-without-ratios",
    ),
]


@pytest.mark.parametrize("fields, kwargs, match", _FIVE_REFUSALS)
def test_a_digiface5_request_it_cannot_honour_is_refused_before_a_fetch(
    tmp_path, fetched, fields, kwargs, match
):
    """The request raises, naming what it asks beyond the release,
    without fetching an archive and before a dataset directory is
    created."""
    with pytest.raises(ValueError, match=match):
        subset_config = (
            None if fields is None else DigiFace1M5SubsetConfig(**fields)
        )
        _five(tmp_path, subset_config, **kwargs).download()

    assert fetched == []
    assert sorted((tmp_path / "data").glob("ds-*")) == []


def test_a_count_beside_a_sized_subset_is_drawn_within_its_size():
    """``"500_2"`` with 100 identities drawn at random draws them from
    the 500 the specification names."""
    downloader = DigiFace1M5Downloader(
        config=DownloadConfig(verbose=False), selection_mode="random"
    )
    subset_config = DigiFace1M5SubsetConfig(
        digiface5_subsets=["500_2"], num_identities=100, random_seed=42
    )

    selected = downloader._select_target_identities(subset_config)

    assert len(selected) == 100
    assert selected <= set(range(SUBSET_2_START, SUBSET_2_START + 500))


def test_a_count_filling_a_sized_and_a_whole_subset_takes_both():
    """``"500_1"`` and ``"2"`` hold 500 and 33,333 identities, so a
    count of their sum takes exactly those."""
    downloader = DigiFace1M5Downloader(config=DownloadConfig(verbose=False))
    subset_config = DigiFace1M5SubsetConfig(
        digiface5_subsets=["500_1", "2"], num_identities=33833
    )

    selected = downloader._select_target_identities(subset_config)

    assert selected == (
        set(range(SUBSET_1_START, SUBSET_1_START + 500)) | SUBSET_2
    )


def test_digiface5_cuts_each_identity_into_the_ratioed_splits(
    tmp_path, five_archive, fetched
):
    """Five images cut 0.6 to 0.4 give each identity three training
    and two test images."""
    subset_config = DigiFace1M5SubsetConfig(
        num_identities=3,
        splits=["train", "test"],
        split_ratios={"train": 0.6, "test": 0.4},
    )

    result = _five(tmp_path, subset_config).download()

    per_identity = {}
    for row in _events_rows(result["dataset_dir"]):
        per_identity.setdefault(row["identifier"], Counter())[
            row["split"]
        ] += 1
    assert fetched == []
    assert per_identity == {
        str(identity): Counter({"train": 3, "test": 2})
        for identity in FIVE_IDENTITIES
    }


def test_digiface72_more_images_than_published_is_refused_before_a_fetch(
    tmp_path, fetched
):
    """An identity holds 72 images, so 73 per identity raises, naming
    ``files_per_category``, without fetching an archive."""
    with pytest.raises(ValueError, match="files_per_category"):
        subset_config = DigiFace1M72SubsetConfig(
            digiface72_subsets=[1], num_identities=1, files_per_category=73
        )
        DigiFace1M72Downloader(
            config=DownloadConfig(
                data_dir=str(tmp_path / "data"),
                cache_dir=str(tmp_path / "cache"),
                subset_config=subset_config,
                verbose=False,
            )
        ).download()

    assert fetched == []


# ESC-50 categories.


def _esc50_rows():
    """Two ESC-50 rows each of ``dog`` and ``rain``, in fold 1."""
    clip = _wav_bytes()
    labelled = [("dog", 0), ("dog", 0), ("rain", 10), ("rain", 10)]
    return [
        {
            "fold": 1,
            "category": category,
            "target": target,
            "filename": f"1-{index}-A-{target}.wav",
            "audio": {"bytes": clip},
        }
        for index, (category, target) in enumerate(labelled)
    ]


def test_esc50_keeps_only_the_named_categories(tmp_path):
    """Naming ``dog`` writes the dog clips and nothing else."""
    subset_config = Esc50SubsetConfig(folds=[1], categories=["dog"])

    events = _write_stimuli(
        _esc50_rows(), subset_config, tmp_path / "stimuli", tmp_path
    )

    assert [row["category"] for row in events[1]] == ["dog", "dog"]


def test_an_esc50_category_the_source_does_not_hold_is_refused(tmp_path):
    """A name that is not an ESC-50 category raises, naming it."""
    with pytest.raises(ValueError, match="unicorn"):
        subset_config = Esc50SubsetConfig(
            folds=[1], categories=["dog", "unicorn"]
        )
        _write_stimuli(
            _esc50_rows(), subset_config, tmp_path / "stimuli", tmp_path
        )


def test_esc50_names_a_category_selection_apart(tmp_path):
    """Sets differing only in the categories named are written under
    different directory names: ``cat-`` counts the categories, and the
    request id tells two selections of one category apart."""
    selections = [
        Esc50SubsetConfig(categories=["dog"]),
        Esc50SubsetConfig(categories=["rain"]),
        Esc50SubsetConfig(),
    ]
    names = {
        Esc50Downloader(
            config=DownloadConfig(
                data_dir=str(tmp_path), subset_config=selection, verbose=False
            )
        )
        .get_dataset_dir()
        .name
        for selection in selections
    }

    assert len(names) == 3


def test_a_generic_configuration_naming_esc50_categories_is_honoured(
    tmp_path, monkeypatch, hub_api
):
    """``categories`` given on a generic subset configuration reaches
    the ESC-50 selection."""
    import datasets

    rows = _esc50_rows()
    monkeypatch.setattr(
        datasets, "load_dataset", lambda *a, **k: _Stream(rows)
    )
    hub_api(HUB_HEAD)
    downloader = Esc50Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=SubsetConfig(categories=["dog"]),
            verbose=False,
        )
    )

    result = downloader.download()

    written = _events_rows(result["dataset_dir"])
    assert [row["category"] for row in written] == ["dog", "dog"]


# FSD50K and Natural-Sounds-165 read a generic configuration.


def _fsd50k_sources(directory):
    """Write an eval ground truth, its vocabulary and a silent clip
    for each entry: two clips of Bark and one of Meow."""
    clips = {"1": ["Bark"], "2": ["Bark"], "3": ["Meow"]}
    truth_dir = directory / "ground_truth"
    truth_dir.mkdir()
    (truth_dir / "vocabulary.csv").write_text(
        "0,Bark,/m/05tny_\n1,Meow,/m/07qrkrw\n"
    )
    with open(truth_dir / "eval.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fname", "labels", "mids"])
        for name, labels in clips.items():
            writer.writerow([name, ",".join(labels), ""])
    audio_dir = directory / "audio"
    audio_dir.mkdir()
    for name in clips:
        (audio_dir / f"{name}.wav").write_bytes(_wav_bytes())
    return truth_dir, audio_dir


def test_a_generic_configuration_selects_fsd50k_splits_and_counts(
    tmp_path, monkeypatch
):
    """A generic configuration naming the eval split and one clip per
    category writes one clip of each of the two categories, from the
    eval split alone."""
    truth_dir, audio_dir = _fsd50k_sources(tmp_path)
    monkeypatch.setattr(
        fsd50k, "_ensure_audio", lambda *args, **kwargs: audio_dir
    )
    downloader = Fsd50kDownloader(
        config=DownloadConfig(
            data_dir=str(tmp_path / "data"),
            cache_dir=str(tmp_path / "cache"),
            subset_config=SubsetConfig(splits=["eval"], files_per_category=1),
            verbose=False,
        )
    )

    result = downloader.download(
        output_dir=str(tmp_path / "out"), ground_truth_dir=str(truth_dir)
    )

    assert result["samples_per_split"] == {"eval": 2}


def test_fsd50k_categories_is_refused(tmp_path, monkeypatch):
    """FSD50K selects categories by count, so naming them raises,
    naming ``categories`` and pointing to ``num_categories``."""
    truth_dir, audio_dir = _fsd50k_sources(tmp_path)
    monkeypatch.setattr(
        fsd50k, "_ensure_audio", lambda *args, **kwargs: audio_dir
    )

    with pytest.raises(
        ValueError, match=r"\bcategories\b.*\bnum_categories\b"
    ):
        subset_config = Fsd50kSubsetConfig(
            splits=["eval"], categories=["Bark"]
        )
        Fsd50kDownloader(
            config=DownloadConfig(
                data_dir=str(tmp_path / "data"),
                cache_dir=str(tmp_path / "cache"),
                subset_config=subset_config,
                verbose=False,
            )
        ).download(
            output_dir=str(tmp_path / "out"),
            ground_truth_dir=str(truth_dir),
        )


@pytest.fixture
def ns165_sources(tmp_path):
    """A Natural-Sounds-165 archive and its category assignment.

    The archive is one flat directory of wav files, as published, and
    the assignment file maps each stimulus to its category.
    """
    archive = tmp_path / "ns165.zip"
    rows = []
    with zipfile.ZipFile(archive, "w") as zf:
        for category, stems in NS165_ASSIGNMENT.items():
            for stem in stems:
                zf.writestr(f"naturalsounds165/{stem}.wav", _wav_bytes())
                rows.append(f"{stem},{category}")
    labels = tmp_path / "category_labels.csv"
    labels.write_text("\n".join(rows) + "\n")
    return archive, labels


def _ns165_download(tmp_path, sources, subset_config):
    """Download Natural-Sounds-165 from local sources into ``out``."""
    archive, labels = sources
    downloader = NaturalSounds165Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path / "data"),
            cache_dir=str(tmp_path / "cache"),
            subset_config=subset_config,
            verbose=False,
        )
    )
    return downloader.download(
        output_dir=str(tmp_path / "out"),
        archive_path=str(archive),
        category_labels_path=str(labels),
    )


def _generic_with_own_fields():
    """A generic configuration carrying the Natural-Sounds-165 fields,
    set on the instance as the command line sets them."""
    subset_config = SubsetConfig()
    subset_config.supercategories = ["Music"]
    subset_config.files_per_supercategory = 1
    return subset_config


def _generic_with_generic_fields():
    """A generic configuration counting categories and files."""
    return SubsetConfig(categories=["Music"], files_per_category=1)


@pytest.mark.parametrize(
    "build",
    [_generic_with_own_fields, _generic_with_generic_fields],
    ids=["own-fields", "generic-fields"],
)
def test_a_generic_configuration_selects_natural_sounds_165_clips(
    tmp_path, ns165_sources, build
):
    """One Music clip is asked for, and one Music clip is written."""
    result = _ns165_download(tmp_path, ns165_sources, build())

    assert result["supercategories"] == ["Music"]
    assert result["num_samples"] == 1


@pytest.mark.parametrize(
    "build",
    [
        lambda: NaturalSounds165SubsetConfig(
            files_per_supercategory=1, random_seed=3
        ),
        lambda: SubsetConfig(random_seed=3),
    ],
    ids=["own-class", "generic"],
)
def test_a_natural_sounds_165_seed_is_refused(tmp_path, ns165_sources, build):
    """Natural-Sounds-165 draws nothing at random, so a seed raises,
    naming the field."""
    with pytest.raises(ValueError, match="random_seed"):
        _ns165_download(tmp_path, ns165_sources, build())


# ImageNet-1K exclusion without a WordNet node.


@pytest.fixture
def imagenet(tmp_path):
    """An ImageNet-1K downloader writing into a temporary directory."""
    return ImageNet1KDownloader(
        config=DownloadConfig(data_dir=str(tmp_path / "data"), verbose=False)
    )


def _imagenet_set(root, class_ids):
    """Write the directories a constructed ImageNet-1K set holds."""
    for class_id in class_ids:
        (root / "stimuli" / "validation" / f"class_{class_id:04d}").mkdir(
            parents=True
        )
    return str(root)


@pytest.mark.parametrize("mode", ["sequential", "random"])
def test_a_counted_imagenet_selection_leaves_out_an_existing_set(
    imagenet, tmp_path, mode
):
    """A previous set holding classes 0 to 994 leaves five, and a
    count of five takes exactly those."""
    existing = _imagenet_set(tmp_path / "existing", range(995))
    subset_config = ImageNet1KSubsetConfig(
        num_categories=5,
        category_selection_mode=mode,
        random_seed=3,
        exclude_existing_dataset=existing,
    )

    selected = imagenet._resolve_category_selection(subset_config)

    assert sorted(selected) == list(range(995, 1000))


def test_a_counted_imagenet_selection_left_short_is_refused(
    imagenet, tmp_path
):
    """A previous set holding all but three classes leaves too few for
    a count of five, which raises, naming the count."""
    existing = _imagenet_set(tmp_path / "existing", range(997))
    subset_config = ImageNet1KSubsetConfig(
        num_categories=5, exclude_existing_dataset=existing
    )

    with pytest.raises(ValueError, match="num_categories"):
        imagenet._resolve_category_selection(subset_config)


def test_a_listed_imagenet_class_an_existing_set_holds_is_refused(
    imagenet, tmp_path
):
    """Listing a class the previous set holds raises, naming it."""
    existing = _imagenet_set(tmp_path / "existing", [437])
    subset_config = ImageNet1KSubsetConfig(
        category_ids=[3, 437], exclude_existing_dataset=existing
    )

    with pytest.raises(ValueError, match="437"):
        imagenet._resolve_category_selection(subset_config)


# Food-101 exclusion with a listed selection.


def _stop(subset_config, selected_categories):
    """Stand in for the retrieval, ending the download with the
    categories it was handed."""
    raise _Stopped(sorted(selected_categories))


def _food101_set(root, names_by_id):
    """Write the directories a constructed Food-101 set holds."""
    for class_id, name in names_by_id.items():
        (root / "stimuli" / "train" / f"{class_id:03d}_{name}").mkdir(
            parents=True
        )
    return str(root)


def _food101(tmp_path, monkeypatch, **fields):
    """A Food-101 downloader that resolves names offline and stops
    where it would start retrieving."""
    downloader = Food101Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path / "data"),
            subset_config=Food101SubsetConfig(**fields),
            verbose=False,
        )
    )
    monkeypatch.setattr(
        downloader,
        "get_category_names",
        downloader._get_fallback_category_names,
    )
    monkeypatch.setattr(downloader, "_download_selected", _stop)
    return downloader


@pytest.mark.parametrize(
    "fields",
    [{"categories": ["apple_pie", "baklava"]}, {"category_ids": [0, 2]}],
    ids=["names", "ids"],
)
def test_a_listed_food101_selection_is_not_padded(
    tmp_path, monkeypatch, fields
):
    """Two listed classes, neither held by the previous set, are the
    two retrieved."""
    existing = _food101_set(tmp_path / "existing", {3: "beef_carpaccio"})
    downloader = _food101(
        tmp_path, monkeypatch, exclude_existing_dataset=existing, **fields
    )

    with pytest.raises(_Stopped) as stopped:
        downloader.download()

    assert stopped.value.args[0] == [0, 2]


def test_a_listed_food101_class_an_existing_set_holds_is_refused(
    tmp_path, monkeypatch
):
    """Listing a class the previous set holds raises, naming it."""
    existing = _food101_set(tmp_path / "existing", {1: "baby_back_ribs"})
    downloader = _food101(
        tmp_path,
        monkeypatch,
        categories=["apple_pie", "baby_back_ribs"],
        exclude_existing_dataset=existing,
    )

    with pytest.raises(ValueError, match="baby_back_ribs"):
        downloader.download()
