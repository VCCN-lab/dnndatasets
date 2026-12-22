"""Tests for merging source sets and for the citation material.

A merged set gives each (dataset, category) pair one label that is
the same in every split, carries each source row's category in its
``category`` column, refuses a source without that column or a
source stimulus that is not on disk, and removes only the temporary
files its own run wrote. The
citation README shows a regeneration call that runs, the two routes
to a boilerplate configuration agree, and the command line reports
the installed version. Library code prints nothing unless verbose
output was asked for.
"""

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pytest

from dnndatasets.base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
)
from dnndatasets.citations import dataset_boilerplate
from dnndatasets.citations.auto_save import (
    _extract_boilerplate_config,
    create_citation_files,
    save_citation_boilerplate_on_download,
)
from dnndatasets.citations.dataset_boilerplate import (
    BoilerplateConfig,
    BoilerplateMixin,
    generate_dataset_boilerplate,
)
from dnndatasets.cli.main import create_parser
from dnndatasets.cross_dataset import MultiDatasetDownloader
from dnndatasets.events import CATEGORY_COLUMN
from dnndatasets.provenance import package_version
from dnndatasets.vision.food101 import Food101SubsetConfig

#: Name of the dataset directory the citation tests write into.
_DATASET_DIR_NAME = "ds-food101_split-test_cat-20_fpc-20"

#: The citation the Food-101 stubs declare.
_CITATION = "Bossard et al. ECCV 2014"

#: Items each fake source writes per category and split.
_ITEMS_PER_CATEGORY = 2


class _SourceDownloader:
    """Writes a source set holding the categories it was asked for.

    Each requested category gets two items in every requested split,
    with the category in the ``category`` column. The stimuli named in
    ``missing`` are listed in the events file but not written to disk,
    and a source whose name is in ``without_category`` writes no
    ``category`` column, as a set written before that column existed.
    """

    def __init__(
        self,
        name: str,
        config: DownloadConfig,
        missing=(),
        without_category=(),
    ):
        """Keep the dataset name, its configuration and the omissions."""
        self.name = name
        self.config = config
        self.missing = set(missing)
        self.without_category = name in without_category

    def download(self) -> Dict[str, Any]:
        """Write the source set and return its directory."""
        root = Path(self.config.data_dir) / f"ds-{self.name}"
        subset = self.config.subset_config
        for split in subset.splits:
            rows = _write_split(root, split, subset.categories, self.missing)
            events = pd.DataFrame(rows)
            if self.without_category:
                events = events.drop(columns=CATEGORY_COLUMN)
            events.to_csv(root / f"events_{split}.tsv", sep="\t", index=False)
        return {"dataset_dir": str(root)}


def _write_split(
    root: Path, split: str, categories: List[str], missing
) -> List[Dict[str, str]]:
    """Write one split's stimuli and return its events rows."""
    rows = []
    for category in categories:
        folder = root / "stimuli" / category
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(_ITEMS_PER_CATEGORY):
            name = f"{category}_{split}_{index}.jpg"
            if name not in missing:
                (folder / name).write_bytes(b"stimulus")
            rows.append(
                {
                    "identity_folder": category,
                    "stim_file": f"stimuli/{category}/{name}",
                    "identifier": name,
                    CATEGORY_COLUMN: category,
                }
            )
    return rows


@pytest.fixture
def sources(monkeypatch):
    """Replace the downloader factory with one writing fake sources.

    Returns the record of what the merge asked for: the configuration
    of every source download, the stimuli each fake source should
    list but leave off disk, and the sources to write without a
    ``category`` column.
    """
    record = SimpleNamespace(configs=[], missing=set(), without_category=set())

    def create(name, config=None, **kwargs):
        """Return a fake source downloader and record its config."""
        record.configs.append(config)
        return _SourceDownloader(
            name, config, record.missing, record.without_category
        )

    monkeypatch.setattr(
        "dnndatasets.registry.create_dataset_downloader", create
    )
    monkeypatch.setattr(
        "dnndatasets.cross_dataset.create_dataset_downloader",
        create,
        raising=False,
    )
    return record


@pytest.fixture
def data_dir(tmp_path):
    """The directory a merge writes into."""
    return tmp_path / "data"


def _queue(merger: MultiDatasetDownloader) -> MultiDatasetDownloader:
    """Queue two Food-101 categories and one ImageNet-1K category."""
    merger.add_category("food101", "pizza")
    merger.add_category("food101", "sushi")
    merger.add_category("imagenet1k", "n01440764")
    return merger


def _labels_by_category(result: Dict[str, Any]) -> Dict[str, set]:
    """Collect the labels each merged category carries in any split."""
    labels: Dict[str, set] = {}
    for events_file in result["events_files"].values():
        events = pd.read_csv(events_file, sep="\t")
        for category, label in zip(events["identity_folder"], events["label"]):
            labels.setdefault(category, set()).add(int(label))
    return labels


def test_each_merged_category_has_one_label_in_every_split(sources, data_dir):
    """Every (dataset, category) pair carries one label, the same in
    the train and test splits, and no two pairs share a label."""
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir))

    result = merger.download(splits=["train", "test"])
    labels = _labels_by_category(result)

    assert sorted(labels) == [
        "food101_pizza",
        "food101_sushi",
        "imagenet1k_n01440764",
    ]
    for category, carried in labels.items():
        assert len(carried) == 1, f"{category} carries {carried}"
    assert len({min(carried) for carried in labels.values()}) == 3


def test_a_missing_source_stimulus_is_refused_by_name(sources, data_dir):
    """A source stimulus listed in the events but absent from disk
    raises FileNotFoundError naming it, and no merged events file is
    written."""
    sources.missing.add("sushi_train_1.jpg")
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir))

    with pytest.raises(FileNotFoundError, match="sushi_train_1.jpg"):
        merger.download(splits=["train"])

    assert not list(data_dir.glob("ds-*/events_*.tsv"))


def test_a_merged_set_carries_each_rows_category(sources, data_dir):
    """Every merged events row names the category its source row
    gives in the ``category`` column."""
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir))

    result = merger.download(splits=["train", "test"])

    categories: Dict[str, set] = {}
    for events_file in result["events_files"].values():
        events = pd.read_csv(events_file, sep="\t")
        for folder, category in zip(
            events["identity_folder"], events[CATEGORY_COLUMN]
        ):
            categories.setdefault(folder, set()).add(category)
    assert categories == {
        "food101_pizza": {"pizza"},
        "food101_sushi": {"sushi"},
        "imagenet1k_n01440764": {"n01440764"},
    }


def test_a_source_without_the_category_column_is_refused(sources, data_dir):
    """A source whose events file has no ``category`` column raises a
    ValueError naming the column and the source before any stimulus
    is copied or merged events file written."""
    sources.without_category.add("imagenet1k")
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir))

    with pytest.raises(ValueError, match="category.*imagenet1k"):
        merger.download(splits=["train"])

    assert not list(data_dir.glob("ds-*/stimuli/*/*"))
    assert not list(data_dir.glob("ds-*/events_*.tsv"))


def test_a_merge_removes_only_what_its_run_wrote(sources, data_dir):
    """Content under ``data_dir/_temp`` that the run did not write
    survives the merge, and the run's own source downloads are gone,
    leaving the merged set beside what was there before."""
    kept = data_dir / "_temp" / "earlier" / "notes.txt"
    kept.parent.mkdir(parents=True)
    kept.write_text("written before the merge")
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir))

    result = merger.download(splits=["train"])

    assert kept.read_text() == "written before the merge"
    for config in sources.configs:
        assert not Path(config.data_dir).exists(), config.data_dir
    assert sorted(path.name for path in data_dir.iterdir()) == sorted(
        ["_temp", Path(result["dataset_dir"]).name]
    )


def test_a_merged_description_states_no_bids_version(sources, data_dir):
    """A merged set's description leaves BIDSVersion out, as every set
    the package writes does."""
    result = _queue(MultiDatasetDownloader(data_dir=data_dir)).download(
        splits=["train"]
    )

    description = json.loads(
        (Path(result["dataset_dir"]) / "dataset_description.json").read_text()
    )
    assert "BIDSVersion" not in description


def test_merges_of_other_categories_get_their_own_names(
    sources, data_dir, readable_name
):
    """Two merges of as many categories, one of them another, are
    written to two directories, each name ending with its request
    id."""
    names = []
    for categories in (["pizza", "sushi"], ["pizza", "ramen"]):
        merger = MultiDatasetDownloader(data_dir=data_dir)
        for category in categories:
            merger.add_category("food101", category)
        names.append(Path(merger.download(["train"])["dataset_dir"]).name)

    for name in names:
        readable_name(name)
    assert names[0] != names[1]


def test_a_quiet_merge_prints_nothing(sources, data_dir, capsys):
    """A merge with verbose output off prints nothing and asks each
    source download for no verbose output either."""
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir, verbose=False))

    merger.download(splits=["train"])
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == ""
    assert sources.configs
    assert not any(config.verbose for config in sources.configs)


def test_a_verbose_merge_reports_where_it_wrote(sources, data_dir, capsys):
    """A merge with verbose output on names the merged set it wrote."""
    merger = _queue(MultiDatasetDownloader(data_dir=data_dir, verbose=True))

    result = merger.download(splits=["train"])

    assert Path(result["dataset_dir"]).name in capsys.readouterr().out


@pytest.fixture
def described_dataset(tmp_path):
    """A dataset directory holding only its description record."""
    dataset_dir = tmp_path / _DATASET_DIR_NAME
    dataset_dir.mkdir()
    (dataset_dir / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "food101",
                "DatasetVersion": "1.0",
                "HowToAcknowledge": _CITATION,
                "GeneratedBy": [
                    {
                        "Name": "dnndatasets",
                        "Configuration": {
                            "num_categories": 20,
                            "files_per_category": 20,
                            "random_seed": 42,
                            "splits": ["test"],
                        },
                    }
                ],
            }
        )
    )
    return dataset_dir


def _regeneration_snippet(readme: str) -> str:
    """Return the indented code block that imports the regenerator."""
    lines = readme.splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if "import generate_dataset_boilerplate" in line
    )
    block = []
    for line in lines[start:]:
        if line and not line.startswith(" "):
            break
        block.append(line)
    return textwrap.dedent("\n".join(block))


def test_the_readme_regeneration_call_runs(described_dataset, monkeypatch):
    """The code the citation README shows runs from the directory
    holding the dataset and rebuilds that dataset's boilerplate."""
    files = create_citation_files(
        described_dataset,
        BoilerplateConfig(dataset_name="food101"),
        "food101",
        {
            "name": "Food-101",
            "description": "101 food categories.",
            "citation": _CITATION,
        },
    )
    snippet = _regeneration_snippet(files["readme"].read_text())
    rebuilt = []
    rebuild = dataset_boilerplate.generate_boilerplate_from_download

    def spy(dataset_dir, output_format="text"):
        """Record the directory a rebuild was asked for."""
        rebuilt.append(Path(dataset_dir).resolve())
        return rebuild(dataset_dir, output_format)

    monkeypatch.setattr(
        dataset_boilerplate, "generate_boilerplate_from_download", spy
    )
    monkeypatch.chdir(described_dataset.parent)

    exec(compile(snippet, "README.txt", "exec"), {})

    assert rebuilt == [described_dataset.resolve()]


class _Described(BoilerplateMixin):
    """A boilerplate source configured with a Food-101 subset."""

    def __init__(self, subset_config: Food101SubsetConfig):
        """Keep a download configuration around the subset."""
        self.config = DownloadConfig(subset_config=subset_config)

    @property
    def info(self) -> DatasetInfo:
        """Return Food-101 metadata."""
        return DatasetInfo(
            name="food101",
            description="101 food categories.",
            citation="Bossard et al. ECCV 2014",
            version="1.0",
        )


@pytest.fixture
def described():
    """A boilerplate source whose categories were sampled at random."""
    return _Described(
        Food101SubsetConfig(
            num_categories=5,
            files_per_category=4,
            splits=["train"],
            category_selection_mode="random",
            random_seed=7,
        )
    )


def test_both_boilerplate_configurations_agree(described):
    """The mixin and the download path build the same configuration,
    and the mixin's paragraph states the random selection."""
    from_mixin = described._build_boilerplate_config()

    assert from_mixin == _extract_boilerplate_config(described)
    assert from_mixin.category_selection_mode == "random"
    assert "sampled at random" in described.generate_boilerplate()


def test_the_version_option_reports_the_installed_version(capsys):
    """``--version`` prints the version of the installed package."""
    with pytest.raises(SystemExit):
        create_parser().parse_args(["--version"])

    assert package_version() in capsys.readouterr().out


class _CitedStub(BaseDatasetDownloader):
    """A downloader whose citation material is written by hand."""

    @property
    def info(self) -> DatasetInfo:
        """Return metadata with a citation and a homepage."""
        return DatasetInfo(
            name="stub",
            description="A set written for the test.",
            citation="Nobody et al. Journal of Nothing, 2026",
            homepage="https://example.invalid/",
            retrieval_modes=("bulk",),
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Return no dataset, so the shared duties do nothing."""
        return {}


def test_citation_files_are_reported_only_when_verbose(
    described_dataset, capsys
):
    """A quiet downloader writes its citation files silently; a
    verbose one names the directory they were written to."""
    quiet = _CitedStub(config=DownloadConfig(verbose=False))
    save_citation_boilerplate_on_download(quiet, described_dataset, {})
    assert capsys.readouterr().out == ""

    loud = _CitedStub(config=DownloadConfig(verbose=True))
    files = save_citation_boilerplate_on_download(loud, described_dataset, {})
    assert str(files["directory"]) in capsys.readouterr().out


class _FixedText(BoilerplateMixin):
    """A boilerplate source with fixed text."""

    def generate_boilerplate(self, output_format="text", **kwargs):
        """Return fixed text for any format."""
        return "Fixed boilerplate."


@pytest.mark.parametrize("file_format", ["txt", "both"])
def test_saving_boilerplate_prints_nothing(tmp_path, capsys, file_format):
    """``save_boilerplate`` writes the file it was given and prints
    nothing."""
    _FixedText().save_boilerplate(tmp_path / "methods.txt", file_format)

    assert (tmp_path / "methods.txt").read_text() == "Fixed boilerplate."
    assert capsys.readouterr().out == ""


def test_regenerating_boilerplate_to_a_file_prints_nothing(
    described_dataset, tmp_path, capsys
):
    """``generate_dataset_boilerplate`` saves to the named path and
    prints nothing."""
    target = tmp_path / "methods.txt"

    generate_dataset_boilerplate(described_dataset, save_to=target)

    assert "We used" in target.read_text()
    assert capsys.readouterr().out == ""
