"""
Integration code for adding boilerplate generation to dataset downloaders.

Add these methods to your BaseDatasetDownloader class or create a mixin.
"""

from typing import Optional, Union, Dict, List
from pathlib import Path
import json
from dataclasses import dataclass, fields
from fractions import Fraction

from dnndatasets.citations import references
from dnndatasets.quotas import split_shares

#: Listed categories up to this many are named in the paragraph; a
#: longer list is counted and left to the dataset's description.
MAX_NAMED_CATEGORIES = 20

#: Largest denominator a ratio is written as a fraction with.
_MAX_RATIO_DENOMINATOR = 12


def _escape_latex(text: str) -> str:
    """Escape the characters LaTeX reserves."""
    for character in ("&", "%", "_", "#", "$"):
        text = text.replace(character, f"\\{character}")
    return text


def _full_stop(text: str) -> str:
    """Return ``text`` ending in a full stop, question or exclamation."""
    text = text.rstrip()
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _ratio_text(value: float) -> str:
    """Write a split ratio as a short decimal, or as a simple fraction.

    A ratio with at most two decimals keeps them (``0.75``); one a
    fraction with a small denominator states exactly is written as that
    fraction (``2/3``); anything else is rounded to two decimals.
    """
    if round(value, 2) == value:
        return f"{value:g}"
    fraction = Fraction(value).limit_denominator(_MAX_RATIO_DENOMINATOR)
    if abs(float(fraction) - value) < 1e-9:
        return f"{fraction.numerator}/{fraction.denominator}"
    return f"{value:.2f}"


def recorded_item_selection(dataset_dir) -> Optional[str]:
    """Return how a written set says its items were selected.

    Read from ``SubsetInfo.ItemSelection`` in the set's
    ``dataset_description.json``; None when the set has no description
    or the description does not say.

    Parameters
    ----------
    dataset_dir : str or Path
        Directory of a written set.

    Returns
    -------
    str or None
        ``'seeded'``, ``'source-order'``, or None.
    """
    description = Path(dataset_dir) / "dataset_description.json"
    if not description.is_file():
        return None
    record = json.loads(description.read_text())
    return (record.get("SubsetInfo") or {}).get("ItemSelection")


def _render(generator, config, output_format, include_citation=False):
    """Render ``config`` in one of the documented output formats.

    Shared by :meth:`BoilerplateMixin.generate_boilerplate` and by
    :func:`generate_boilerplate_from_download`, so a paragraph rebuilt
    from a written dataset matches the one its download produces.
    """
    if output_format == "text":
        if include_citation:
            return generator.generate_methods_section(
                config, include_citation=True
            )
        return generator.generate(config)
    if output_format == "latex":
        if include_citation:
            return generator.generate_latex_section(
                config, include_citation=True
            )
        return generator.generate_latex(config)
    if output_format == "both":
        return {
            "text": generator.generate(config),
            "latex": generator.generate_latex(config),
            "citation": generator.generate_citation(),
        }
    if output_format in ("dict", "json"):
        rendered = {
            "description": generator.generate(config),
            "description_latex": generator.generate_latex(config),
            "citation": generator.generate_citation(),
            "dataset_name": generator.info["name"],
            "dataset_url": generator.info["url"],
        }
        if output_format == "json":
            return json.dumps(rendered, indent=2)
        return rendered
    raise ValueError(
        f"Unknown output_format: {output_format!r}. Use one of "
        f"'text', 'latex', 'both', 'dict' or 'json'."
    )


@dataclass
class BoilerplateConfig:
    """Configuration for boilerplate generation."""

    dataset_name: str
    version: Optional[str] = None
    splits: Optional[List[str]] = None
    num_categories: Optional[int] = None
    categories: Optional[List[str]] = None
    category_names: Optional[List[str]] = None
    category_ids: Optional[List[str]] = None
    semantic_categories: Optional[List[str]] = None
    files_per_category: Optional[int] = None
    total_files: Optional[int] = None
    exclude_existing_dataset: Optional[str] = None
    streaming: bool = False
    random_seed: Optional[int] = None
    category_selection_mode: Optional[str] = None
    # The hierarchy query a selection came from, and how its items were
    # distributed. Without these the paragraph cannot say where the
    # categories were drawn from or how many went to each split.
    parent_category: Optional[str] = None
    max_depth: Optional[int] = None
    split_ratios: Optional[Dict[str, float]] = None
    # How the items were drawn, as the written set records it:
    # 'seeded' or 'source-order'. None when it is not known.
    item_selection: Optional[str] = None


def config_from_downloader(downloader) -> BoilerplateConfig:
    """Build the boilerplate configuration of a downloader.

    The fields are read from the downloader's subset configuration; a
    downloader without one is described by its name alone.

    Parameters
    ----------
    downloader : object
        A downloader with ``info`` and, optionally, ``config``.

    Returns
    -------
    BoilerplateConfig
        Configuration for boilerplate generation.
    """
    name = downloader.info.name
    config = getattr(downloader, "config", None)
    subset_config = getattr(config, "subset_config", None)
    if not subset_config:
        return BoilerplateConfig(dataset_name=name)

    read = {
        field.name: getattr(subset_config, field.name, None)
        for field in fields(BoilerplateConfig)
        if field.name not in ("dataset_name", "version", "streaming")
    }
    return BoilerplateConfig(
        dataset_name=name,
        version=getattr(downloader.info, "version", None),
        streaming=getattr(subset_config, "streaming", False),
        **read,
    )


def declared_info(info) -> Dict[str, Optional[str]]:
    """Read the metadata a dataset declares, as a generator takes it.

    Parameters
    ----------
    info : DatasetInfo
        The catalogue entry of the dataset.

    Returns
    -------
    dict
        The name, description, homepage, citation, licence and version,
        each None where the dataset declares none.
    """
    return {
        field: getattr(info, field, None)
        for field in (
            "name",
            "description",
            "homepage",
            "citation",
            "license",
            "version",
        )
    }


def _declared(value) -> Optional[str]:
    """Return a declared value, or None where it is unset or blank."""
    if value is None or not str(value).strip():
        return None
    return value


def _generator_info(dataset_name: str, dataset_info: Optional[Dict]):
    """The metadata a generator renders, holding only declared values.

    Raises
    ------
    ValueError
        If the dataset declares no citation, which the methods
        paragraph cites.
    """
    given = dataset_info or {}
    citation = _declared(given.get("citation"))
    if citation is None:
        raise ValueError(
            f"{dataset_name} declares no citation, and the methods "
            f"paragraph cites the dataset; declare the publisher's "
            f"citation in the dataset's metadata"
        )
    return {
        "name": _declared(given.get("name")) or dataset_name,
        "url": _declared(given.get("homepage")) or _declared(given.get("url")),
        "citation": citation,
        "description": _declared(given.get("description")),
        "license": _declared(given.get("license")),
        "version": _declared(given.get("version")),
    }


class DatasetBoilerplateGenerator:
    """Generator for dataset citation boilerplate text."""

    def __init__(self, dataset_name: str, dataset_info: Optional[Dict] = None):
        """Initialize boilerplate generator.

        Parameters
        ----------
        dataset_name : str
            Name of the dataset.
        dataset_info : dict, optional
            Dictionary with dataset metadata (citation, homepage,
            description, licence, version). A field the dataset does
            not declare is held as None and left out of the text.

        Raises
        ------
        ValueError
            If ``dataset_info`` declares no citation.
        """
        self.dataset_name = dataset_name
        self.info = _generator_info(dataset_name, dataset_info)

    def narrative(
        self,
        config: BoilerplateConfig,
        escape: bool = False,
        cite_key: Optional[str] = None,
    ) -> str:
        """Describe a constructed dataset as a methods paragraph.

        The same sentences reach the plain-text and the LaTeX file, so
        a reader copies the same words whichever they open.

        Parameters
        ----------
        config : BoilerplateConfig
            The specification the dataset was built from.
        escape : bool, optional
            Escape the characters LaTeX reserves.
        cite_key : str, optional
            Cite the source with ``\\citep{cite_key}`` in place of its
            free-text citation.

        Returns
        -------
        str
            The paragraph, ready to paste.
        """
        body = [self._selection_sentence(config)]
        body.append(self._items_sentence(config))
        if config.streaming:
            body.append("The dataset was downloaded in streaming mode")
        sentences = [self._source_sentence(escape, cite_key)]
        sentences += [_escape_latex(s) if escape else s for s in body if s]
        return ". ".join(sentences) + "."

    def _source_sentence(self, escape: bool, cite_key: Optional[str]) -> str:
        """Name the source and cite it, by key or by its free text."""
        name = self.info["name"]
        if cite_key:
            name = _escape_latex(name) if escape else name
            return f"We used {name} \\citep{{{cite_key}}}"
        sentence = f"We used {name} ({self.info['citation']})"
        return _escape_latex(sentence) if escape else sentence

    @staticmethod
    def _listed_categories(config: BoilerplateConfig) -> Optional[list]:
        """Return the categories the configuration lists, if it lists
        any: by ID, by name, or in the inherited ``categories`` field."""
        for listed in (
            config.category_ids,
            config.category_names,
            config.categories,
        ):
            if listed:
                return list(listed)
        return None

    def _selection_sentence(self, config: BoilerplateConfig) -> str:
        """How many categories were taken, from where, and how."""
        listed = self._listed_categories(config)
        count = config.num_categories or (len(listed) if listed else None)
        if count is None:
            # An exclusion is a fact about the dataset whether or not
            # the count was recorded, so it is not lost with it.
            if config.exclude_existing_dataset:
                return (
                    "We excluded the categories of the dataset at "
                    f"{config.exclude_existing_dataset}"
                )
            return ""

        clause = f"We selected {count} categories"
        if listed:
            return clause + self._listing_clause(config, listed)
        if config.parent_category:
            clause += f" beneath the WordNet node '{config.parent_category}'"
            if config.max_depth is not None:
                clause += f" at a maximum depth of {config.max_depth}"
        if config.semantic_categories:
            clause += (
                " from the semantic groups "
                f"{', '.join(config.semantic_categories)}"
            )
        if config.category_selection_mode == "random":
            clause += ", sampled at random"
            if config.random_seed is not None:
                clause += (
                    " with a fixed random seed " f"(seed={config.random_seed})"
                )
        elif config.category_selection_mode:
            clause += ", taken in order"
        return clause + self._exclusion_clause(config)

    @staticmethod
    def _exclusion_clause(config: BoilerplateConfig) -> str:
        """Name the dataset whose categories were held out, if any."""
        if not config.exclude_existing_dataset:
            return ""
        return (
            ", excluding the categories of the dataset at "
            f"{config.exclude_existing_dataset}"
        )

    def _listing_clause(self, config: BoilerplateConfig, listed) -> str:
        """Name listed categories, or say where a long list is kept.

        A listed selection takes the categories as given, so the
        selection mode is left out.
        """
        if len(listed) <= MAX_NAMED_CATEGORIES:
            named = f" ({', '.join(str(entry) for entry in listed)})"
        else:
            named = (
                ", listed under SubsetInfo in the dataset's "
                "dataset_description.json"
            )
        return named + self._exclusion_clause(config)

    @staticmethod
    def _drawing_clause(config: BoilerplateConfig) -> str:
        """Say how the items were drawn, where the set records it."""
        if config.item_selection == "seeded":
            if config.random_seed is not None:
                return (
                    " with a fixed random seed " f"(seed={config.random_seed})"
                )
            return " at random"
        if config.item_selection == "source-order":
            return ", in the order the source lists them"
        return ""

    def _items_sentence(self, config: BoilerplateConfig) -> str:
        """How many items per category, how drawn, and how split."""
        if not config.files_per_category:
            if config.total_files:
                return f"We sampled {config.total_files} items in total"
            return ""

        sentence = (
            f"From each category we sampled {config.files_per_category} "
            f"items{self._drawing_clause(config)}"
        )
        shares = self._split_shares(config)
        if shares:
            sentence += f", distributed across the {shares}"
        elif config.splits:
            named = (
                ", ".join(config.splits)
                if isinstance(config.splits, list)
                else config.splits
            )
            sentence += f", from the {named} split(s)"
        return sentence

    @staticmethod
    def _split_shares(config: BoilerplateConfig) -> str:
        """Name each split, its share of the items, and the ratio.

        The counts are the download's own, so that the paragraph
        describes the set that was written. A split the ratios do not
        name still receives items, and its share is reported as the
        fraction of the budget those items are.
        """
        if not config.split_ratios or not config.files_per_category:
            return ""
        requested = config.splits or sorted(config.split_ratios)
        shares = split_shares(
            config.files_per_category, requested, config.split_ratios
        )
        if not shares:
            return ""
        named = [f"{split} ({count})" for split, count in shares.items()]
        budget = config.files_per_category
        ratios = " to ".join(
            _ratio_text(config.split_ratios.get(split, count / budget))
            for split, count in shares.items()
        )
        return f"{' and '.join(named)} splits at a ratio of {ratios}"

    def generate(self, config: BoilerplateConfig) -> str:
        """Generate the plain text boilerplate.

        Parameters
        ----------
        config : BoilerplateConfig
            Configuration object containing dataset parameters.

        Returns
        -------
        str
            Plain text boilerplate description.
        """
        lines = [f"Dataset: {self.info['name']}"]
        if config.version:
            lines.append(f"Version: {config.version}")
        lines.append("")
        if self.info["description"]:
            lines.extend([_full_stop(self.info["description"]), ""])
        lines.append(self.narrative(config))
        return "\n".join(lines)

    def generate_latex(
        self, config: BoilerplateConfig, cite_key: Optional[str] = None
    ) -> str:
        """Generate the LaTeX boilerplate.

        The dataset's description comes first, closed with a full stop,
        and the methods paragraph follows it.

        Parameters
        ----------
        config : BoilerplateConfig
            Configuration object containing dataset parameters.
        cite_key : str, optional
            Cite the source with ``\\citep{cite_key}`` in place of its
            free-text citation.

        Returns
        -------
        str
            LaTeX-formatted boilerplate description.
        """
        parts = [self.narrative(config, escape=True, cite_key=cite_key)]
        if self.info["description"]:
            description = _full_stop(self.info["description"])
            parts.insert(0, _escape_latex(description))
        return " ".join(parts)

    def generate_latex_section(
        self,
        config: BoilerplateConfig,
        section_title: str = "Dataset",
        include_citation: bool = False,
    ) -> str:
        """Generate LaTeX section with optional citation.

        Parameters
        ----------
        config : BoilerplateConfig
            Configuration object containing dataset parameters.
        section_title : str, optional
            Title for the LaTeX section (default: "Dataset").
        include_citation : bool, optional
            Cite the source with ``\\citep`` in the sentence naming it,
            keyed by the dataset name as in ``citation.bib``
            (default: False).

        Returns
        -------
        str
            LaTeX-formatted section with boilerplate.
        """
        cite_key = None
        if include_citation:
            cite_key = self.dataset_name.replace("-", "_").replace(" ", "_")
        lines = [f"\\subsection{{{section_title}}}", ""]
        lines.append(self.generate_latex(config, cite_key=cite_key))
        return "\n".join(lines)

    def generate_citation(self) -> str:
        """Return the BibTeX entry for the source dataset.

        The fields come from :mod:`dnndatasets.citations.references`,
        which transcribes what each dataset declares. A dataset with
        no entry there gets one carrying its declared citation
        verbatim.
        """
        entry = references.bibtex_for(self.dataset_name)
        if entry is not None:
            return entry
        return references.bibtex_from_citation(
            self.dataset_name, self.info["citation"]
        )

    def generate_methods_section(
        self, config: BoilerplateConfig, include_citation: bool = False
    ) -> str:
        """Generate methods section with optional citation.

        Parameters
        ----------
        config : BoilerplateConfig
            Configuration object containing dataset parameters.
        include_citation : bool, optional
            Whether to include citation (default: False).

        Returns
        -------
        str
            Plain text methods section.
        """
        return self.generate(config)


def _info_from_description(record):
    """The generator's dataset metadata, taken from a written record."""
    links = record.get("ReferencesAndLinks") or []
    return {
        "name": record.get("Name"),
        "homepage": links[0] if links else None,
        "citation": record.get("HowToAcknowledge"),
        "description": record.get("Description"),
    }


def _config_from_description(record):
    """Rebuild the specification a dataset was built from.

    ``GeneratedBy`` keeps the configuration under the parameter names of
    the class that produced it, which are the field names
    :class:`BoilerplateConfig` takes. Keys the dataclass does not
    declare are dropped:
    a configuration may carry fields the paragraph says nothing about.
    A ``GeneratedBy`` entry without a configuration describes a
    download that selected nothing, which is the whole dataset.

    Raises
    ------
    ValueError
        If the record has no ``Name`` or no ``GeneratedBy``.
    """
    for key in ("Name", "GeneratedBy"):
        if not record.get(key):
            raise ValueError(
                f"the dataset record has no {key}, which the methods "
                f"paragraph is rebuilt from"
            )
    recorded = record["GeneratedBy"][0].get("Configuration") or {}
    declared = {field.name for field in fields(BoilerplateConfig)}
    declared -= {"dataset_name", "version", "item_selection"}
    return BoilerplateConfig(
        dataset_name=record["Name"],
        version=record.get("DatasetVersion"),
        item_selection=(record.get("SubsetInfo") or {}).get("ItemSelection"),
        **{k: v for k, v in recorded.items() if k in declared},
    )


def generate_boilerplate_from_download(
    dataset_dir, output_format: str = "text"
):
    """Rebuild the methods paragraph of a dataset already on disk.

    Everything needed is in the dataset's own
    ``dataset_description.json``: ``GeneratedBy`` records the
    configuration it was built from. The paragraph is rendered by the
    generator the download path uses, so it matches what that download
    wrote.

    Parameters
    ----------
    dataset_dir : str or Path
        A directory holding a ``dataset_description.json``.
    output_format : str, optional
        ``'text'``, ``'latex'``, ``'both'``, ``'dict'`` or ``'json'``.

    Returns
    -------
    str or dict
        The paragraph in the requested format.

    Raises
    ------
    FileNotFoundError
        If the directory carries no description to rebuild from.
    ValueError
        If ``output_format`` is not one of the five above, or the
        record has no ``Name``, ``GeneratedBy`` or
        ``HowToAcknowledge``.
    """
    description = Path(dataset_dir) / "dataset_description.json"
    if not description.is_file():
        raise FileNotFoundError(
            f"no dataset_description.json in {dataset_dir}: the methods "
            f"paragraph is rebuilt from the record a download wrote"
        )

    record = json.loads(description.read_text())
    config = _config_from_description(record)
    generator = DatasetBoilerplateGenerator(
        config.dataset_name, _info_from_description(record)
    )
    return _render(generator, config, output_format)


class BoilerplateMixin:
    """
    Mixin to add boilerplate generation capabilities to dataset downloaders.

    This mixin should be added to your BaseDatasetDownloader or specific
    downloader classes (ImageNet1KDownloader, Food101Downloader, etc.)
    """

    def generate_boilerplate(
        self, output_format: str = "text", include_citation: bool = False
    ) -> Union[str, Dict[str, str]]:
        """
        Generate boilerplate text describing this dataset configuration.

        Parameters
        ----------
        output_format : str, optional
            Output format - 'text', 'latex', 'both', 'dict', or 'json'
            (default: 'text').
        include_citation : bool, optional
            Whether to include citation in text/latex format (default: False).

        Returns
        -------
        str or dict
            Boilerplate description in requested format.

        Raises
        ------
        ValueError
            If the dataset declares no citation.

        Examples:
            >>> downloader = ImageNet1KDownloader(config=my_config)
            >>> boilerplate = downloader.generate_boilerplate()
            >>> print(boilerplate)
            "We used ImageNet-1K (Russakovsky et al., 2015)..."

            >>> # Get LaTeX version
            >>> latex = downloader.generate_boilerplate(
            ...     output_format='latex'
            ... )

            >>> # Get both text and LaTeX
            >>> both = downloader.generate_boilerplate(output_format='both')
            >>> print(both['text'])
            >>> print(both['latex'])

            >>> # Get with citation
            >>> methods_text = downloader.generate_boilerplate(
            ...     include_citation=True
            ... )

            >>> # Get as dictionary
            >>> info = downloader.generate_boilerplate(output_format='dict')
            >>> print(info['description'])
            >>> print(info['description_latex'])
            >>> print(info['citation'])
        """
        config = self._build_boilerplate_config()
        generator = DatasetBoilerplateGenerator(
            self.info.name, declared_info(self.info)
        )

        return _render(generator, config, output_format, include_citation)

    def _build_boilerplate_config(self) -> BoilerplateConfig:
        """Build the boilerplate configuration of this downloader.

        The configuration is the one :func:`config_from_downloader`
        builds, which the citation files written at download time use
        as well.
        """
        return config_from_downloader(self)

    def save_boilerplate(
        self,
        output_path: Union[str, Path],
        format: str = "txt",
        include_citation: bool = True,
    ):
        """
        Save boilerplate text to a file.

        Parameters
        ----------
        output_path : str or Path
            Path to save the boilerplate.
        format : str, optional
            File format - 'txt', 'tex', 'md', 'json', or 'both'
            (default: 'txt').
        include_citation : bool, optional
            Whether to include citation (for txt/tex/md)
            (default: True).

        Raises
        ------
        ValueError
            If ``format`` is none of the formats listed above.

        Examples:
            >>> downloader.save_boilerplate(
            ...     'dataset_description.txt'
            ... )
            >>> downloader.save_boilerplate(
            ...     'dataset_section.tex', format='tex'
            ... )
            >>> downloader.save_boilerplate('dataset_info.json', format='json')
            >>> downloader.save_boilerplate('methods.md', format='md')
            >>> # Creates .txt and .tex
            >>> downloader.save_boilerplate('dataset', format='both')
        """
        output_path = Path(output_path)

        if format == "both":
            self._save_text_and_latex(output_path, include_citation)
            return

        content = self._boilerplate_for_format(format, include_citation)

        with open(output_path, "w") as f:
            f.write(content)

    def _save_text_and_latex(
        self, output_path: Path, include_citation: bool
    ) -> None:
        """Save the text and LaTeX versions next to each other.

        Parameters
        ----------
        output_path : Path
            Path whose suffix is replaced by ``.txt`` and ``.tex``.
        include_citation : bool
            Whether to include the citation in both versions.
        """
        base_path = output_path.with_suffix("")

        # Save text version
        text_content = self.generate_boilerplate(
            output_format="text", include_citation=include_citation
        )
        text_path = base_path.with_suffix(".txt")
        with open(text_path, "w") as f:
            f.write(text_content)

        # Save LaTeX version
        latex_content = self.generate_boilerplate(
            output_format="latex", include_citation=include_citation
        )
        latex_path = base_path.with_suffix(".tex")
        with open(latex_path, "w") as f:
            f.write(latex_content)

    def _boilerplate_for_format(
        self, format: str, include_citation: bool
    ) -> str:
        """Generate the boilerplate written for one file format.

        Parameters
        ----------
        format : str
            One of 'txt', 'tex', 'md' or 'json'.
        include_citation : bool
            Whether to include the citation (txt, tex and md).

        Returns
        -------
        str
            The file content.

        Raises
        ------
        ValueError
            If ``format`` is none of the formats listed above.
        """
        if format == "json":
            return self.generate_boilerplate(output_format="json")
        if format == "tex":
            return self.generate_boilerplate(
                output_format="latex", include_citation=include_citation
            )
        if format == "md":
            # Markdown format
            text_content = self.generate_boilerplate(
                output_format="text", include_citation=include_citation
            )
            return f"# Dataset Description\n\n{text_content}\n"
        if format == "txt":
            return self.generate_boilerplate(
                output_format="text", include_citation=include_citation
            )
        raise ValueError(
            f"format must be 'txt', 'tex', 'md', 'json' or 'both'; "
            f"got {format!r}."
        )


# Standalone function for generating from existing datasets
def generate_dataset_boilerplate(
    dataset_dir: Union[str, Path],
    output_format: str = "text",
    save_to: Optional[Union[str, Path]] = None,
) -> Union[str, Dict[str, str]]:
    """
    Generate boilerplate text from an existing dataset directory.

    Parameters
    ----------
    dataset_dir : str or Path
        Path to downloaded dataset directory.
    output_format : str, optional
        ``'text'``, ``'latex'``, ``'both'``, ``'dict'`` or ``'json'``
        (default: ``'text'``).
    save_to : str or Path, optional
        Path the boilerplate is written to; a dictionary is written as
        JSON.

    Returns
    -------
    str or dict
        Boilerplate description in requested format.

    Raises
    ------
    FileNotFoundError
        If ``dataset_dir`` holds no ``dataset_description.json``.
    ValueError
        If ``output_format`` is not one of the five above.

    Examples:
        >>> # Generate from existing dataset
        >>> text = generate_dataset_boilerplate('./dnndatasets/ds-imagenet1k')
        >>> print(text)

        >>> # Save to file
        >>> generate_dataset_boilerplate(
        ...     './dnndatasets/ds-food101',
        ...     save_to='food101_methods.txt'
        ... )
    """
    result = generate_boilerplate_from_download(dataset_dir, output_format)

    if save_to:
        save_path = Path(save_to)
        with open(save_path, "w") as f:
            if isinstance(result, dict):
                json.dump(result, f, indent=2)
            else:
                f.write(result)

    return result
