"""
Automatic boilerplate generation and saving to dataset directory.

This module provides functionality to automatically generate and save
boilerplate citation text when datasets are downloaded.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Union

from .dataset_boilerplate import (
    DatasetBoilerplateGenerator,
    BoilerplateConfig,
    config_from_downloader,
    recorded_item_selection,
)

# Body of README.txt in every citation directory, filled by
# ``str.format`` with ``dataset_name``, ``underline``,
# ``dataset_dir_name`` and ``timestamp``.
_CITATION_README_TEMPLATE = """Citation Files for {dataset_name}
{underline}

This directory contains automatically generated citation and boilerplate text
for use in publications. These files describe exactly how you configured and
downloaded this dataset.

Files in this Directory
-----------------------

1. boilerplate.txt
   - Plain text description of your dataset configuration
   - Use in: Microsoft Word, Google Docs, or any text editor
   - Copy and paste into your Methods section

2. boilerplate.tex
   - LaTeX-formatted description with proper citation commands
   - Use in: LaTeX documents, Overleaf, academic papers
   - Copy the \\subsection{{Dataset}} block into your paper
   - Citations use natbib format (\\citep{{...}})

3. citation.bib
   - BibTeX citation entry
   - Add this to your references.bib file
   - Required for LaTeX documents

4. README.txt
   - This file with usage instructions

Quick Start
-----------

FOR WORD/GOOGLE DOCS:
1. Open boilerplate.txt
2. Copy the text under "Plain Text Version"
3. Paste into your Methods section
4. Add the citation manually to your references

FOR LATEX:
1. Open boilerplate.tex
2. Copy the \\subsection{{Dataset}} block
3. Paste into your Methods section
4. Open citation.bib
5. Add the BibTeX entry to your .bib file
6. Compile your document

Example Usage
-------------

WORD/GOOGLE DOCS:

    Methods

    Dataset

    [Paste content from boilerplate.txt here]

    All images were resized to 224×224 pixels and normalized...

LATEX:

    \\documentclass{{article}}
    \\usepackage{{natbib}}

    \\begin{{document}}

    \\section{{Methods}}

    [Paste content from boilerplate.tex here]

    All images were resized to $224 \\times 224$ pixels...

    \\bibliographystyle{{plainnat}}
    \\bibliography{{references}}

    \\end{{document}}

Best Practices
--------------

1. Review the boilerplate text before using it
2. Add details about your specific preprocessing or augmentation
3. Include the random seed if you used random sampling (already included)
4. Mention any modifications you made to the dataset
5. Keep these files with your dataset for reproducibility

Regeneration
------------

To rebuild the methods paragraph from this dataset's
dataset_description.json, run the following from the directory that
holds {dataset_dir_name}:

    from dnndatasets.citations.api import generate_dataset_boilerplate

    # Rebuild the plain text paragraph and save it next to the dataset
    result = generate_dataset_boilerplate(
        '{dataset_dir_name}',
        output_format='text',
        save_to='{dataset_dir_name}_methods.txt'
    )

More Information
----------------

For complete documentation on citation generation, see:
- Documentation: https://VCCN-lab.github.io/dnndatasets/usage.html
- Examples: https://VCCN-lab.github.io/dnndatasets/auto_examples/index.html

Contact
-------

If you have questions about citing this dataset:
1. Check the boilerplate.txt and boilerplate.tex files
2. Refer to the dataset documentation
3. Contact the dataset authors (see citation.bib)

Last Generated: {timestamp}
"""


def create_citation_files(
    dataset_dir: Union[str, Path],
    config: BoilerplateConfig,
    dataset_name: str,
    dataset_info: Optional[dict] = None,
) -> Dict[str, Path]:
    """Create citation boilerplate files in the dataset directory.

    Creates the following structure:
    dataset_dir/
        sourcedata/
            citation/
                boilerplate.txt      # Plain text version
                boilerplate.tex      # LaTeX version
                citation.bib         # BibTeX citation
                README.txt           # Usage instructions

    Parameters
    ----------
    dataset_dir : str or Path
        Root directory of the dataset.
    config : BoilerplateConfig
        Boilerplate configuration.
    dataset_name : str
        Name of the dataset.
    dataset_info : dict, optional
        Dictionary with dataset metadata (citation, homepage,
        description, etc.).

    Returns
    -------
    Dict[str, Path]
        Dictionary mapping file types to their paths.

    Raises
    ------
    ValueError
        If ``dataset_info`` declares no citation.
    """
    dataset_dir = Path(dataset_dir)

    generator = DatasetBoilerplateGenerator(dataset_name, dataset_info)
    citation_dir = dataset_dir / "sourcedata" / "citation"
    citation_dir.mkdir(parents=True, exist_ok=True)

    text_file = _write_text_boilerplate(citation_dir, generator, config)
    latex_file = _write_latex_boilerplate(citation_dir, generator, config)
    bib_file = _write_bibtex(citation_dir, generator)

    readme_file = _write_readme(
        citation_dir, generator, dataset_dir.resolve().name
    )

    return {
        "text": text_file,
        "latex": latex_file,
        "bibtex": bib_file,
        "readme": readme_file,
        "directory": citation_dir,
    }


def _write_text_boilerplate(
    citation_dir: Path,
    generator: DatasetBoilerplateGenerator,
    config: BoilerplateConfig,
) -> Path:
    """Write ``boilerplate.txt`` with the plain text description.

    Parameters
    ----------
    citation_dir : Path
        Directory the file is written to.
    generator : DatasetBoilerplateGenerator
        Generator for the dataset being described.
    config : BoilerplateConfig
        Boilerplate configuration.

    Returns
    -------
    Path
        Path of the written file.
    """
    text_boilerplate = generator.generate(config)
    text_file = citation_dir / "boilerplate.txt"
    with open(text_file, "w") as f:
        f.write("Dataset Description for Publications\n")
        f.write("=" * 60 + "\n\n")
        f.write("Plain Text Version (for Word, Google Docs, etc.)\n")
        f.write("-" * 60 + "\n\n")
        f.write(text_boilerplate)
        f.write("\n\n")
        f.write("Citation\n")
        f.write("-" * 60 + "\n\n")
        f.write(f"{generator.info['citation']}\n")
        if generator.info["url"]:
            f.write("\nFor complete citation information, see:\n")
            f.write(f"{generator.info['url']}\n")
    return text_file


def _write_latex_boilerplate(
    citation_dir: Path,
    generator: DatasetBoilerplateGenerator,
    config: BoilerplateConfig,
) -> Path:
    """Write ``boilerplate.tex`` with the LaTeX dataset subsection.

    Parameters
    ----------
    citation_dir : Path
        Directory the file is written to.
    generator : DatasetBoilerplateGenerator
        Generator for the dataset being described.
    config : BoilerplateConfig
        Boilerplate configuration.

    Returns
    -------
    Path
        Path of the written file.
    """
    latex_boilerplate = generator.generate_latex_section(
        config, section_title="Dataset", include_citation=True
    )
    latex_file = citation_dir / "boilerplate.tex"
    with open(latex_file, "w") as f:
        f.write("% Dataset Description for Publications\n")
        f.write("% " + "=" * 58 + "\n")
        f.write("%\n")
        f.write("% LaTeX Version\n")
        f.write(
            "% Copy the \\subsection{Dataset} block below into your paper\n"
        )
        f.write("% Add the BibTeX citation to your .bib file\n")
        f.write("%\n")
        f.write("% " + "=" * 58 + "\n\n")
        f.write(latex_boilerplate)
    return latex_file


def _write_bibtex(
    citation_dir: Path, generator: DatasetBoilerplateGenerator
) -> Path:
    """Write ``citation.bib`` with the dataset's BibTeX entry.

    Parameters
    ----------
    citation_dir : Path
        Directory the file is written to.
    generator : DatasetBoilerplateGenerator
        Generator for the dataset being described.

    Returns
    -------
    Path
        Path of the written file.
    """
    citation = generator.generate_citation()
    bib_file = citation_dir / "citation.bib"
    with open(bib_file, "w") as f:
        f.write("% BibTeX Citation for " + generator.info["name"] + "\n")
        f.write("% Add this to your references.bib file\n\n")
        f.write(citation)
        f.write("\n")
    return bib_file


def _write_readme(
    citation_dir: Path,
    generator: DatasetBoilerplateGenerator,
    dataset_dir_name: str,
) -> Path:
    """Write ``README.txt`` with the usage instructions.

    Parameters
    ----------
    citation_dir : Path
        Directory the file is written to.
    generator : DatasetBoilerplateGenerator
        Generator for the dataset being described.
    dataset_dir_name : str
        Name of the dataset's root directory, which the regeneration
        example passes to ``generate_dataset_boilerplate``.

    Returns
    -------
    Path
        Path of the written file.
    """
    readme_file = citation_dir / "README.txt"
    with open(readme_file, "w") as f:
        f.write(
            _generate_citation_readme(generator.info["name"], dataset_dir_name)
        )
    return readme_file


def _generate_citation_readme(dataset_name: str, dataset_dir_name: str) -> str:
    """Generate README content for citation directory.

    Parameters
    ----------
    dataset_name : str
        Display name of the dataset.
    dataset_dir_name : str
        Name of the dataset's root directory.

    Returns
    -------
    str
        README content as string.
    """
    return _CITATION_README_TEMPLATE.format(
        dataset_name=dataset_name,
        underline="=" * (20 + len(dataset_name)),
        dataset_dir_name=dataset_dir_name,
        timestamp=_get_timestamp(),
    )


def _get_timestamp() -> str:
    """Get current timestamp for README.

    Returns
    -------
    str
        Formatted timestamp string.
    """
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# Integration with downloader classes
def dataset_info_fields(info: Any) -> Dict[str, str]:
    """Read the fields the citation material is written from.

    Every one of them is declared ``Optional`` on
    :class:`~dnndatasets.base.DatasetInfo`, so a downloader may leave
    any unset. An unset field is read as the empty string.

    Parameters
    ----------
    info : DatasetInfo
        The catalogue entry of the dataset being written.

    Returns
    -------
    dict of {str: str}
        The name, description, homepage, citation, licence and version.
    """
    return {
        "name": info.name,
        "description": info.description or "",
        "homepage": info.homepage or "",
        "citation": info.citation or "",
        "license": info.license or "",
        "version": info.version or "",
    }


def save_citation_boilerplate_on_download(
    downloader, dataset_dir: Union[str, Path], download_result: Dict[str, Any]
) -> Dict[str, Path]:
    """
    Save the citation boilerplate of a finished download.

    :class:`~dnndatasets.base.BaseDatasetDownloader` calls this after
    every download that returns a ``dataset_dir`` and stores the
    returned paths under ``citation_files`` in the result.

    Parameters
    ----------
    downloader : BaseDatasetDownloader
        The downloader instance, with ``info``, ``config`` and ``log``.
    dataset_dir : str or Path
        Path to the downloaded dataset directory.
    download_result : Dict[str, Any]
        Result dictionary from download.

    Returns
    -------
    Dict[str, Path]
        Dictionary with paths to created citation files.

    Notes
    -----
    How the items were drawn is read from the set's own
    ``dataset_description.json``, which the download has written by
    then. The directory the files were written to is reported through
    the downloader's ``log``, so it is printed only when the download
    configuration has ``verbose`` set.
    """
    config = _extract_boilerplate_config(downloader)
    config.item_selection = recorded_item_selection(dataset_dir)
    citation_files = create_citation_files(
        dataset_dir,
        config,
        downloader.info.name,
        dataset_info_fields(downloader.info),
    )
    downloader.log(
        f"Citation files written to {citation_files['directory']}; "
        f"see README.txt there for how to cite this dataset"
    )

    return citation_files


def _extract_boilerplate_config(downloader) -> BoilerplateConfig:
    """
    Extract boilerplate configuration from a downloader instance.

    Parameters
    ----------
    downloader : object
        Downloader instance with config and info attributes.

    Returns
    -------
    BoilerplateConfig
        The configuration :func:`config_from_downloader` builds.
    """
    return config_from_downloader(downloader)
