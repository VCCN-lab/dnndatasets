Citation files
==============

This page shows you how to use the methods paragraph and citation that
every download writes, so you can describe your stimuli in a paper.
The paragraph is generated from the configuration recorded in
``SubsetInfo``: the dataset and its citation, the categories selected
and the way they were selected, the number of items per category and
the splits they came from. It is written in plain text and in LaTeX,
beside a BibTeX entry.

Created files
-------------

The files are written under ``sourcedata/citation/`` in the set's
directory:

.. code-block:: text

   ds-food101_split-train_cat-3_fpc-5/
   ├── sourcedata/
   │   ├── citation/
   │   │   ├── boilerplate.txt        # Plain text, for Word or Google Docs
   │   │   ├── boilerplate.tex        # LaTeX, with a natbib citation
   │   │   ├── citation.bib           # BibTeX entry of the source dataset
   │   │   └── README.txt             # How to use the three above
   │   └── wordnet/                   # ImageNet-1K, only when a node was queried
   │       ├── hierarchy.tsv.gz       # The table the classes came from
   │       ├── LICENSE                # WordNet 3.0, Princeton University
   │       └── README.txt             # How the table was derived
   ├── stimuli/
   └── ...

Citation file access
--------------------

The download result names each file under ``citation_files``. The
example below builds a small Food-101 set and prints its plain-text
paragraph:

.. code-block:: python

   from pathlib import Path

   from dnndatasets.api import (
       DownloadConfig,
       Food101Downloader,
       Food101SubsetConfig,
   )

   config = DownloadConfig(
       data_dir='./data',
       subset_config=Food101SubsetConfig(
           categories=['pizza', 'sushi', 'ice_cream'],
           files_per_category=5,
           split='train',
           random_seed=42,
       ),
   )
   result = Food101Downloader(config=config).download()

   citation_files = result['citation_files']
   # citation_files['directory']   sourcedata/citation/
   # citation_files['text']        boilerplate.txt
   # citation_files['latex']       boilerplate.tex
   # citation_files['bibtex']      citation.bib
   # citation_files['readme']      README.txt

   print(Path(citation_files['text']).read_text())

For a set copied from elsewhere, ``generate_dataset_boilerplate``
rebuilds the paragraph from the set's ``dataset_description.json``
alone:

.. code-block:: python

   from dnndatasets.api import generate_dataset_boilerplate

   text = generate_dataset_boilerplate(
       'ds-food101_split-train_cat-3_fpc-5', output_format='text',
   )

Methods-section text
--------------------

The tabs below show the three files written for the Food-101 set
above, as :ref:`sphx_glr_auto_examples_vision_plot_food101_basic.py`
builds it. A random category selection adds its seed to the
paragraph, a streamed set states that it was streamed, and split
ratios name each split's share of the items.

.. tab-set::

   .. tab-item:: Plain text

      ``boilerplate.txt`` is for Word, Google Docs or any text editor.
      Copy the paragraph under "Plain Text Version" into your Methods
      section, and add the citation to your references by hand.

      .. code-block:: text

         Dataset Description for Publications
         ============================================================

         Plain Text Version (for Word, Google Docs, etc.)
         ------------------------------------------------------------

         Dataset: food101

         Food-101 dataset: 101 food categories with 101,000 images. Each class has 750 training images and 250 test images.

         We used food101 (Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc. Food-101 -- Mining Discriminative Components with Random Forests. European Conference on Computer Vision, 2014). From each category we sampled 5 items of the train split(s).

         Citation
         ------------------------------------------------------------

         Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc. Food-101 -- Mining Discriminative Components with Random Forests. European Conference on Computer Vision, 2014

         For complete citation information, see:
         https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/

   .. tab-item:: LaTeX

      ``boilerplate.tex`` holds the same paragraph as a
      ``\subsection{Dataset}`` block, with a natbib ``\citep`` of the
      entry in ``citation.bib``. Copy the block into your Methods
      section and add the BibTeX entry to your paper's ``.bib`` file.

      .. code-block:: latex

         % Dataset Description for Publications
         % ==========================================================
         %
         % LaTeX Version
         % Copy the \subsection{Dataset} block below into your paper
         % Add the BibTeX citation to your .bib file
         %
         % ==========================================================

         \subsection{Dataset}

         Food-101 dataset: 101 food categories with 101,000 images. Each class has 750 training images and 250 test images. We used food101 (Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc. Food-101 -- Mining Discriminative Components with Random Forests. European Conference on Computer Vision, 2014). From each category we sampled 5 items of the train split(s).
          \citep{food101}

      A document that includes the block:

      .. code-block:: latex

         \documentclass{article}
         \usepackage{natbib}

         \begin{document}

         \section{Methods}

         % The \subsection{Dataset} block from boilerplate.tex

         \bibliographystyle{plainnat}
         \bibliography{references}

         \end{document}

   .. tab-item:: BibTeX

      ``citation.bib`` holds the entry of the source dataset, under
      the key the LaTeX paragraph cites. Add it to your paper's
      ``.bib`` file:

      .. code-block:: bibtex

         % BibTeX Citation for food101
         % Add this to your references.bib file

         @inproceedings{food101,
           author = {Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc},
           title = {Food-101 -- Mining Discriminative Components with Random Forests},
           booktitle = {European Conference on Computer Vision},
           year = {2014},
         }

.. note::

   The paragraph describes the selection, not the processing that
   follows it. Add preprocessing, augmentation and any change you make
   to the set by hand.

Citation references
-------------------

The citation of each dataset comes from
``dnndatasets.citations.references`` and from the dataset's
``DatasetInfo``, and every dataset's reference page names its citation
as well. To write the paragraph for an existing set from the command
line, run ``dnndatasets boilerplate``.
