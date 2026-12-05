# Notebooks

## `dataset_construction.ipynb`

Builds nine datasets across the three modalities, compares them within
each modality, and reads back what each one records about itself:

- **images**: Food-101 (20 categories, 20 images each), ImageNet-1K
  (20 classes beneath the WordNet node `animal`), a held-out set built
  with `exclude_existing_dataset` that shares no class with it, and a
  held-out set built with `exclude_items_from` that shares its classes
  but no image
- **sounds**: ESC-50 (10 of 50 categories, one fold),
  Natural-Sounds-165 (4 of 11 supercategories), and the VGGSound
  index (10 of 310 categories, segments without audio)
- **video**: HMDB51 and UCF101 (10 action classes each, read from the
  published archives by byte range); HMDB51 is placed under DataLad
  version control

Then `SubsetInfo`, `GeneratedBy`, a check against the `checksums.tsv`
manifest, the generated methods paragraph, the DataLad history, and a
configuration rebuilt from a dataset's own description.

Every cell runs without an account except the ImageNet-1K cells, which
need a Hugging Face token because that source is gated behind terms
the reader accepts themselves. The datasets are written beneath
`examples/`, relative to where the notebook runs.

The first code cell installs git-annex, uv and the package in Google
Colab. For other environments, see the installation section of the
documentation.
