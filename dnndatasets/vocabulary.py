"""Controlled vocabularies for dataset metadata.

Datasets describe themselves through :class:`~dnndatasets.base.DatasetInfo`,
and the overview page lets a reader narrow them by those descriptions.
Narrowing only works when the values come from a fixed set: two tags
meaning the same thing render as two filter options over overlapping
sets, and free prose cannot be filtered at all.

A tag belongs here when it distinguishes datasets a reader wants to
tell apart. One that describes a single dataset precisely does not:
it filters that dataset and nothing else.

:data:`TASKS` is what the overview filters on, so every entry must be
carried by some dataset: a tag nothing uses renders as a filter option
matching nothing. :data:`MODALITIES` and :data:`LICENSE_IDS` are
whitelists of permitted values instead, and may name something no
shipped dataset happens to be yet.
"""

# What a dataset is used for. A dataset carries one tag or several:
# FSD50K is audio classification that happens to be multi-label, and
# Natural-Sounds-165 is a stimulus set that is also a sound-event
# corpus.
TASKS = (
    "action-recognition",
    "audio-classification",
    "face-recognition",
    "fine-grained-classification",
    "image-classification",
    "multi-label-classification",
    "neuroscience-stimuli",
    "sound-event-recognition",
)

# What the data is, which decides which loaders apply to it.
MODALITIES = (
    "audio",
    "image",
    "multimodal",
    "text",
    "video",
)

# Licence identifiers, for filtering. An SPDX identifier where one
# applies. "custom" covers terms published only as prose, and "mixed"
# a dataset whose items carry different licences: FSD50K's clips are
# individually CC0, CC-BY, CC-BY-NC or CC Sampling+.
LICENSE_IDS = (
    "CC-BY-4.0",
    "CC-BY-NC-SA-2.0",
    "CC-BY-NC-SA-4.0",
    "CC0-1.0",
    "MIT",
    "custom",
    "mixed",
)

# Identifiers that do not explain themselves. A CC identifier names a
# published deed a reader can look up; "Research Use Only" tells them
# nothing actionable, so those datasets must say where the terms are.
LICENSE_IDS_REQUIRING_URL = ("custom", "mixed")

# Canonical deeds, so datasets sharing a licence link to the same place.
LICENSE_DEEDS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-NC-SA-2.0": "https://creativecommons.org/licenses/by-nc-sa/2.0/",
    "CC-BY-NC-SA-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "MIT": "https://opensource.org/license/mit",
}
