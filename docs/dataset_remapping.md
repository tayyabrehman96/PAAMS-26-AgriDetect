# Vision dataset label remapping

This document spells out the deterministic rules used by
[`merge_datasets.py`](../merge_datasets.py) to merge three publicly
available YOLO datasets into the unified six-class taxonomy used by the
AgriDetect Vision Agent (configured in
[`config.py`](../config.py)).

The unified target taxonomy is the six paper classes:

| Idx | Unified class | Description |
| --: | :--           | :--         |
| 0   | `wild_boar`   | Large mammal intruder, primary damager |
| 1   | `deer`        | Large mammal intruder, walking/grazing |
| 2   | `rabbit`      | Small mammal, seedling damage |
| 3   | `rodent`      | Small mammal, also pools small carnivores |
| 4   | `crow`        | Corvid, seed/fruit damage |
| 5   | `pigeon`      | Generic small bird bucket |

The rules below come from the dictionaries `DS2_CLASS_TO_UNIFIED` and
`DS3_CLASS_TO_UNIFIED` in `config.py`. Dataset 1 (DS1, Roboflow
"Animal.v1-animals") is already animal-vs-not-animal and contributes
foreground crops only.

## Source-to-unified mapping table

| Source dataset | Source class id | Source label | Unified id | Unified label | Justification |
| :--            | --:             | :--          | --:        | :--           | :--           |
| DS2 (Telkom Animals v3i) | 0 | Bird     | 5 | pigeon    | Small-bird bucket |
| DS2 | 1 | Cat        | 3 | rodent    | Small carnivore proxy for rodent-sized intruders |
| DS2 | 2 | Cow        | 0 | wild_boar | Large livestock pooled into the large-mammal damager bucket |
| DS2 | 3 | Deer       | 1 | deer      | Direct match |
| DS2 | 4 | Dog        | 3 | rodent    | Domestic carnivore, not a paper target; pooled with rodent |
| DS2 | 5 | Elephant   | 1 | deer      | Large herbivore; visual similarity at distance |
| DS2 | 6 | Giraffe    | 1 | deer      | Large herbivore proxy |
| DS2 | 7 | Pig        | 0 | wild_boar | Direct visual match |
| DS2 | 8 | Sheep      | 0 | wild_boar | Large livestock pooled into wild_boar bucket |
| DS3 (Project one Wildlife v1i) | 0 | Badger | 3 | rodent | Small carnivore proxy |
| DS3 | 1  | Bird     | 5 | pigeon    | Small-bird bucket |
| DS3 | 2  | Boar     | 0 | wild_boar | Direct match |
| DS3 | 3  | Cat      | 3 | rodent    | Small carnivore proxy |
| DS3 | 4  | Cheetah  | 1 | deer      | Large mammal proxy |
| DS3 | 5  | Chicken  | 5 | pigeon    | Small-bird bucket |
| DS3 | 6  | Cow      | 0 | wild_boar | Large mammal damager bucket |
| DS3 | 7  | Deer     | 1 | deer      | Direct match |
| DS3 | 8  | Dog      | 3 | rodent    | Carnivore proxy |
| DS3 | 9  | Duck     | 5 | pigeon    | Small-bird bucket |
| DS3 | 10 | Elephant | 1 | deer      | Large herbivore proxy |
| DS3 | 11 | Fox      | 3 | rodent    | Small carnivore proxy |
| DS3 | 12 | Geese    | 5 | pigeon    | Small-bird bucket |
| DS3 | 13 | Giraffe  | 1 | deer      | Large herbivore proxy |
| DS3 | 14 | Goosling | 5 | pigeon    | Small-bird bucket |
| DS3 | 15 | Lion     | 1 | deer      | Large mammal proxy |
| DS3 | 16 | Mouse    | 3 | rodent    | Direct match |
| DS3 | 17 | Rabbit   | 2 | rabbit    | Direct match |
| DS3 | 18 | Rhino    | 1 | deer      | Large herbivore proxy |
| DS3 | 19 | Sheep    | 0 | wild_boar | Large livestock pooled into wild_boar |
| DS3 | 20 | Zebra    | 1 | deer      | Large herbivore proxy |

## Caveats

This is a **paradigm-level proxy mapping** for a simulation-study
prototype. The 6-class head was chosen so that the test set covers the
visual diversity of the merged corpus, not so that the mapping is
biologically faithful. In particular:

- `wild_boar` absorbs large livestock (cow, sheep, pig). This biases
  precision upwards on farms where livestock is also present.
- `deer` absorbs large herbivores (giraffe, elephant, rhino, zebra) and
  large carnivores (lion, cheetah). This is conservative for a
  proof-of-concept but unsuitable for ecology-grade species classification.
- `rodent` is a small-mammal bucket including domestic carnivores (cat,
  dog, fox, badger).
- `pigeon` is a generic small-bird bucket (chicken, duck, geese, gosling).

A future version of the dataset should retrain the YOLOv8s detector on
agriculture-only species with strict species labelling. This is listed
as future work in Section 9 of [`samplepaper.tex`](../samplepaper.tex).

## Reproducing the merge

The mapping is applied in [`merge_datasets.py`](../merge_datasets.py)
using the dictionaries above. The merged dataset is partitioned with a
deterministic global 70 / 15 / 15 train / val / test split keyed by
`SPLIT_SEED = 42` (see [`config.py`](../config.py)).
