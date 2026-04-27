# Stage 0–1 execution notes

## Stage 0 (environment)

1. Create a virtual environment (recommended).
2. Install PyTorch for your machine from [pytorch.org](https://pytorch.org) if `pip install -r requirements.txt` fails on the `torch` wheel.
3. Verify:

```bash
python -c "import yaml, numpy; print('ok')"
```

## Stage 1 (data) — decisions

- **Training task:** `detect` (axis-aligned YOLO), not `obb`, so all labels are normalized `class cx cy w h`.
- **OBB zips (ds1, ds2):** each oriented quad was converted to the axis-aligned bounding box enclosing the four corners (values clipped to [0, 1]).
- **Wildlife zip (ds3):** lines with four numbers after the class are treated as YOLO boxes; longer lines are treated as closed polygons and converted to their axis-aligned bounding box.
- **Use all images:** every image in each raw split is pooled. Boxes that cannot be mapped are dropped **per box**; if nothing survives, an **empty** label file is kept so the image can be used as background during YOLO training.
- **Global split:** the pool is shuffled with `config.SPLIT_SEED` and split **70% train / 15% valid / 15% test** (`config.SPLIT_FRACTIONS`). Original Roboflow train/val/test folders are not preserved.
- **ds1 classes:** `merge_datasets.py` reads `data/raw/ds1/data.yaml` and maps each source class id using **token / keyword rules** (livestock → `wild_boar`, large wild herbivores and big cats → `deer`, dogs/cats/foxes/primates → `rodent`, raptors and corvids → `crow`, other birds → `pigeon`, obvious non-animals → no box). Tune `infer_ds1_unified_id` if a class is misrouted.
- **ds2 / ds3:** every class in the Roboflow export maps to one of the six unified ids in `config.py`.
- **Colab (later):** upload the entire `data/processed` folder (including `data.yaml`) to Google Drive for YOLO training.

## Commands

From the repository root:

```bash
python merge_datasets.py
python check_dataset.py
```

## Gate checklist

- [ ] `data/raw/ds{1,2,3}/train/images` exists and is non-empty after unpack
- [ ] `data/processed/train/images` count printed
- [ ] `data/processed/data.yaml` exists and lists six `names`
- [ ] Train split has non-zero annotations for each target class when possible (check `check_dataset.py` output; empty-label background images are expected)
