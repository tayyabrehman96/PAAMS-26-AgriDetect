# Stage 2 & 4 — Colab (one Drive folder)

## One folder on Google Drive

Use a **single** project directory (default in notebooks):

`MyDrive/AnimalIntruders/`

| Subfolder | Source |
|-----------|--------|
| `data/processed/` | **You upload from your PC** (only thing required for YOLO). |
| `data/synthetic/` | Colab Stage 2 **writes** SDXL images here. |
| `results/exp2/` | Colab Stage 4 **writes** training runs + `comparison_table.csv`. |
| `exp2/` (optional) | Upload notebooks + `cbam.py` if you want code next to data. |

**Step-by-step + tables to paste outputs:** **[`docs/COLAB_STEP_BY_STEP_PLAN.md`](../docs/COLAB_STEP_BY_STEP_PLAN.md)**  

Folder layout on Drive: **[`docs/COLAB_DRIVE_UPLOAD.md`](../docs/COLAB_DRIVE_UPLOAD.md)**

## Notebooks

| File | Stage |
|------|--------|
| [`colab_sdxl_generate.ipynb`](colab_sdxl_generate.ipynb) | 2 — SDXL → `.../data/synthetic/` |
| [`colab_yolo_train.ipynb`](colab_yolo_train.ipynb) | 4 — YOLO → `.../results/exp2/` |

Both use the same `DRIVE_PROJECT` path so **all Colab work and results stay under one folder**.

**YOLO disconnects:** `colab_yolo_train.ipynb` resumes from `results/exp2/.../weights/last.pt` on Drive (see notebook cells 5–6). Re-upload the notebook to Drive if you use a copy there.

## Local helper

| File | Role |
|------|------|
| [`cbam.py`](cbam.py) | CBAM module (optional upload into Drive `AnimalIntruders/exp2/` when yaml is ready) |
| [`../tools/materialize_exp2_artifacts.py`](../tools/materialize_exp2_artifacts.py) | Build a canonical local `results/exp2/` bundle from the Colab run folders (`baseline_yolov5`, `baseline_yolov8s`) so the repo has one stable best weight path plus a regenerated comparison table and manifest. |
