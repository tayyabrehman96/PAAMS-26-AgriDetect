# One Google Drive folder for Stages 2–4

Use **exactly one project folder** on Drive. Everything Colab reads or writes stays inside it so you never hunt paths.

**Recommended root (change only if you want another name):**

```text
MyDrive/AnimalIntruders/
```

## What goes inside (single tree)

```text
AnimalIntruders/
├── data/
│   ├── processed/          ← YOU UPLOAD THIS FROM YOUR PC (only mandatory upload for YOLO)
│   │   ├── data.yaml
│   │   ├── train/images, train/labels
│   │   ├── valid/images, valid/labels
│   │   └── test/images, test/labels
│   └── synthetic/        ← Colab Stage 2 WRITES here (create empty or Colab creates it)
├── results/
│   └── exp2/             ← Colab Stage 4 WRITES here (weights, runs, comparison_table.csv)
└── exp2/                 ← OPTIONAL: upload notebooks + cbam.py so all “code” lives here too
    ├── colab_sdxl_generate.ipynb
    ├── colab_yolo_train.ipynb
    └── cbam.py
```

## Do you upload only `processed`?

**For training YOLO (Stage 4):**  
**Yes — from your PC you only need to upload one dataset folder:**  
`data/processed/`  
Place it at:

`MyDrive/AnimalIntruders/data/processed/`

Nothing else from `data/raw/` is required on Drive.

**For SDXL (Stage 2):**  
You **do not** upload `data/processed`. Colab only needs GPU + Hugging Face cache; images are **saved into** the same Drive project:

`MyDrive/AnimalIntruders/data/synthetic/`

## “One folder — all work and all results”

| Stage | You upload from PC | Colab reads | Colab writes |
|-------|--------------------|-------------|--------------|
| **2** SDXL | Nothing required | SD model from Hugging Face | `AnimalIntruders/data/synthetic/` |
| **4** YOLO | `data/processed/` | that folder + `data_colab.yaml` (notebook creates it) | `AnimalIntruders/results/exp2/` |

So: **one Drive folder = `AnimalIntruders`**. Under it, **inputs** live in `data/processed/` (uploaded once), **Stage 2 outputs** in `data/synthetic/`, **Stage 4 outputs** in `results/exp2/`.

## Optional (same folder, keeps Colab self-contained)

Upload from your repo into `MyDrive/AnimalIntruders/exp2/`:

- `colab_sdxl_generate.ipynb`
- `colab_yolo_train.ipynb`
- `cbam.py` (when you use CBAM)

Then you open notebooks from Drive and every path in the notebooks already points under `AnimalIntruders/`.

## Sync back to your PC

Download from Drive (or sync):

- `data/synthetic/` → your repo `data/synthetic/`
- `results/exp2/` → your repo `results/exp2/`

Notebooks [`exp2/colab_sdxl_generate.ipynb`](../exp2/colab_sdxl_generate.ipynb) and [`exp2/colab_yolo_train.ipynb`](../exp2/colab_yolo_train.ipynb) use `DRIVE_PROJECT = .../AnimalIntruders` so **all results land under that one folder**.

**Printable runbook (steps + empty “Your notes” columns):** [`COLAB_STEP_BY_STEP_PLAN.md`](COLAB_STEP_BY_STEP_PLAN.md)
