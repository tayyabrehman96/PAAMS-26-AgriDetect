# PAAMS-26 AgriDetect

**A multi-agent crop-protection system for animal intrusion detection that fuses computer vision and underground geophone behavior recognition.**

This repository is the code companion for the PAAMS 2026 submission. It contains the full data preparation pipeline, the per-modality models (vision + geophone behavior + optional fine-species head), the multi-agent fusion coordinator, four reproducible experiments, and a small live dashboard.

> Trained weights, processed datasets, and experiment metrics are produced locally and are intentionally excluded from this repository. See [Repository scope](#repository-scope).

![AgriDetect dashboard preview](docs/assets/dashboard_preview.png)

---

## Authors

| Author | ORCID | Email | Affiliation |
| :-- | :-- | :-- | :-- |
| Giovanni De Gasperis | [0000-0001-9521-4711](https://orcid.org/0000-0001-9521-4711) | giovanni.degasperis@univaq.it | DISIM, Università degli Studi dell'Aquila |
| Sante Dino Facchini  | [0000-0002-2009-5209](https://orcid.org/0000-0002-2009-5209) | santedino.facchini@univaq.it | DISIM, Università degli Studi dell'Aquila |
| Tayyab Rehman *(corresponding author)* | [0000-0002-1554-2131](https://orcid.org/0000-0002-1554-2131) | tayyab.rehman@graduate.univaq.it | DISIM, Università degli Studi dell'Aquila |

**Affiliation.** DISIM, Università degli Studi dell'Aquila, Località Vetoio, L'Aquila, 67100, Italy.

---

## Table of contents

- [Motivation](#motivation)
- [System architecture](#system-architecture)
- [Sensor specifications](#sensor-specifications)
- [Datasets](#datasets)
- [Pre-processing pipeline](#pre-processing-pipeline)
- [Models](#models)
- [Multi-agent system (MAS)](#multi-agent-system-mas)
- [Fusion configurations and DCS](#fusion-configurations-and-dcs)
- [Experiments](#experiments)
- [Dashboard](#dashboard)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Edge deployment estimates](#edge-deployment-estimates)
- [Repository scope](#repository-scope)
- [Citation](#citation)
- [License](#license)

---

## Motivation

Wildlife and feral animals cause significant damage to crops, irrigation infrastructure, and stored produce. Single-sensor systems are easy to fool: cameras suffer at night and in occluded fields, while pure vibration / acoustic systems cannot tell a pecking corvid from a digging boar without a visual prior. AgriDetect approaches the problem as a small **multi-agent system** in which two specialised perception agents publish per-event evidence to a coordinator agent, which produces a single calibrated **Damage Confidence Score (DCS, 0–100)** and raises an alert when DCS exceeds a configurable threshold (default `55`, see [`config.py`](config.py)).

The paper studies four fusion configurations (A–D), measures their behaviour under SNR degradation, soil-type transfer, sensor dropout, and threat-prevalence shift, and ships a live MAS simulator + dashboard for qualitative inspection.

---

## System architecture

```mermaid
flowchart LR
    subgraph Sensors[Field sensors]
        Cam[1080p IP camera]
        Geo[SM-24 geophone + 24-bit ADC, 1 kHz]
    end

    subgraph VisionAgent[Vision agent]
        Pre1[Frame preproc<br/>letterbox 640x640]
        YOLO["YOLO detector<br/>6 species head"]
        FineHead[Optional ResNet18<br/>fine-species crop head]
        Pre1 --> YOLO --> FineHead
    end

    subgraph GeoAgent[Geophone agent]
        Pre2[Window 2 s<br/>norm to -1..1]
        CNN1D["1D-CNN<br/>4 behaviors:<br/>digging / pecking / walking / no_threat"]
        Pre2 --> CNN1D
    end

    subgraph Coordinator[Coordinator agent MAS]
        Feat["Feature vector phi<br/>geo_dig, v_max, v_boar, v_crow,<br/>v_pigeon, geo*v_boar, geo*v_crow"]
        Fuse["Fusion configs<br/>A vision-only<br/>B geophone-only<br/>C rule 0.5 / 0.5<br/>D RandomForest"]
        DCS[DCS 0..100]
        Alert{DCS >= threshold}
        Feat --> Fuse --> DCS --> Alert
    end

    Cam --> Pre1
    Geo --> Pre2
    YOLO --> Feat
    FineHead --> Feat
    CNN1D --> Feat

    Alert -->|alert| Bus[JSONL event bus<br/>results/live_sim.jsonl]
    Alert -->|no alert| Bus
    Bus --> Dash[Local dashboard<br/>ui/dashboard.html]
```

---

## Sensor specifications

The paper targets a low-cost, single-zone deployment. Specifications match the hardware proposal in [`docs/deployment.md`](docs/deployment.md).

| Modality | Component | Spec |
| :-- | :-- | :-- |
| Vision | Outdoor IP camera | 1080p RGB, weatherproof (IP66+), 30 fps, day/night switching |
| Vibration | Geomechanical sensor | SM-24 geophone, 10 Hz natural frequency, 28.8 V/m/s sensitivity |
| Vibration | ADC front-end | 24-bit ΔΣ ADC (e.g. TI ADS1256), 1 kHz sampling, AC-coupled |
| Compute | Edge SBC | Raspberry Pi 4 (4 GB) running both agents and the coordinator |
| Power | Field power | 12 V battery + solar (out of scope of paper but consistent with budget) |

**Geophone sampling.** All training and evaluation use **1 kHz sample rate** and a **2-second analysis window** (`L = 2000 samples`), normalized to `[-1, 1]` per window (see `EXP1` in [`config.py`](config.py) and [`exp1/signal_simulator.py`](exp1/signal_simulator.py)).

**Soil model.** Three soil regimes parametrise the synthetic geophone simulator (`SOIL` dictionary in [`exp1/signal_simulator.py`](exp1/signal_simulator.py)):

| Soil | Amplitude scale | Damping | Noise std |
| :-- | --: | --: | --: |
| `sandy_loam` | 1.00 | 0.30 | 0.05 |
| `clay`       | 1.40 | 0.60 | 0.03 |
| `peat`       | 0.70 | 0.80 | 0.08 |

**Per-class waveform synthesis.** Each behavior has a different burst train of damped sinusoids (frequency band, burst length, period). Examples:

| Class | Frequency band | Burst length | Burst period | Notes |
| :-- | :-- | :-- | :-- | :-- |
| `digging`   | 2–8 Hz | 0.35 s | 0.45 s | Long, high-energy bursts |
| `pecking`   | 6–14 Hz | 0.12 s | 0.22 s | Short, fast, lower amp |
| `walking`   | 3–6.5 Hz | 0.16 s | 0.32 s | Periodic + 1.2–2.4 Hz baseline |
| `no_threat` | broadband noise | — | — | Rare 40–90 Hz blip |

---

## Datasets

The vision branch uses three publicly available Roboflow Universe datasets, merged and remapped to the unified six-class taxonomy in [`config.py`](config.py). Class-mapping rules and edge cases are documented in [`docs/dataset_remapping.md`](docs/dataset_remapping.md).

| ID  | Source name                  | Roboflow Universe link                                                                                              | License   | Format            | Role in pipeline                            |
| --- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------- | --------- | ----------------- | ------------------------------------------- |
| ds1 | Animal v1 (Animals)          | https://universe.roboflow.com/praveen-rp1yb/animal-v8mvl                                                            | CC BY 4.0 | YOLOv8-OBB        | Foreground animal crops, OBB → axis-aligned |
| ds2 | Animals Dataset v3i (Telkom) | https://universe.roboflow.com/telkom-university-riwtp/animals-dataset-mi6gl                                         | CC BY 4.0 | YOLOv8-OBB        | Multi-species OBB, remapped to 6 classes    |
| ds3 | Project one Wildlife v1i     | https://universe.roboflow.com/project-one-wildlife-monitoring-system/project-one-wildlife-system-lsden              | CC BY 4.0 | YOLOv8 (boxes/poly) | Multi-species YOLO, remapped to 6 classes   |

The three large `.zip` exports referenced by `config.DATASET_ZIPS` are obtained from the Universe pages above; they are not committed.

The geophone branch uses **synthetic** waveforms generated by [`exp1/signal_simulator.py`](exp1/signal_simulator.py). No recorded field data is shipped; soil-transfer and SNR sweep conditions are produced procedurally inside [`exp4/testbed.py`](exp4/testbed.py).

### Unified six-class taxonomy

| Idx | Class name  | Description |
| --: | :--         | :--         |
| 0   | `wild_boar` | Large mammal intruder, primary damager |
| 1   | `deer`      | Large mammal intruder, walking/grazing |
| 2   | `rabbit`    | Small mammal, seedling damage |
| 3   | `rodent`    | Small mammal, also pools small carnivores |
| 4   | `crow`      | Corvid, seed/fruit damage |
| 5   | `pigeon`    | Generic small bird bucket |

Some non-paper labels in the source datasets are pooled into these ids (e.g. `elephant` → `deer`, `duck` → `pigeon`); see `UNIFIED_TAXONOMY_NOTE` in [`config.py`](config.py) for the caveats.

---

## Pre-processing pipeline

### Stage 0 — environment

`requirements.txt` installs the deterministic CPU-side tooling (NumPy, SciPy, OpenCV-headless, PyTorch ≥ 2.1, Ultralytics ≥ 8.1, scikit-learn, Mesa). For GPU PyTorch, install the right wheel from pytorch.org first.

### Stage 1 — vision dataset merge

[`merge_datasets.py`](merge_datasets.py) builds `data/processed/` from the three Roboflow exports:

1. **Unzip** the three `.zip` files referenced by `config.DATASET_ZIPS` into `data/raw/ds{1,2,3}/`.
2. **OBB → axis-aligned YOLO.** ds1 and ds2 ship oriented bounding boxes (eight-floats lines); each oriented quad is converted to its enclosing axis-aligned bounding box, then clipped to `[0, 1]`. ds3 lines with four floats are kept as YOLO boxes; longer lines are treated as closed polygons and reduced to their AABB.
3. **Class remap.** ds2/ds3 are remapped through `DS2_CLASS_TO_UNIFIED` / `DS3_CLASS_TO_UNIFIED` (see [`config.py`](config.py)). ds1 uses `infer_ds1_unified_id`, a token/keyword rule set (e.g. livestock → `wild_boar`, large herbivores and big cats → `deer`, dogs/cats/foxes/primates → `rodent`, raptors and corvids → `crow`, other birds → `pigeon`); explicit non-animal tokens (people, vehicles, furniture, etc.) are dropped.
4. **Background images.** When no box survives remap on a given image, an **empty label file** is kept so the image still contributes as background during YOLO training.
5. **Global split.** All surviving train/valid/test images are pooled and reshuffled with `SPLIT_SEED=42` and resplit with `SPLIT_FRACTIONS=(0.70, 0.15, 0.15)`. Original Roboflow splits are not preserved.
6. **Manifest.** The script writes `data/processed/data.yaml` with the six unified `names` and the new split paths.

Sanity counts can be re-checked with:

```bash
python check_dataset.py
```

### Stage 2 — geophone signal generation

`build_arrays(n_per_class, seed, sample_rate, duration_s)` in [`exp1/signal_simulator.py`](exp1/signal_simulator.py) produces a balanced tensor of shape `(N, L)` (default 8000 × 2000) and integer labels in `{0, 1, 2, 3}`. Normalisation is `sig / (max(|sig|) + 1e-6)` per window. SNR sweeps in `exp4` add Gaussian noise to a clean reference waveform at SNR levels of 20, 16, 12, 8, 4, 0 dB.

### Stage 3 — train/val/test partitioning (geophone)

[`exp1/train_exp1.py`](exp1/train_exp1.py) uses a **two-stage stratified split** (reviewer item P1) so the reported test number comes from a held-out fold the model never saw during model selection:

1. `train_test_split(test_size=0.15, random_state=seed, stratify=y)` → `train_full` vs **test**.
2. `train_test_split(test_size=val_fraction / (1 - 0.15), random_state=seed+1, stratify=y_trainfull)` → **train** vs **val**.

### Stage 4 — fine-species crop dataset (optional)

[`tools/build_fine_crops_multi.py`](tools/build_fine_crops_multi.py) walks the merged `data/processed/` (or per-source raw exports), crops each labeled box (with a small padding via `fine_species/yolo_parse.py`), bins crops by source-class slug, and writes `data/fine_crops_all/{train,valid,test}/<slug>/...`. The optional ResNet18 fine-species head is trained on this folder by [`tools/train_fine_classifier.py`](tools/train_fine_classifier.py) and consumed at inference time by [`fine_species/inference.py`](fine_species/inference.py).

---

## Models

### Vision detector (Experiment 2)

- **Backbone.** YOLOv5s and YOLOv8s baselines, plus an experimental **YOLOv8 + CBAM** variant. The CBAM block (Channel + Spatial attention, see [`exp2/cbam.py`](exp2/cbam.py)) is inserted into the head/backbone of a custom YAML.
- **Input.** 640×640 RGB, letterboxed.
- **Head.** 6 classes, axis-aligned `(class, cx, cy, w, h)`.
- **Training environment.** Google Colab. Notebook [`exp2/colab_yolo_train.ipynb`](exp2/colab_yolo_train.ipynb) drives Ultralytics with `data.yaml` mounted from Drive; resume-from-disconnect support reads `weights/last.pt` from the run folder. Synthetic augmentation comes from the SDXL notebook [`exp2/colab_sdxl_generate.ipynb`](exp2/colab_sdxl_generate.ipynb), which writes to `data/synthetic/`.
- **Outputs.** Per-run folder under `results/exp2/<run>/` (kept local) plus a canonical bundle assembled by [`tools/materialize_exp2_artifacts.py`](tools/materialize_exp2_artifacts.py).

### Geophone behavior model (Experiment 1)

- **Architecture.** A 4-block 1D-CNN ([`exp1/cnn1d.py`](exp1/cnn1d.py)):

  ```
  Conv1d(1 -> 32, k=7, p=3) -> ReLU -> MaxPool1d(2)
  Conv1d(32 -> 64, k=5, p=2) -> ReLU -> MaxPool1d(2)
  Conv1d(64 -> 128, k=5, p=2) -> ReLU -> MaxPool1d(2)
  Conv1d(128 -> 256, k=3, p=1) -> ReLU -> AdaptiveAvgPool1d(1)
  Flatten -> Dropout(0.3) -> Linear(256, 64) -> ReLU -> Linear(64, n_classes)
  ```

- **Parameters.** 166,916 trainable parameters; ~55.8 M MACs per 2-second event (hand-counted, see [`docs/deployment.md`](docs/deployment.md)).
- **Inputs.** Tensor `(B, 1, 2000)` of normalized geophone samples.
- **Output.** Logits over `["digging", "pecking", "walking", "no_threat"]` (4-class paper vocabulary). Legacy 3-class checkpoints (`["dig", "peck", "idle"]`) are still recognized via `EXP1_TO_PAPER_BEHAVIOR` in [`config.py`](config.py).
- **Training.** Adam, lr `1e-3`, batch 128, 25 epochs, dropout 0.3, cross-entropy. Best-val checkpoint is reloaded before the held-out test pass.

### Fine-species head (optional)

- **Architecture.** ImageNet-pretrained **ResNet18** with the final FC replaced by `Linear(in_features, num_classes)` (see [`fine_species/classifier_model.py`](fine_species/classifier_model.py)).
- **Inputs.** Padded square crops produced by `pil_crop_xyxyn(...)` in [`fine_species/inference.py`](fine_species/inference.py).
- **Role.** Optional second-stage crop classifier surfaced in the dashboard via the env var `ANIMAL_INTRUDERS_FINE_CLF`.

---

## Multi-agent system (MAS)

The simulator in [`simulation/farm_simulator.py`](simulation/farm_simulator.py) implements three roles. The implementation is intentionally lightweight (no hard Mesa scheduling dependency, since Mesa 3.x changed APIs) but matches the PAAMS narrative.

| Agent | Class | Responsibility |
| :-- | :-- | :-- |
| Geophone | `GeophoneAgent` | Senses underground vibration, emits `dig` probability ∈ [0, 1] |
| Vision   | `VisionAgent`   | Emits 6-class softmax over `CLASS_NAMES` (max prob, per-class probs, argmax label) |
| Coordinator | `CoordinatorAgent` | Builds the feature vector, picks a fusion mode, returns `(DCS, alert)` |

`FarmModel.step(fusion, threshold)` produces one event per call: a hidden `threat ~ Bernoulli(0.38)` is drawn, the two perception agents are sampled with `threat`-conditioned priors, the coordinator fuses them into DCS, and the result is written either to stdout, a one-shot JSON file, or as a single line to a JSON-Lines event bus.

**Inter-agent protocol.** A single JSON object per line, append-only, e.g.:

```jsonl
{"seq": 0, "threat": false, "fusion_label": "D Learned / coordinator fusion",
 "geo_dig": 0.15, "vision_max": 0.34, "vision_boar": 0.13, "vision_crow": 0.17,
 "dcs": 0.0, "fusion": "D", "species_argmax": "pigeon", "alert": false}
```

This format is deliberately tooling-agnostic so a real-sensor driver, an offline simulator, or a containerised inference service can all act as producer or consumer. A production deployment would swap the file tail for an MQTT or ZeroMQ topic (`agridetect/events/<farm_id>`) without changing the schema.

---

## Fusion configurations and DCS

The coordinator computes a feature vector

```
phi = [geo_dig, v_max, v_boar, v_crow, v_pigeon, geo_dig * v_boar, geo_dig * v_crow]
```

(see `CoordinatorAgent._phi` in [`simulation/farm_simulator.py`](simulation/farm_simulator.py)) and then maps it to `DCS ∈ [0, 100]` according to one of four configurations defined in `config.FUSION_CONFIGS`:

| Mode | Label | Definition |
| :-: | :-- | :-- |
| **A** | Vision-only           | `DCS = 100 * max(v_boar, 0.85 * v_crow)` |
| **B** | Geophone-only         | `DCS = 100 * geo_dig` |
| **C** | Rule fusion (0.5/0.5) | `DCS = 0.5 * vis + 0.5 * geo` |
| **D** | Learned coordinator   | `DCS = 100 * RF.predict_proba(phi)[1]`; the persisted `RandomForestClassifier` lives at `results/exp3/coordinator_rf.pkl` and is also used by the live simulator. If the pickle is missing, a hand-tuned nonlinear fallback is used so the dashboard still works. |

**Alert rule.** `alert = (DCS > DCS_ALERT_THRESHOLD)` with `DCS_ALERT_THRESHOLD = 55` (configurable via `--threshold`).

**Semantics note.** DCS is a **binary threat-confidence score**, not a 4-class behaviour distribution; the four-class output of the geophone CNN is collapsed into a digging probability before fusion (see `DCS_SEMANTICS_NOTE` in [`config.py`](config.py)).

---

## Experiments

| Exp | Script | Outputs (local only, under `results/`) | What it shows |
| :-: | :-- | :-- | :-- |
| **1** | [`exp1/train_exp1.py`](exp1/train_exp1.py) | `results/exp1/best_model.pt`, `metrics.csv`, `confusion_matrix.png`, `waveforms.png`, `classification_report.txt` | 4-class geophone behavior CNN trained on synthetic 1 kHz / 2 s windows |
| **2** | [`exp2/colab_yolo_train.ipynb`](exp2/colab_yolo_train.ipynb) (+ optional CBAM yaml using [`exp2/cbam.py`](exp2/cbam.py)) | `results/exp2/<run>/weights/best.pt`, `comparison_table.csv` | YOLOv5s / YOLOv8s / YOLOv8s+CBAM on the merged 6-class dataset |
| **3** | [`exp3/run_exp3_full.py`](exp3/run_exp3_full.py) | `results/exp3/ablation_table.csv`, `roc_curves.png`, `coordinator_rf.pkl` | A–D fusion ablation over 2,000 simulated events; trains and persists the RandomForest coordinator |
| **4** | [`exp4/testbed.py`](exp4/testbed.py) | `results/exp4/T1..T4_*.csv` and `*.png`, `summary_report.txt` | T1 SNR sweep (20→0 dB), T2 soil-type transfer (`sandy_loam`→`clay`/`peat`), T3 sensor-dropout fusion, T4 threat-prevalence sensitivity |

Auxiliary tools under [`tools/`](tools) include latency benchmarking ([`bench_latency.py`](tools/bench_latency.py)), feature-importance ([`feature_importance.py`](tools/feature_importance.py)), threshold ablation ([`ablate_threshold_corvid.py`](tools/ablate_threshold_corvid.py)), ROC diagnostics ([`roc_diagnostic.py`](tools/roc_diagnostic.py)), significance tests ([`significance_tests.py`](tools/significance_tests.py)), and the Exp2 artefact materialiser ([`materialize_exp2_artifacts.py`](tools/materialize_exp2_artifacts.py)).

---

## Dashboard

A small browser dashboard ([`ui/dashboard.html`](ui/dashboard.html), served by [`ui/dashboard_server.py`](ui/dashboard_server.py)) shows farm zones, the current detection frame (validation image, SDXL synthetic, or a live MAS event), per-agent confidence bars, the DCS gauge, the species histogram, and a streaming event log. The screenshot at the top of this README illustrates the layout.

Backend endpoints (default `http://127.0.0.1:8742`):

| Endpoint | Purpose |
| :-- | :-- |
| `GET /dashboard.html` | Static UI |
| `GET /api/sim_tick`   | Returns the **last line** of `results/live_sim.jsonl` (driven by `--stream-jsonl`) |
| `GET /api/val_frame`  | Returns a random validation frame + ground-truth labels |
| `GET /api/synth_frame` | Returns a random SDXL synthetic frame (if `data/synthetic/` exists) |
| `GET /api/yolo_predict` | Optional live YOLO inference if `ANIMAL_INTRUDERS_YOLO=path/to/best.pt` is set |
| `GET /api/fine_predict` | Optional ResNet18 fine-species head if `ANIMAL_INTRUDERS_FINE_CLF=...` is set |

Open the dashboard alongside a streaming simulator instance (see [Quick start](#quick-start)) and pick **MAS simulator (tail results/live_sim.jsonl)** as the frame source.

---

## Repository layout

| Path | Purpose |
| :-- | :-- |
| [`config.py`](config.py)                                        | Shared paths, six-class taxonomy, soil/EXP1 hyper-params, fusion configs, DCS semantics |
| [`merge_datasets.py`](merge_datasets.py)                        | Stage 1 data merge (unzip, OBB → YOLO, class remap, 70/15/15 split, `data.yaml`) |
| [`check_dataset.py`](check_dataset.py)                          | Sanity checks for `data/processed/` |
| [`exp1/`](exp1)                                                 | Geophone behavior 1D-CNN (architecture, signal simulator, trainer) |
| [`exp2/`](exp2)                                                 | YOLO baselines + CBAM + Colab notebooks (SDXL augmentation, YOLO train) |
| [`exp3/`](exp3)                                                 | Fusion ablation A–D and persisted RandomForest coordinator |
| [`exp4/`](exp4)                                                 | Comprehensive testbed (SNR, soil transfer, sensor dropout, threat prevalence) |
| [`fine_species/`](fine_species)                                 | Optional ResNet18 fine-species head and crop tooling |
| [`simulation/`](simulation)                                     | MAS simulator (`GeophoneAgent`, `VisionAgent`, `CoordinatorAgent`, `FarmModel`) |
| [`ui/`](ui)                                                     | Dashboard server (`dashboard_server.py`) and static HTML/CSS/JS |
| [`tools/`](tools)                                               | Latency benchmark, ROC diagnostics, significance tests, fine-crop builders, etc. |
| [`docs/`](docs)                                                 | Stage notes, dataset remapping rules, Colab plans, deployment study |
| [`requirements.txt`](requirements.txt)                          | Python dependencies |

---

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell  (use `source .venv/bin/activate` on Linux/macOS)
pip install -r requirements.txt

# Stage 1 -- build data/processed from the three Roboflow exports
python merge_datasets.py
python check_dataset.py

# Experiment 1 -- geophone 1D-CNN (writes results/exp1/best_model.pt)
python exp1/train_exp1.py

# Experiment 3 -- A-D fusion ablation; trains coordinator_rf.pkl
python exp3/run_exp3_full.py

# Experiment 4 -- comprehensive testbed (SNR / soil / dropout / prevalence)
python exp4/testbed.py

# Live MAS demo
python simulation/farm_simulator.py \
    --stream-jsonl results/live_sim.jsonl \
    --fusion D --threshold 55 --interval 1.0

# In a second terminal:
python ui/dashboard_server.py
# then open http://127.0.0.1:8742/dashboard.html
```

YOLO training (Stage 2 of `exp2`) is intended for Google Colab; see [`exp2/README.md`](exp2/README.md) and [`docs/COLAB_STEP_BY_STEP_PLAN.md`](docs/COLAB_STEP_BY_STEP_PLAN.md).

---

## Edge deployment estimates

The geophone branch is comfortably real-time on a Pi-class device. From the MAC budget in [`docs/deployment.md`](docs/deployment.md):

| Target | Compute budget | Estimated CNN per-event |
| :-- | :-- | --: |
| Raspberry Pi 4 (Cortex-A72, ARMv8) | ~1 GFLOPS / core | ~110 ms |
| NVIDIA Jetson Nano (Maxwell, FP16) | ~250 GFLOPS      | ~0.5 ms |
| Workstation (CPU, measured)        | —                | ~1–3 ms |

The `RandomForestClassifier` coordinator runs on a 7-d feature vector and is dominated by Python overhead in scikit-learn; in production it would be exported through `onnxmltools` or replaced by a C-implemented forest, removing the ~9 ms / event Python tax visible in [`tools/bench_latency.py`](tools/bench_latency.py).

---

## Repository scope

For reviewer reproducibility while keeping the remote small, the following are **not** committed (enforced by [`.gitignore`](.gitignore)):

- `data/` — raw, processed, synthetic, and fine-crop trees are downloaded or regenerated locally
- `results/` — all metrics, plots, tables, and the persisted coordinator are produced by running the experiments
- `*.pt`, `*.onnx` — trained weights live in `results/` and are produced locally
- `*.zip` — Roboflow export bundles must be downloaded from the Universe pages above
- `exp2/baseline_yolov5/`, `exp2/baseline_yolov8s/`, `exp2/comparison_table.csv` — YOLO training-run dumps (kept local)

---

## Citation

```bibtex
@inproceedings{degasperis2026agridetect,
  author    = {De Gasperis, Giovanni and Facchini, Sante Dino and Rehman, Tayyab},
  title     = {{AgriDetect}: A Multi-Agent System for Animal Intrusion Detection on Farms via Vision and Geophone Fusion},
  booktitle = {Proceedings of the 23rd International Conference on Practical Applications of Agents and Multi-Agent Systems (PAAMS 2026)},
  year      = {2026},
  address   = {L'Aquila, Italy},
  note      = {To appear}
}
```

---

## License

The Roboflow source datasets are CC BY 4.0 (see the [Datasets](#datasets) table). A repository license file will be added by the project lead.
