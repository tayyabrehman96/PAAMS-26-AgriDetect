# Experiment 1 — Synthetic geophone waveforms + 1D-CNN

## Run

From the repository root:

```bash
python exp1/train_exp1.py
```

Outputs go to **`results/exp1/`**:

- `best_model.pt` — weights + class names  
- `metrics.csv` — accuracy summary  
- `classification_report.txt` — per-class precision/recall/F1  
- `confusion_matrix.png`, `waveforms.png`

## Tune (in `config.py`, `EXP1`)

- Raise `n_per_class` or `epochs` if you need higher accuracy (guide target **>82%** on this synthetic task is usually easy).
- Lower `learning_rate` or adjust `dropout_rate` if you see overfitting.

## Modules

- `signal_simulator.py` — builds balanced `dig` / `peck` / `idle` traces with soil-style parameters  
- `train_exp1.py` — 4-layer `Conv1d` model, Adam, stratified train/val split
