# Experiment 3 — Fusion ablation (simulated MAS)

## Run

Requires **`results/exp1/best_model.pt`** (run `python exp1/train_exp1.py` first).

```bash
python exp3/run_exp3_full.py
```

## Outputs (`results/exp3/`)

| File | Content |
|------|---------|
| `ablation_table.csv` | Configs **A–D**: accuracy, F1, precision, recall, false-alert rate |
| `roc_curves.png` | ROC curves for all four fusion setups |

## What the script does

1. Simulates **2000** farm “events” with a hidden **threat / no-threat** label.
2. **Geophone branch:** runs your trained **Exp1 1D-CNN** on a synthetic waveform per event → **dig probability** → DCS-style geo score (0–100).
3. **Vision branch:** draws noisy **6-class species** logits (same class order as `config.CLASS_NAMES`) correlated with threat → vision score.
4. **Fusion configs**
   - **A** — vision score only vs threshold  
   - **B** — geophone score only  
   - **C** — 50/50 weighted average  
   - **D** — **RandomForest** on hand-crafted features (MAS-style coordinator)

Config **D** is expected to rank best on this synthetic fusion task.
