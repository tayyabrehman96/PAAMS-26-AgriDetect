# Colab — final step-by-step plan (Stages 2 & 4)

**One Drive folder for everything:** `MyDrive/AnimalIntruders/`

Use this document while you run Colab: after each step, paste your **output / numbers / paths** in the **Your notes** block under that step so you keep a side-by-side record.

---

## Before you open Colab (on your PC)

| # | Step | Your notes |
|---|------|------------|
| A1 | Create on Google Drive: folder `AnimalIntruders` | Path you used: `___________________________` |
| A2 | Upload **`data/processed/`** from your PC into `AnimalIntruders/data/processed/` (must include `data.yaml` + train/valid/test images & labels) | Upload finished? ☐ Yes ☐ No Date/time: `________` |
| A3 | (Optional) Upload `exp2/colab_sdxl_generate.ipynb` and `exp2/colab_yolo_train.ipynb` into `AnimalIntruders/exp2/` | ☐ Done |
| A4 | Open Colab: https://colab.research.google.com — sign in with the **same** Google account as Drive | Account: `________` |

---

## Part 1 — Stage 2 (SDXL synthetic images)

**Notebook:** `exp2/colab_sdxl_generate.ipynb` (upload to Colab or open from Drive)

| Step | What to do | Your notes (paste output / counts) |
|------|------------|-------------------------------------|
| **S0** | **Runtime → Change runtime type →** GPU **T4** (or better), **Save** | GPU type shown: `________________` |
| **S1** | Run install cell (`diffusers`, etc.). Wait until it finishes | Last line / any errors: `________________` |
| **S2** | Run **Mount Drive** cell; follow the link and allow access | `Mounted at /content/drive`? ☐ Yes |
| **S3** | Run paths cell — should print `Project:` and `SDXL output:` | Copy the two printed paths here:<br>`________________`<br>`________________` |
| **S4** | Run SDXL generation cell (default **500 × 4 = 2000** images; reduce `N_PER_CLASS` for a quick test) | Start time: `____` End time: `____` |
| **S5** | On Drive, open `AnimalIntruders/data/synthetic/` — you should see folders `digging`, `pecking`, `walking`, `no_threat` with PNGs | Images per folder (approx.): digging `___` pecking `___` walking `___` no_threat `___` |
| **S6** | (Optional) Zip `data/synthetic` on Drive, or sync folder to PC → repo `data/synthetic/` | Synced to PC? ☐ Yes ☐ No |

**Part 1 checklist**

- [ ] SDXL run completed without crash  
- [ ] `data/synthetic/` on Drive has the four behaviour folders  
- [ ] You saved **Your notes** for S0–S6 above  

---

## Part 2 — Stage 4 (YOLO training)

**Notebook:** `exp2/colab_yolo_train.ipynb`

**Prerequisite:** `AnimalIntruders/data/processed/data.yaml` exists on Drive (from Part 0 / Before Colab).

| Step | What to do | Your notes (paste output / metrics) |
|------|------------|-------------------------------------|
| **Y0** | **Runtime →** GPU **T4**, **Save** | GPU: `________________` |
| **Y1** | Run Ultralytics install cell | `CUDA: True`? ☐ Yes Device name: `________________` |
| **Y2** | Mount Drive (same account) | Mounted? ☐ Yes |
| **Y3** | Run **paths** cell (`DRIVE_PROJECT`, `DATA_YAML`, `RESULTS`) | If assert fails: fix `data/processed` upload path. If OK, paste printed lines:<br>`________________` |
| **Y4** | Run **data_colab.yaml** cell | Printed `Wrote ... data_colab.yaml` path:<br>`________________` |
| **Y5** | Run **YOLOv5s** train cell (long run) | Finished? ☐ Yes Time: `____` `best.pt` exists under `results/exp2/baseline_yolov5/weights/`? ☐ |
| **Y6** | Run **YOLOv8s** train cell | Finished? ☐ Yes Time: `____` |
| **Y7** | Run **evaluate / comparison_table.csv** cell | Paste printed table here:<br><br>`________________`<br><br>CSV path on Drive:<br>`________________` |

**Fill in metrics (from printed table or CSV)**

| Model | mAP50 | Precision | Recall |
|-------|-------|-------------|--------|
| YOLOv5s (baseline) | _____ | _____ | _____ |
| YOLOv8s (baseline) | _____ | _____ | _____ |
| YOLOv8s+CBAM (later) | _____ | _____ | _____ |

**Part 2 checklist**

- [ ] Both training runs finished (or you skipped Y5 intentionally)  
- [ ] `comparison_table.csv` is under `AnimalIntruders/results/exp2/`  
- [ ] You copied **weights** folders you need back to PC `results/exp2/` (optional but recommended)  

---

## If Colab disconnects during YOLO training (resume, not from zero)

Checkpoints are saved on **Drive** under:

`AnimalIntruders/results/exp2/<run_name>/weights/last.pt`

The notebook **cells 5 and 6** now **resume automatically**: if `last.pt` exists, they load it and call `train(resume=True)` so training continues where it stopped.

| Step | What you do |
|------|----------------|
| R1 | Reconnect Colab, **Runtime → GPU** again |
| R2 | Run cells **Y1 → Y4** again (install, mount Drive, paths, `data_colab.yaml`) |
| R3 | Run the **same** training cell (**Y5** for YOLOv5s or **Y6** for YOLOv8s). You should see **“Resuming from checkpoint:”** and `last.pt` path |
| R4 | Do **not** delete `results/exp2/baseline_yolov5` or `.../baseline_yolov8s` on Drive unless you want a full restart |

**To start that run again from epoch 0** (not resume): on Drive delete the folder `baseline_yolov5` or `baseline_yolov8s`, **or** in the notebook set `RESTART_FROM_ZERO = True` in that cell (then run it once; set back to `False` for normal resume behavior).

---

## After YOLO training finishes (all cells ran OK)

**On Google Drive you now have:**

| Item | Where (example) | What it is |
|------|-------------------|------------|
| Trained weights | `.../results/exp2/baseline_yolov5/weights/best.pt` and `last.pt` | Best / latest YOLOv5s model |
| Trained weights | `.../results/exp2/baseline_yolov8s/weights/best.pt` and `last.pt` | Best / latest YOLOv8s model |
| Training logs | same folders (`results.csv`, plots, `args.yaml`, etc.) | Curves, config used |
| Comparison table | `.../results/exp2/comparison_table.csv` | From **cell 7** — mAP50, Precision, Recall on **test** |

**Cell 7** does *not* train again; it only **runs validation** on saved `best.pt` files and writes the CSV.

**What you do next (project order):**

1. **Download to your PC** — Copy the whole `AnimalIntruders/results/exp2/` folder from Drive into your repo as `results/exp2/` so you have weights and CSV locally for the report and later stages.
2. **Write up Experiment 2** — Use `comparison_table.csv` + screenshots of training curves for your paper / PAAMS submission.
3. **Later stages (not Colab YOLO):**  
   - **Stage 3** — `exp1/` signal + 1D-CNN on your PC (if not done yet).  
   - **Stage 5** — `exp3/` MAS fusion: vision branch can use these YOLO weights (or simplified confidences) + geophone branch.  
   - **Dashboard** — `ui/dashboard.html` demo when simulation is ready.

You do **not** need to run the YOLO training cells again unless you change data, epochs, or want a new experiment.

---

## After Colab (back on your PC)

| # | Step | Your notes |
|---|------|------------|
| P1 | Copy `results/exp2/` from Drive → project `results/exp2/` | ☐ Done |
| P2 | Copy `data/synthetic/` from Drive → project `data/synthetic/` (if you generated SDXL) | ☐ Done |
| P3 | Re-run local merge / labelling workflow when synthetic images have YOLO labels (later stage) | ☐ N/A ☐ Planned |

---

## Quick path reference

| Location | Role |
|----------|------|
| `MyDrive/AnimalIntruders/data/processed/` | YOLO dataset (uploaded from PC) |
| `MyDrive/AnimalIntruders/data/synthetic/` | SDXL outputs (Colab writes) |
| `MyDrive/AnimalIntruders/results/exp2/` | YOLO runs + `comparison_table.csv` (Colab writes) |

More detail: [`COLAB_DRIVE_UPLOAD.md`](COLAB_DRIVE_UPLOAD.md)

---

## If something fails (one line each)

| Step ID | Error message (paste) | What you changed / fix |
|---------|----------------------|-------------------------|
| | | |

---

*End of plan — keep this file in the repo and update **Your notes** every time you run Colab.*
