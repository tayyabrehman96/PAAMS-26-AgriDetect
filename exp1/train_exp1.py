"""
Train 1D-CNN on synthetic geophone waveforms
(digging / pecking / walking / no_threat).

Writes: results/exp1/best_model.pt, metrics.csv, confusion_matrix.png, waveforms.png
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import EXP1, EXP1_CLASS_NAMES, ROOT  # noqa: E402
from exp1.cnn1d import CNN1D  # noqa: E402

RESULTS_DIR = ROOT / "results" / "exp1"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sr = int(EXP1["sample_rate"])
    dur = float(EXP1["duration_s"])
    n_pc = int(EXP1["n_per_class"])
    seed = int(EXP1["seed"])

    from exp1.signal_simulator import build_arrays  # noqa: WPS433 (runtime import after path fix)

    X, y = build_arrays(n_pc, seed, sample_rate=sr, duration_s=dur)

    # Reviewer item P1: use a SEPARATE held-out test set so that the
    # numbers reported in the paper come from data the model truly never
    # saw during training or model selection. Two-stage split:
    #   1. train_full (85%) vs test (15%)   - seed = seed
    #   2. train (~70%)     vs val   (~15%) - seed = seed + 1
    test_frac = float(EXP1.get("test_fraction", 0.15))
    val_frac_within = float(EXP1["val_fraction"])  # of remaining train_full
    X_trval, X_test, y_trval, y_test = train_test_split(
        X,
        y,
        test_size=test_frac,
        random_state=seed,
        stratify=y,
    )
    val_size_relative = val_frac_within / (1.0 - test_frac)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval,
        y_trval,
        test_size=val_size_relative,
        random_state=seed + 1,
        stratify=y_trval,
    )

    X_train_t = torch.from_numpy(X_train).float().unsqueeze(1)
    y_train_t = torch.from_numpy(y_train).long()
    X_val_t = torch.from_numpy(X_val).float().unsqueeze(1)
    y_val_t = torch.from_numpy(y_val).long()
    X_test_t = torch.from_numpy(X_test).float().unsqueeze(1)
    y_test_t = torch.from_numpy(y_test).long()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=128,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=256, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=256, shuffle=False)

    model = CNN1D(n_classes=len(EXP1_CLASS_NAMES), dropout=float(EXP1["dropout_rate"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(EXP1["learning_rate"]))
    crit = nn.CrossEntropyLoss()

    best_val = -1.0
    best_state = None
    epochs = int(EXP1["epochs"])

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += int((pred == yb).sum().cpu())
                total += yb.numel()
        val_acc = correct / max(total, 1)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"epoch {ep:3d}  train_loss={np.mean(losses):.4f}  val_acc={val_acc:.4f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "classes": EXP1_CLASS_NAMES}, RESULTS_DIR / "best_model.pt")

    # Final evaluation on the held-out TEST split (different seed).
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb).argmax(dim=1).cpu().numpy()
            all_pred.append(pred)
            all_true.append(yb.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EXP1_CLASS_NAMES))))

    # Also report val accuracy on the model-selection split, for reference.
    val_pred, val_true = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            val_pred.append(model(xb).argmax(dim=1).cpu().numpy())
            val_true.append(yb.numpy())
    val_acc_final = accuracy_score(np.concatenate(val_true), np.concatenate(val_pred))

    with open(RESULTS_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["test_accuracy", f"{acc:.6f}"])
        w.writerow(["val_accuracy_final", f"{val_acc_final:.6f}"])
        w.writerow(["best_val_accuracy_during_train", f"{best_val:.6f}"])
        w.writerow(["n_train", str(len(y_train))])
        w.writerow(["n_val", str(len(y_val))])
        w.writerow(["n_test", str(len(y_test))])
        w.writerow(["epochs", str(epochs)])
        w.writerow(["seed_test_split", str(seed)])
        w.writerow(["seed_val_split", str(seed + 1)])

    report = classification_report(
        y_true,
        y_pred,
        target_names=EXP1_CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_xticks(range(len(EXP1_CLASS_NAMES)))
    ax.set_yticks(range(len(EXP1_CLASS_NAMES)))
    ax.set_xticklabels(EXP1_CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(EXP1_CLASS_NAMES)
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="w" if cm[i, j] > cm.max() / 2 else "k")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Example waveforms
    fig, axes = plt.subplots(len(EXP1_CLASS_NAMES), 1, figsize=(10, 8), sharex=True)
    axes = np.atleast_1d(axes)
    for c, ax in enumerate(axes):
        idx = int(np.where(y == c)[0][0])
        ax.plot(X[idx], lw=0.8)
        ax.set_ylabel(EXP1_CLASS_NAMES[c])
    axes[-1].set_xlabel("Sample")
    fig.suptitle("One random waveform per class (after shuffle)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "waveforms.png", dpi=150)
    plt.close(fig)

    print("Saved:", RESULTS_DIR / "best_model.pt")
    print(f"Final val  accuracy: {val_acc_final:.6f}  (used for model selection)")
    print(f"Held-out test accuracy: {acc:.6f}  (n={len(y_test)})")
    print(classification_report(y_true, y_pred, target_names=EXP1_CLASS_NAMES, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
