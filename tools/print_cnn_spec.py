"""
Dump full architecture spec for the geophone 1D-CNN.

Reviewer item P1: kernel sizes, channel widths, pooling, total parameters,
per-layer output shapes, and an estimate of MACs / FLOPs per 2-second
input (sample_rate * duration_s = 1000 * 2.0 = 2000 samples).

Output: results/exp_revision/cnn1d_architecture.txt

Run: python tools/print_cnn_spec.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import EXP1, EXP1_CLASS_NAMES, ROOT  # noqa: E402
from exp1.cnn1d import CNN1D  # noqa: E402

OUT_DIR = ROOT / "results" / "exp_revision"
OUT_PATH = OUT_DIR / "cnn1d_architecture.txt"


def _per_layer_shapes(model: torch.nn.Module, x: torch.Tensor) -> list[tuple[str, str, str, int]]:
    """Run a forward pass and report (layer_name, layer_type, output_shape, n_params) per leaf module."""
    rows: list[tuple[str, str, str, int]] = []
    activations: dict[str, torch.Tensor] = {}

    def _hook(name: str):
        def _fn(_module, _inp, out):
            activations[name] = out.detach()

        return _fn

    handles = []
    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0:
            handles.append(mod.register_forward_hook(_hook(name)))

    with torch.no_grad():
        model(x)

    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0:
            shape = tuple(activations[name].shape) if name in activations else ()
            n_params = sum(p.numel() for p in mod.parameters())
            rows.append((name, type(mod).__name__, str(shape), n_params))

    for h in handles:
        h.remove()
    return rows


def _conv1d_macs(c_in: int, c_out: int, k: int, l_out: int) -> int:
    """MAC count for a Conv1d layer producing output length l_out (no bias)."""
    return c_in * c_out * k * l_out


def _estimate_macs(input_len: int) -> dict[str, int]:
    """Hand-computed MAC budget for the four conv layers + the two FC layers."""
    macs: dict[str, int] = {}
    after = {"conv0": input_len}
    macs["Conv1d(1,32,k=7)"] = _conv1d_macs(1, 32, 7, after["conv0"])
    after["pool0"] = after["conv0"] // 2
    macs["Conv1d(32,64,k=5)"] = _conv1d_macs(32, 64, 5, after["pool0"])
    after["pool1"] = after["pool0"] // 2
    macs["Conv1d(64,128,k=5)"] = _conv1d_macs(64, 128, 5, after["pool1"])
    after["pool2"] = after["pool1"] // 2
    macs["Conv1d(128,256,k=3)"] = _conv1d_macs(128, 256, 3, after["pool2"])
    macs["Linear(256,64)"] = 256 * 64
    macs["Linear(64,4)"] = 64 * 4
    return macs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_classes = len(EXP1_CLASS_NAMES)
    sr = int(EXP1["sample_rate"])
    dur = float(EXP1["duration_s"])
    input_len = int(sr * dur)

    model = CNN1D(n_classes=n_classes, dropout=float(EXP1["dropout_rate"]))
    model.eval()
    x = torch.zeros(1, 1, input_len)

    rows = _per_layer_shapes(model, x)
    macs_by_layer = _estimate_macs(input_len)
    total_macs = sum(macs_by_layer.values())
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("AgriDetect 1D-CNN architecture (Geophone Behaviour Agent)")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Source            : exp1/cnn1d.py (class CNN1D)")
    lines.append(f"Input             : (batch, 1, {input_len})  "
                 f"= ({sr} Hz x {dur} s, single channel)")
    lines.append(f"Output classes    : {n_classes}  ({', '.join(EXP1_CLASS_NAMES)})")
    lines.append(f"Dropout (head)    : {float(EXP1['dropout_rate'])}")
    lines.append("")
    lines.append("Layer-by-layer specification")
    lines.append("-" * 72)
    lines.append(f"{'#':>2}  {'Layer':<10}  {'Type':<18}  {'Output shape':<22}  "
                 f"{'Params':>9}")
    lines.append("-" * 72)
    for i, (name, ltype, shape, p) in enumerate(rows):
        lines.append(f"{i:>2}  {name:<10}  {ltype:<18}  {shape:<22}  {p:>9,}")
    lines.append("-" * 72)
    lines.append(f"Total parameters     : {total_params:>10,}")
    lines.append(f"Trainable parameters : {trainable_params:>10,}")
    lines.append("")
    lines.append("Hand-computed MAC budget (single 2 s input)")
    lines.append("-" * 72)
    for layer, m in macs_by_layer.items():
        lines.append(f"  {layer:<22}  {m:>14,} MACs")
    lines.append(f"  {'TOTAL':<22}  {total_macs:>14,} MACs   "
                 f"({total_macs * 2:,} FLOPs)")
    lines.append("")
    lines.append("Optional torchinfo summary")
    lines.append("-" * 72)
    try:
        from torchinfo import summary as _ti_summary  # type: ignore

        info = _ti_summary(
            model,
            input_size=(1, 1, input_len),
            col_names=("input_size", "output_size", "num_params", "kernel_size"),
            verbose=0,
        )
        lines.append(str(info))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"(torchinfo unavailable: {exc})")
    lines.append("")
    lines.append("Notes")
    lines.append("-" * 72)
    lines.append("- All ReLU activations are inplace; AdaptiveAvgPool1d collapses time to 1.")
    lines.append("- Pooling is MaxPool1d(stride=2) after each of the first three Conv1d blocks.")
    lines.append("- Kernel sizes per conv layer (in order): 7, 5, 5, 3.")
    lines.append("- Channel widths per conv layer (in order): 1->32->64->128->256.")
    lines.append("- The classifier head is Flatten -> Dropout(0.3) -> Linear(256,64) ")
    lines.append("  -> ReLU -> Linear(64, n_classes).")
    lines.append("")
    txt = "\n".join(lines)
    OUT_PATH.write_text(txt, encoding="utf-8")
    safe = txt.encode("ascii", "replace").decode("ascii")
    print(safe)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
