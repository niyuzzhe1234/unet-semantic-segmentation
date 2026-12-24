"""Generate report figures: training curves, mIoU comparison, per-class IoU,
confusion matrix, qualitative results and the model architecture diagram.

Usage:
    python scripts/make_figures.py
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import VOC_CLASSES, VOCSegDataset, colorize_mask
from src.evaluate import load_checkpoint, validate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
EVAL_DIR = os.path.join(PROJECT_ROOT, "results", "eval")
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
DATA_DIR = r"D:\AI\data\voc"

DISPLAY_NAMES = {
    "baseline": "Baseline U-Net",
    "cbam": "+CBAM",
    "aspp": "+ASPP",
    "full_ce": "+CBAM+ASPP (CE)",
    "full_cedice": "+CBAM+ASPP (CE+Dice)",
}


def read_history(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def plot_training_curves():
    names = [d for d in DISPLAY_NAMES if os.path.exists(os.path.join(RUNS_DIR, d, "history.csv"))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        rows = read_history(os.path.join(RUNS_DIR, name, "history.csv"))
        ep = [int(r["epoch"]) for r in rows if r["val_miou"] != ""]
        miou = [float(r["val_miou"]) for r in rows if r["val_miou"] != ""]
        eps = [int(r["epoch"]) for r in rows]
        loss = [float(r["train_loss"]) for r in rows]
        label = DISPLAY_NAMES.get(name, name)
        axes[0].plot(ep, miou, marker="o", markersize=3, label=label)
        axes[1].plot(eps, loss, label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation mIoU")
    axes[0].set_title("Validation mIoU vs Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training loss")
    axes[1].set_title("Training loss vs Epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "training_curves.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", out)


def plot_miou_comparison():
    names = [d for d in DISPLAY_NAMES if os.path.exists(os.path.join(EVAL_DIR, d + ".json"))]
    labels, values = [], []
    for name in names:
        with open(os.path.join(EVAL_DIR, name + ".json"), encoding="utf-8") as f:
            res = json.load(f)
        labels.append(DISPLAY_NAMES.get(name, name))
        values.append(res["miou"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, values, color=["#6c8ebf", "#82b366", "#d6b656", "#b85450", "#9673a6"][:len(labels)])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("mIoU (val)")
    ax.set_title("mIoU comparison of U-Net variants")
    ax.set_ylim(0, max(values) * 1.15 if values else 1)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right", fontsize=8)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "miou_comparison.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", out)


def plot_per_class(run="full_cedice"):
    path = os.path.join(EVAL_DIR, run + ".json")
    if not os.path.exists(path):
        print("skip per-class: no", path)
        return
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    ious = [res["per_class_iou"][str(i)] for i in range(len(VOC_CLASSES))]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(VOC_CLASSES, ious, color="#6c8ebf")
    ax.set_ylabel("IoU")
    ax.set_title(f"Per-class IoU ({DISPLAY_NAMES.get(run, run)})")
    ax.set_xticks(range(len(VOC_CLASSES)))
    ax.set_xticklabels(VOC_CLASSES, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "per_class_iou.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", out)


def plot_confusion(run="full_cedice"):
    path = os.path.join(EVAL_DIR, run + ".json")
    if not os.path.exists(path):
        print("skip confusion: no", path)
        return
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    cm = np.array(res["confusion_matrix"], dtype=np.float64)
    cmn = cm / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(VOC_CLASSES)))
    ax.set_yticks(range(len(VOC_CLASSES)))
    ax.set_xticklabels(VOC_CLASSES, rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels(VOC_CLASSES, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Normalized confusion matrix ({DISPLAY_NAMES.get(run, run)})")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", out)


def plot_qualitative(run="full_cedice", baseline="baseline", n=3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full_path = os.path.join(RUNS_DIR, run, "best.pth")
    base_path = os.path.join(RUNS_DIR, baseline, "best.pth")
    if not (os.path.exists(full_path) and os.path.exists(base_path)):
        print("skip qualitative: checkpoints missing")
        return
    model_full, ckpt_full = load_checkpoint(full_path, device)
    model_base, ckpt_base = load_checkpoint(base_path, device)
    size = ckpt_full.get("size", 256)
    ds = VOCSegDataset(DATA_DIR, "val", size=size, augment=False)

    idxs = list(range(0, len(ds), max(1, len(ds) // n)))[:n]
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for row, idx in enumerate(idxs):
        img_t, mask_t = ds[idx]
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img_t.permute(1, 2, 0).numpy() * std + mean).clip(0, 1)
        gt = mask_t.numpy()
        x = img_t.unsqueeze(0).to(device)
        with torch.no_grad():
            pred_full = model_full(x).argmax(1)[0].cpu().numpy()
            pred_base = model_base(x).argmax(1)[0].cpu().numpy()
        axes[row, 0].imshow(img)
        axes[row, 0].set_title("Input")
        axes[row, 1].imshow(colorize_mask(gt))
        axes[row, 1].set_title("Ground truth")
        axes[row, 2].imshow(colorize_mask(pred_base))
        axes[row, 2].set_title("Baseline U-Net")
        axes[row, 3].imshow(colorize_mask(pred_full))
        axes[row, 3].set_title(DISPLAY_NAMES.get(run, run))
        for c in range(4):
            axes[row, c].axis("off")
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "qualitative.png")
    plt.savefig(out, dpi=170, bbox_inches="tight")
    plt.close()
    print("saved", out)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1",
                                    facecolor=color, edgecolor="#333333", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    def arrow(x1, y1, x2, y2, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=10, linestyle=ls, color="#444444"))

    enc_color, dec_color, extra = "#dae8fc", "#d5e8d4", "#ffe6cc"
    # encoder boxes
    enc = [("3×256×256", 0.3), ("64", 1.9), ("128", 3.2), ("256", 4.5), ("512", 5.8)]
    for i, (txt, x) in enumerate(enc):
        box(x, 2.4, 1.2, 1.2, ("Input\n" if i == 0 else f"Enc{i}\n") + txt, enc_color)
    # bottleneck
    box(7.1, 2.4, 1.5, 1.2, "1024\nASPP", extra)
    ax.text(7.85, 2.15, "CBAM in every block", ha="center", fontsize=8, color="#b45f06")
    # decoder boxes
    dec = [("512", 8.95), ("256", 10.1), ("128", 11.25), ("64", 12.4)]
    for i, (txt, x) in enumerate(dec):
        box(x, 2.4, 1.1, 1.2, f"Dec{i + 1}\n{txt}", dec_color)
    box(13.55, 2.4, 0.4, 1.2, "", enc_color)
    # arrows main path
    xs = [1.5, 3.1, 4.4, 5.7, 7.0, 8.6, 8.95, 10.1, 11.25, 12.4, 13.5]
    # connect encoder sequentially
    arrow(1.5, 3.0, 1.9, 3.0)
    arrow(3.1, 3.0, 3.2, 3.0)
    arrow(4.4, 3.0, 4.5, 3.0)
    arrow(5.7, 3.0, 5.8, 3.0)
    arrow(7.0, 3.0, 7.1, 3.0)
    arrow(8.6, 3.0, 8.95, 3.0)
    arrow(10.05, 3.0, 10.1, 3.0)
    arrow(11.2, 3.0, 11.25, 3.0)
    arrow(12.35, 3.0, 12.4, 3.0)
    arrow(13.5, 3.0, 13.55, 3.0)
    # skip connections
    for (x_enc, x_dec) in [(5.8, 10.1), (4.5, 11.25), (3.2, 12.4)]:
        ax.add_patch(FancyArrowPatch((x_enc + 0.6, 3.6), (x_dec + 0.55, 3.6),
                                     arrowstyle="-|>", mutation_scale=10,
                                     linestyle="--", color="#888888",
                                     connectionstyle="arc3,rad=-0.25"))
    ax.text(7.0, 5.2, "Improved U-Net: CBAM attention + ASPP multi-scale context + CE/Dice loss",
            ha="center", fontsize=11, weight="bold")
    ax.text(7.0, 1.5, "Output: 21 classes (VOC 2012 incl. background), 256×256 input",
            ha="center", fontsize=9)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "architecture.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_architecture()
    plot_training_curves()
    plot_miou_comparison()
    plot_per_class()
    plot_confusion()
    plot_qualitative()


if __name__ == "__main__":
    main()
