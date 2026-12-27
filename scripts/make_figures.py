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
RUNS_DIR = os.environ.get("UNET_RUNS_DIR", os.path.join(PROJECT_ROOT, "runs"))
EVAL_DIR = os.path.join(PROJECT_ROOT, "results", "eval")
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
DATA_DIR = os.environ.get("UNET_DATA_DIR", os.path.join(PROJECT_ROOT, "data", "voc"))
HISTORY_DIR = os.environ.get("UNET_HISTORY_DIR", os.path.join(PROJECT_ROOT, "results", "history"))


def history_path(name):
    p = os.path.join(RUNS_DIR, name, "history.csv")
    if not os.path.exists(p):
        p = os.path.join(HISTORY_DIR, name + ".csv")
    return p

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
    names = [d for d in DISPLAY_NAMES if os.path.exists(history_path(d))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        rows = read_history(history_path(name))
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
    """Draw the ResNet34-U-Net structure that matches src/models/unet_resnet.py."""
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1",
                                    facecolor=color, edgecolor="#333333", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, linespacing=1.25)

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, linestyle=ls, color="#444444"))

    enc_color, dec_color, extra = "#dae8fc", "#d5e8d4", "#ffe6cc"
    # encoder row (top)
    ey = 5.4
    box(0.2, ey, 1.4, 1.3, "Input\n3×256×256", enc_color)
    box(1.9, ey, 1.7, 1.3, "Stem\n64, 1/2", enc_color)
    box(3.9, ey, 1.7, 1.3, "layer1\n64, 1/4", enc_color)
    box(5.9, ey, 1.7, 1.3, "layer2\n128, 1/8", enc_color)
    box(7.9, ey, 1.7, 1.3, "layer3\n256, 1/16", enc_color)
    box(9.9, ey, 1.7, 1.3, "layer4\n512, 1/32", enc_color)
    ax.text(10.75, ey + 1.42, "ResNet34 encoder (ImageNet pretrained)", ha="center", fontsize=9,
            color="#1f4e79")
    # ASPP at bottleneck
    box(12.0, ey, 1.9, 1.3, "ASPP\n512→256, 1/32\n(optional)", extra)
    # decoder row (bottom)
    dy = 2.4
    box(12.0, dy, 1.7, 1.3, "Dec1\n256, 1/16", dec_color)
    box(9.9, dy, 1.7, 1.3, "Dec2\n128, 1/8", dec_color)
    box(7.9, dy, 1.7, 1.3, "Dec3\n64, 1/4", dec_color)
    box(5.9, dy, 1.7, 1.3, "Dec4\n64, 1/2", dec_color)
    box(3.9, dy, 1.7, 1.3, "Head 1×1\n→ 21, 1/2", extra)
    box(1.6, dy, 1.9, 1.3, "Upsample ×2\n→ 256×256\n21 classes", enc_color)

    # encoder flow: top row left -> right
    arrow(1.6, ey + 0.65, 1.9, ey + 0.65)
    arrow(3.6, ey + 0.65, 3.9, ey + 0.65)
    arrow(5.6, ey + 0.65, 5.9, ey + 0.65)
    arrow(7.6, ey + 0.65, 7.9, ey + 0.65)
    arrow(9.6, ey + 0.65, 9.9, ey + 0.65)
    arrow(11.6, ey + 0.65, 12.0, ey + 0.65)
    # ASPP -> Dec1
    arrow(12.95, ey, 12.95, dy + 1.3)
    # decoder flow: right -> left
    arrow(12.0, dy + 0.65, 11.6, dy + 0.65)
    arrow(9.9, dy + 0.65, 9.6, dy + 0.65)
    arrow(7.9, dy + 0.65, 7.6, dy + 0.65)
    arrow(5.9, dy + 0.65, 5.6, dy + 0.65)
    arrow(3.9, dy + 0.65, 3.5, dy + 0.65)

    # skip connections: layer3->Dec1, layer2->Dec2, layer1->Dec3, Stem->Dec4
    skips = [(8.75, 12.85), (6.75, 10.75), (4.75, 8.75), (2.75, 6.75)]
    for x_enc, x_dec in skips:
        ax.add_patch(FancyArrowPatch((x_enc, ey - 0.05), (x_dec, dy + 1.35),
                                     arrowstyle="-|>", mutation_scale=10,
                                     linestyle="--", color="#888888",
                                     connectionstyle="arc3,rad=-0.15"))
    # annotations
    ax.text(10.0, 8.35, "Improved U-Net: ResNet34 encoder + CBAM decoder + ASPP bottleneck + CE/Dice loss",
            ha="center", fontsize=11.5, weight="bold")
    ax.text(10.0, 4.35, "DecoderBlock: Upsample → concat skip → 2×(Conv3×3+BN+ReLU) → optional CBAM",
            ha="center", fontsize=9, color="#333333")
    ax.text(10.0, 1.55, "Loss: 0.5·CE + 0.5·Dice (ignore index 255)",
            ha="center", fontsize=9, color="#333333")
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
