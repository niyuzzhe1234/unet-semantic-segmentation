"""Evaluation utilities: per-class IoU / mIoU and checkpoint loading."""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.dataset import VOCSegDataset, VOC_CLASSES
from src.metrics import ConfusionMatrix
from src.models import UNet, UNetResNet


@torch.no_grad()
def validate(model, loader, device, num_classes: int = 21,
             ignore_index: int = 255) -> ConfusionMatrix:
    """Run model over a loader and return the confusion matrix."""
    model.eval()
    cm = ConfusionMatrix(num_classes, ignore_index)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1)
        cm.update(preds.cpu(), masks)
    return cm


def build_model_from_config(arch: str = "unet", use_cbam: bool = False,
                            use_aspp: bool = False, base_channels: int = 64,
                            num_classes: int = 21, pretrained: bool = False):
    if arch == "unet_resnet34":
        return UNetResNet(num_classes=num_classes, use_cbam=use_cbam,
                          use_aspp=use_aspp, pretrained=pretrained)
    return UNet(num_classes=num_classes, base_channels=base_channels,
                use_cbam=use_cbam, use_aspp=use_aspp)


def load_checkpoint(path: str, device: str = "cuda"):
    """Load a checkpoint saved by src/train.py -> (model, ckpt_dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model_from_config(
        arch=ckpt.get("arch", "unet"),
        use_cbam=ckpt.get("use_cbam", False),
        use_aspp=ckpt.get("use_aspp", False),
        base_channels=ckpt.get("base_channels", 64),
        num_classes=ckpt.get("num_classes", 21),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, ckpt


def main():
    parser = argparse.ArgumentParser(description="Evaluate a segmentation checkpoint")
    parser.add_argument("--data-dir", default=r"D:\AI\data\voc")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(args.checkpoint, device)
    size = ckpt.get("size", 256)
    ds = VOCSegDataset(args.data_dir, args.split, size=size, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    cm = validate(model, loader, device, ckpt.get("num_classes", 21))
    ious = cm.iou().tolist()
    result = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "miou": cm.miou(),
        "miou_no_background": cm.miou(ignore_background=True),
        "pixel_accuracy": cm.pixel_accuracy(),
        "per_class_iou": {i: v for i, v in enumerate(ious)},
        "class_names": VOC_CLASSES,
        "confusion_matrix": cm.mat.tolist(),
    }
    print(json.dumps(result, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
