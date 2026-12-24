"""Train the improved U-Net on PASCAL VOC 2012 segmentation."""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import VOCSegDataset
from src.evaluate import validate
from src.losses import build_criterion
from src.models import UNet, UNetResNet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train U-Net variants on VOC 2012")
    parser.add_argument("--data-dir", default=r"D:\AI\data\voc")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--arch", choices=["unet", "unet_resnet34"],
                        default="unet_resnet34")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--use-cbam", action="store_true")
    parser.add_argument("--use-aspp", action="store_true")
    parser.add_argument("--loss", choices=["ce", "ce_dice"], default="ce")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=21)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--val-every", type=int, default=1)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = VOCSegDataset(args.data_dir, "train", args.size, augment=True)
    val_ds = VOCSegDataset(args.data_dir, "val", args.size, augment=False)
    loader_kwargs = dict(num_workers=args.num_workers, pin_memory=True,
                         persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, **loader_kwargs)

    if args.arch == "unet_resnet34":
        model = UNetResNet(num_classes=args.num_classes, use_cbam=args.use_cbam,
                           use_aspp=args.use_aspp,
                           pretrained=not args.no_pretrained).to(device)
    else:
        model = UNet(num_classes=args.num_classes, base_channels=args.base_channels,
                     use_cbam=args.use_cbam, use_aspp=args.use_aspp).to(device)
    criterion = build_criterion(args.loss, args.num_classes, args.ignore_index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = (device == "cuda") and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[config] device={device} params={n_params / 1e6:.2f}M "
          f"train={len(train_ds)} val={len(val_ds)} amp={use_amp}")
    print(f"[config] cbam={args.use_cbam} aspp={args.use_aspp} loss={args.loss} "
          f"size={args.size} epochs={args.epochs} lr={args.lr}")

    meta = {
        "arch": args.arch,
        "use_cbam": args.use_cbam,
        "use_aspp": args.use_aspp,
        "base_channels": args.base_channels,
        "num_classes": args.num_classes,
        "size": args.size,
    }

    csv_path = os.path.join(args.out_dir, "history.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_miou",
                                "val_pixel_acc", "time_sec"])

    history = []
    best_miou = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        num_batches = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for images, masks in pbar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = total_loss / max(num_batches, 1)

        val_miou = None
        val_pacc = None
        if epoch % args.val_every == 0 or epoch == args.epochs:
            cm = validate(model, val_loader, device, args.num_classes, args.ignore_index)
            val_miou = cm.miou()
            val_pacc = cm.pixel_accuracy()
            if val_miou > best_miou:
                best_miou = val_miou
                torch.save({"model": model.state_dict(), **meta, "epoch": epoch,
                            "miou": val_miou, "args": vars(args)},
                           os.path.join(args.out_dir, "best.pth"))

        elapsed = time.time() - t0
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{lr:.6g}", f"{train_loss:.4f}",
                "" if val_miou is None else f"{val_miou:.4f}",
                "" if val_pacc is None else f"{val_pacc:.4f}", f"{elapsed:.1f}"])
        history.append({"epoch": epoch, "lr": lr, "train_loss": train_loss,
                        "val_miou": val_miou, "val_pixel_acc": val_pacc,
                        "time_sec": elapsed})
        msg = f"epoch {epoch}: loss={train_loss:.4f} time={elapsed:.1f}s"
        if val_miou is not None:
            msg += f" mIoU={val_miou:.4f} pacc={val_pacc:.4f} best={best_miou:.4f}"
        print(msg)
        torch.save({"model": model.state_dict(), **meta, "epoch": epoch,
                    "miou": val_miou, "args": vars(args)},
                   os.path.join(args.out_dir, "last.pth"))

    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "best_miou": best_miou, "history": history},
                  f, indent=2)
    print(f"done. best mIoU = {best_miou:.4f}")


if __name__ == "__main__":
    main()
