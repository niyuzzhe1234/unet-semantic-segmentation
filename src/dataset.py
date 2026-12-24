"""PASCAL VOC segmentation dataset and visualization helpers."""
import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

# PASCAL VOC 2012: 21 classes (index 0 = background, 255 = ignore/border)
VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# Standard PASCAL VOC palette (index -> RGB)
VOC_COLORMAP = [
    (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128),
    (128, 0, 128), (0, 128, 128), (128, 128, 128), (64, 0, 0), (192, 0, 0),
    (64, 128, 0), (192, 128, 0), (64, 0, 128), (192, 0, 128), (64, 128, 128),
    (192, 128, 128), (0, 64, 0), (128, 64, 0), (0, 192, 0), (128, 192, 0),
    (0, 64, 128),
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def colorize_mask(mask: np.ndarray, num_classes: int = 21) -> np.ndarray:
    """Convert an index mask (H, W) into an RGB image (H, W, 3)."""
    palette = np.array(VOC_COLORMAP[:num_classes], dtype=np.uint8)
    mask = np.clip(mask, 0, num_classes - 1)
    return palette[mask]


def _random_resized_crop(img: Image.Image, mask: Image.Image, size: int,
                         scale=(0.6, 1.0), ratio=(0.75, 1.33)):
    """Paired random resized crop applied to both image and mask."""
    w, h = img.size
    area = w * h
    for _ in range(10):
        target_area = area * random.uniform(*scale)
        aspect = random.uniform(*ratio)
        cw = int(round(math.sqrt(target_area * aspect)))
        ch = int(round(math.sqrt(target_area / aspect)))
        if cw <= w and ch <= h and cw > 0 and ch > 0:
            x0 = random.randint(0, w - cw)
            y0 = random.randint(0, h - ch)
            img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((size, size), Image.BILINEAR)
            mask = mask.crop((x0, y0, x0 + cw, y0 + ch)).resize((size, size), Image.NEAREST)
            return img, mask
    img = img.resize((size, size), Image.BILINEAR)
    mask = mask.resize((size, size), Image.NEAREST)
    return img, mask


class VOCSegDataset(Dataset):
    """Segmentation dataset backed by images/<split> and masks/<split> folders."""

    def __init__(self, root: str, split: str = "train", size: int = 256,
                 augment: bool = False):
        self.root = root
        self.split = split
        self.size = size
        self.augment = augment
        self.image_dir = os.path.join(root, "images", split)
        self.mask_dir = os.path.join(root, "masks", split)

        if not os.path.isdir(self.image_dir) or not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(
                f"Dataset folders not found: {self.image_dir} / {self.mask_dir}. "
                f"Run src/extract_voc.py first.")

        names = sorted(f for f in os.listdir(self.image_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        self.items = []
        for name in names:
            stem = os.path.splitext(name)[0]
            mask_name = stem + ".png"
            mask_path = os.path.join(self.mask_dir, mask_name)
            if os.path.exists(mask_path):
                self.items.append((os.path.join(self.image_dir, name), mask_path))

        self.jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2,
                                  hue=0.05) if augment else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, mask_path = self.items[idx]
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        if self.augment:
            img, mask = _random_resized_crop(img, mask, self.size)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            img = self.jitter(img)
        else:
            img = img.resize((self.size, self.size), Image.BILINEAR)
            mask = mask.resize((self.size, self.size), Image.NEAREST)

        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(arr).permute(2, 0, 1).float()

        mask_arr = np.array(mask, dtype=np.int64)
        mask_t = torch.from_numpy(mask_arr).long()
        return img_t, mask_t
