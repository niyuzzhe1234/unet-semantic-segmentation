"""Extract PASCAL VOC 2012 parquet splits into images/ and masks/ folders.

Usage:
    python src/extract_voc.py --parquet-dir D:/AI/data/voc_parquet --out-dir D:/AI/data/voc
"""
import argparse
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import VOC_COLORMAP

# Pixels with the "void/ignore" colour in VOC masks map to 255.
IGNORE_COLOR = np.array([224, 224, 192], dtype=np.uint8)


def mask_to_index(mask: Image.Image) -> np.ndarray:
    """Convert a VOC mask image to an index mask (0..20, 255=ignore).

    The parquet masks are stored as RGB images using the VOC palette colours,
    so each pixel colour is mapped back to its class index.
    """
    if mask.mode in ("P", "L"):
        return np.array(mask).astype(np.uint8)

    arr = np.array(mask.convert("RGB"))
    out = np.full(arr.shape[:2], 255, dtype=np.uint8)
    for cls, color in enumerate(VOC_COLORMAP):
        color_arr = np.array(color, dtype=np.uint8)
        out[(arr == color_arr).all(-1)] = cls
    return out


def _bytes_of(field):
    """HuggingFace Image column entry -> raw bytes."""
    if isinstance(field, dict):
        return field.get("bytes")
    if isinstance(field, (bytes, bytearray)):
        return bytes(field)
    raise TypeError(f"Unsupported image field type: {type(field)}")


def extract_split(parquet_path: str, out_dir: str, split: str):
    table = pq.read_table(parquet_path, columns=["image", "mask"])
    images = table["image"].to_pylist()
    masks = table["mask"].to_pylist()
    print(f"[{split}] {len(images)} samples")

    img_dir = os.path.join(out_dir, "images", split)
    mask_dir = os.path.join(out_dir, "masks", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for i in range(len(images)):
        img_bytes = _bytes_of(images[i])
        mask_bytes = _bytes_of(masks[i])

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.save(os.path.join(img_dir, f"{i:06d}.jpg"), quality=95)

        mask = Image.open(io.BytesIO(mask_bytes))
        mask_arr = mask_to_index(mask)
        Image.fromarray(mask_arr, mode="L").save(os.path.join(mask_dir, f"{i:06d}.png"))

        if i == 0:
            uniq = np.unique(mask_arr)
            print(f"[{split}] mask mode={mask.mode} unique={uniq[:10]} ... total={len(uniq)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet-dir", default=r"D:\AI\data\voc_parquet")
    parser.add_argument("--out-dir", default=r"D:\AI\data\voc")
    args = parser.parse_args()

    for split, fname in (("train", "train-00000-of-00001.parquet"),
                         ("val", "val-00000-of-00001.parquet")):
        path = os.path.join(args.parquet_dir, fname)
        if os.path.exists(path):
            extract_split(path, args.out_dir, split)
        else:
            print(f"missing: {path}")


if __name__ == "__main__":
    main()
