"""Gradio web demo for the improved U-Net semantic segmentation model.

Usage:
    python app.py --checkpoint runs/full/best.pth
"""
import argparse
import glob
import os

import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.dataset import (IMAGENET_MEAN, IMAGENET_STD, VOC_CLASSES,
                         colorize_mask)
from src.evaluate import load_checkpoint


def _find_default_checkpoint():
    candidates = sorted(glob.glob(os.path.join("runs", "*", "best.pth")),
                        key=os.path.getmtime, reverse=True)
    return candidates[0] if candidates else ""


def build_predict_fn(model, ckpt, device):
    size = ckpt.get("size", 256)
    num_classes = ckpt.get("num_classes", 21)

    def predict(image: Image.Image):
        if image is None:
            return None, None
        image = image.convert("RGB")
        ow, oh = image.size
        img = image.resize((size, size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            logits = model(tensor)
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        color = colorize_mask(pred, num_classes)
        color_img = Image.fromarray(color).resize((ow, oh), Image.NEAREST)
        overlay = Image.blend(image, color_img, 0.5)
        return color_img, overlay

    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=_find_default_checkpoint())
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-browser", action="store_true",
                        help="不自动打开浏览器")
    args = parser.parse_args()

    if not args.checkpoint or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            "Checkpoint not found. Train first or pass --checkpoint path/to/best.pth")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(args.checkpoint, device)
    predict = build_predict_fn(model, ckpt, device)

    legend = ", ".join(VOC_CLASSES)
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="输入图片"),
        outputs=[
            gr.Image(type="pil", label="分割结果"),
            gr.Image(type="pil", label="叠加可视化"),
        ],
        title="基于改进 U-Net 的多类别语义分割系统",
        description=(
            f"PASCAL VOC 2012 21 类语义分割 | 模型: {os.path.basename(args.checkpoint)} | "
            f"mIoU: {ckpt.get('miou', 'N/A')}\n\n类别: {legend}"
        ),
        examples=[],
        flagging_mode="never",
    )
    demo.launch(server_name="127.0.0.1", server_port=args.port,
                inbrowser=not args.no_browser, share=args.share)


if __name__ == "__main__":
    main()
