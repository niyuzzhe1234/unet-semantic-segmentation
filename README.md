# 基于改进 U-Net 的多类别语义分割系统

PASCAL VOC 2012（21 类）语义分割课程项目：自实现 U-Net 基线，并加入 **CBAM 注意力**、**ASPP 多尺度上下文** 与 **CE+Dice 联合损失**，配套 Gradio 可视化演示、完整消融实验与可复现实验脚本。

## 项目简介

- **任务**：像素级多类别语义分割（21 类，含背景；255 为忽略边界）
- **数据集**：PASCAL VOC 2012 segmentation（train 1464 / val 1449）
- **基线模型**：U-Net（4 层下采样，通道 64→1024，31.4M 参数）
- **改进点**：
  1. 编码器/解码器每个 DoubleConv 后加入 **CBAM**（通道注意力 + 空间注意力），增强重要通道与目标区域的响应
  2. 瓶颈层加入 **ASPP**（1×1、膨胀率 6/12/18 的 3×3、全局池化四/五分支），扩大感受野、融合多尺度上下文
  3. 损失函数由 CE 改为 **CE + Dice 联合损失**，缓解类别不平衡
- **功能**：训练、评估（mIoU / Per-class IoU）、Gradio 上传图片实时分割演示

## 环境依赖

- Windows / Linux，Python ≥ 3.10（本项目在 Python 3.14 下验证）
- NVIDIA GPU（项目在 RTX 5060 Laptop 8GB 上训练），CUDA 12.8 版 PyTorch
- 安装：

```bash
pip install -r requirements.txt
# CUDA 12.8 版 torch/torchvision 建议按官网命令安装：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

依赖见 [requirements.txt](requirements.txt)。

## 数据准备

1. 下载 PASCAL VOC 2012 segmentation 数据（本项目使用 HuggingFace 的 `nateraw/pascal-voc-2012` parquet，含 train/val 两个文件）：

```bash
python src/extract_voc.py --parquet-dir data/voc_parquet --out-dir data/voc
```

脚本会把 parquet 中的 RGB 调色板掩码转换为类别索引掩码，输出：

```
data/voc/
├── images/train/   1464 张 .jpg
├── images/val/     1449 张 .jpg
├── masks/train/    1464 张 .png（像素值 0~20，255=ignore）
└── masks/val/      1449 张 .png
```

也可以直接使用官方 VOC2012 的 `JPEGImages` 与 `SegmentationClass` 目录，按 `images/<split>/xxx.jpg` 与 `masks/<split>/xxx.png` 对应放置即可（本项目目录名固定为 `images`/`masks`）。

## 运行教程

```bash
# 1) 基线 U-Net（CE）
python -m src.train --data-dir data/voc --out-dir runs/baseline --epochs 20

# 2) 加入 CBAM
python -m src.train --data-dir data/voc --out-dir runs/cbam --epochs 20 --use-cbam

# 3) 加入 ASPP
python -m src.train --data-dir data/voc --out-dir runs/aspp --epochs 20 --use-aspp

# 4) 完整模型（CBAM+ASPP，CE）
python -m src.train --data-dir data/voc --out-dir runs/full_ce --epochs 20 --use-cbam --use-aspp

# 5) 完整模型 + CE+Dice 联合损失
python -m src.train --data-dir data/voc --out-dir runs/full_cedice --epochs 20 --use-cbam --use-aspp --loss ce_dice

# 评估（输出 mIoU、mIoU(不含背景)、像素准确率、Per-class IoU）
python -m src.evaluate --data-dir data/voc --checkpoint runs/full_cedice/best.pth --out-json results/eval/full_cedice.json

# Gradio 演示
python app.py --checkpoint runs/full_cedice/best.pth
```

训练默认：AdamW（lr=1e-3，weight_decay=1e-4）、余弦退火、batch=8、输入 256×256、AMP 混合精度；每个 epoch 后在验证集上计算 mIoU 并保存 `best.pth`。Windows 下如多进程 DataLoader 报错可加 `--num-workers 0`。

## 项目目录结构

```
unet-seg/
├── app.py                  # Gradio 可视化演示
├── requirements.txt
├── README.md
├── LICENSE
├── src/
│   ├── dataset.py          # VOC 数据集、增强、调色板/配色
│   ├── loss.py             # 交叉熵 / Dice / CE+Dice
│   ├── metrics.py          # 混淆矩阵、Per-class IoU、mIoU
│   ├── models/
│   │   ├── unet.py         # U-Net（可开关 CBAM / ASPP）
│   │   ├── cbam.py         # CBAM 注意力模块
│   │   └── aspp.py         # ASPP 多尺度上下文模块
│   ├── train.py            # 训练脚本
│   ├── evaluate.py         # 评估与 checkpoint 加载
│   └── extract_voc.py      # parquet -> images/masks
├── scripts/
│   ├── run_experiments.ps1 # 一键跑 5 组消融实验
│   └── make_figures.py     # 实验结果图、对比图、架构图
├── results/                # 评估 JSON、图表、可视化结果
└── runs/                   # 训练日志与权重（不提交）
```

## 实验结果

（训练完成后填入：各配置最佳 mIoU、参数量、每类 IoU 与可视化图）

## 可视化样例

（训练完成后放 `results/figures/qualitative.png` 等图片）

## 大模型使用说明

见课程报告第八章（如实记录使用的大模型工具、环节、占比与问题总结）。

## 参考文献

- Ronneberger et al., U-Net: Convolutional Networks for Biomedical Image Segmentation, MICCAI 2015.
- Woo et al., CBAM: Convolutional Block Attention Module, ECCV 2018.
- Chen et al., DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs, TPAMI 2018.

## 许可

MIT License
