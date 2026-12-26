# 基于改进 U-Net 的多类别语义分割系统

PASCAL VOC 2012（21 类）语义分割课程项目：自实现 U-Net 基线，并加入 **CBAM 注意力**、**ASPP 多尺度上下文** 与 **CE+Dice 联合损失**，配套 Gradio 可视化演示、完整消融实验与可复现实验脚本。

> **评阅老师快速入口**
> - 看报告：[实验报告 PDF](report/基于改进U-Net的多类别语义分割系统_实验报告.pdf)（25 页，另附 [Word](report/基于改进U-Net的多类别语义分割系统_实验报告.docx)）
> - 看结果：[results/figures/](results/figures/) 实验图表、[results/eval/](results/eval/) 各组 mIoU/逐类 IoU/混淆矩阵
> - 直接体验演示：下载 [Release v1.0](https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/tag/v1.0) 中的 `full_cedice_best.pth`，或 Windows 一键脚本 `powershell -ExecutionPolicy Bypass -File scripts\quick_demo.ps1`
> - 复现实验：数据集（train/val parquet）和全部 5 组权重都已放在 [Release v1.0](https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/tag/v1.0)，按下方步骤下载即可，无需再去 HuggingFace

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

> 说明：本仓库**不包含数据集和训练权重**（PASCAL VOC parquet 共约 333MB，单个 `best.pth` 约 100MB，超出 GitHub 单文件 100MB 限制）。
> 他人克隆后按下面步骤下载数据、训练即可复现全部结果；训练脚本会自动把权重保存到 `runs/<name>/best.pth` 供评估与 Gradio 演示使用。

## 数据准备

1. 下载 PASCAL VOC 2012 segmentation 数据（本项目使用 HuggingFace 的 `nateraw/pascal-voc-2012` parquet，含 train/val 两个文件），放到 `data/voc_parquet/`。**推荐直接从本项目 Release 下载**（已上传同样的两个文件，省去访问 HuggingFace）：

```bash
mkdir -p data/voc_parquet
curl -L -o data/voc_parquet/train-00000-of-00001.parquet \
  https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/download/v1.0/train-00000-of-00001.parquet
curl -L -o data/voc_parquet/val-00000-of-00001.parquet \
  https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/download/v1.0/val-00000-of-00001.parquet
```

也可以从 HuggingFace 原地址下载（国内可把 `huggingface.co` 换成 `hf-mirror.com`）：

```bash
curl -L -o data/voc_parquet/train-00000-of-00001.parquet \
  https://huggingface.co/datasets/nateraw/pascal-voc-2012/resolve/main/data/train-00000-of-00001.parquet
curl -L -o data/voc_parquet/val-00000-of-00001.parquet \
  https://huggingface.co/datasets/nateraw/pascal-voc-2012/resolve/main/data/val-00000-of-00001.parquet
```

2. 转换为图像/掩码目录：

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

训练默认：`--arch unet_resnet34`（ImageNet 预训练 ResNet34 编码器 U-Net）、AdamW（lr=1e-4，weight_decay=1e-4）、余弦退火 20 epochs、batch=16、输入 256×256、AMP 混合精度；每个 epoch 后在验证集上计算 mIoU 并保存 `best.pth`。如需从零训练标准 U-Net，可传 `--arch unet`（注意：VOC 上从零训练容易退化为全背景预测）。Windows 下如多进程 DataLoader 报错可加 `--num-workers 0`。

## 预训练权重下载

不想训练也可以直接体验：最佳权重已上传到 [Releases v1.0](https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/tag/v1.0)。

| 文件 | 模型 | 验证集 mIoU | 放置路径 |
|---|---|---|---|
| `full_cedice_best.pth` | ResNet34-U-Net + CBAM + ASPP，CE+Dice | 0.6364 | `runs/full_cedice/best.pth` |
| `aspp_best.pth` | ResNet34-U-Net + ASPP，CE（最高） | 0.6434 | `runs/aspp/best.pth` |
| `baseline_best.pth` | ResNet34-U-Net 基线，CE | 0.6376 | `runs/baseline/best.pth` |
| `cbam_best.pth` | ResNet34-U-Net + CBAM，CE | 0.6325 | `runs/cbam/best.pth` |
| `full_ce_best.pth` | ResNet34-U-Net + CBAM + ASPP，CE | 0.6313 | `runs/full_ce/best.pth` |

```bash
mkdir -p runs/full_cedice
curl -L -o runs/full_cedice/best.pth \
  https://github.com/niyuzzhe1234/unet-semantic-segmentation/releases/download/v1.0/full_cedice_best.pth
python app.py --checkpoint runs/full_cedice/best.pth
```

## 项目目录结构

```
unet-seg/
├── app.py                  # Gradio 可视化演示
├── requirements.txt
├── README.md
├── LICENSE
├── src/
│   ├── dataset.py          # VOC 数据集、增强、调色板/配色
│   ├── losses.py           # 交叉熵 / Dice / CE+Dice
│   ├── metrics.py          # 混淆矩阵、Per-class IoU、mIoU
│   ├── models/
│   │   ├── unet.py         # 标准 U-Net（可开关 CBAM / ASPP）
│   │   ├── unet_resnet.py  # ResNet34 编码器改进 U-Net
│   │   ├── cbam.py         # CBAM 注意力模块
│   │   └── aspp.py         # ASPP 多尺度上下文模块
│   ├── train.py            # 训练脚本
│   ├── evaluate.py         # 评估与 checkpoint 加载
│   └── extract_voc.py      # parquet -> images/masks
├── scripts/
│   ├── run_experiments.ps1 # 一键跑 5 组消融实验
│   ├── evaluate_all.ps1    # 评估全部权重并导出 JSON
│   ├── make_figures.py     # 实验结果图、对比图、架构图
│   └── export_pdf.ps1      # Word 导出 PDF
├── report/                 # 课程实验报告（Word / PDF）与生成脚本
├── results/                # 评估 JSON、图表、可视化结果
└── runs/                   # 训练日志与权重（不提交）
```

## 实验结果

PASCAL VOC 2012 验证集（1449 张），训练 20 epochs、输入 256×256、batch 16、AdamW lr=1e-4，
编码器为 ImageNet 预训练 ResNet34（best checkpoint 的评估结果，见 `results/eval/*.json`）：

| 配置 | 编码器 | CBAM | ASPP | 损失 | mIoU | mIoU(不含背景) | 像素准确率 |
|---|---|---|---|---|---|---|---|
| Baseline U-Net | ResNet34 | 否 | 否 | CE | 0.6376 | 0.6236 | 0.9140 |
| +CBAM | ResNet34 | 是 | 否 | CE | 0.6325 | 0.6182 | 0.9137 |
| +ASPP | ResNet34 | 否 | 是 | CE | **0.6434** | **0.6296** | **0.9149** |
| +CBAM+ASPP | ResNet34 | 是 | 是 | CE | 0.6313 | 0.6169 | 0.9113 |
| +CBAM+ASPP+CE+Dice | ResNet34 | 是 | 是 | CE+Dice | 0.6364 | 0.6225 | 0.9111 |

结论：在 20 epoch、单一种子的训练预算下各配置差异在 ±0.01 以内，ASPP 取得最高 mIoU；
CBAM 与 CE+Dice 未带来稳定提升，说明改进模块的收益受训练预算与数据规模影响，后续可通过更长训练与多种子实验验证。

> 备注：从零训练标准 U-Net 时，由于 VOC 类别不平衡（背景约 70%），模型会退化为几乎全部预测背景（mIoU≈0.035）。
> 因此本项目的最终配置统一使用 ImageNet 预训练 ResNet34 编码器。`src/models/unet.py` 仍保留标准 U-Net 实现供对照。

## 结果图表

| 文件 | 说明 |
|---|---|
| `results/figures/architecture.png` | 改进 U-Net 总体架构图 |
| `results/figures/training_curves.png` | 5 组配置训练曲线（mIoU / loss） |
| `results/figures/miou_comparison.png` | mIoU 对比柱状图 |
| `results/figures/per_class_iou.png` | 完整模型逐类 IoU |
| `results/figures/confusion_matrix.png` | 完整模型归一化混淆矩阵 |
| `results/figures/class_distribution.png` | VOC 训练集类别像素分布 |
| `results/figures/qualitative.png` | 基线 vs 完整模型定性分割对比 |

### 结果样例展示

![定性分割对比](results/figures/qualitative.png)

![mIoU 对比](results/figures/miou_comparison.png)

![训练曲线](results/figures/training_curves.png)

## 实验报告

- Word：`report/基于改进U-Net的多类别语义分割系统_实验报告.docx`
- PDF：`report/基于改进U-Net的多类别语义分割系统_实验报告.pdf`
- 报告按课程模板撰写，含第八章“大模型使用情况说明”与附录核心代码。

## 大模型使用说明

见课程报告第八章（如实记录使用的大模型工具、环节、占比与问题总结）。

## 参考文献

- Ronneberger et al., U-Net: Convolutional Networks for Biomedical Image Segmentation, MICCAI 2015.
- Woo et al., CBAM: Convolutional Block Attention Module, ECCV 2018.
- Chen et al., DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs, TPAMI 2018.

## 许可

MIT License
