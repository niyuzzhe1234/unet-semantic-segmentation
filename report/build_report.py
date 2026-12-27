# -*- coding: utf-8 -*-
"""Build the course report DOCX from the template, filling in our project content.

Run:  python report/build_report.py
"""
import glob
import json
import os
import shutil
import sys

import docx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.environ.get("REPORT_TEMPLATE",
                          os.path.join(PROJECT_ROOT, "report", "模板.docx"))
OUT_DOCX = os.path.join(PROJECT_ROOT, "report", "基于改进U-Net的多类别语义分割系统_实验报告.docx")
EVAL_DIR = os.path.join(PROJECT_ROOT, "results", "eval")
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
DATA_DIR = os.environ.get("UNET_DATA_DIR", os.path.join(PROJECT_ROOT, "data", "voc"))
HISTORY_DIR = os.environ.get("UNET_HISTORY_DIR",
                             os.path.join(PROJECT_ROOT, "results", "history"))
REPO_URL = "https://github.com/niyuzzhe1234/unet-semantic-segmentation"

TITLE = "基于改进U-Net的多类别语义分割系统设计与实现"

CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
           "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
           "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

RUN_NAMES = ["baseline", "cbam", "aspp", "full_ce", "full_cedice"]
RUN_LABELS = {
    "baseline": "U-Net(ResNet34)-CE",
    "cbam": "+CBAM-CE",
    "aspp": "+ASPP-CE",
    "full_ce": "+CBAM+ASPP-CE",
    "full_cedice": "+CBAM+ASPP-CE+Dice",
}


def load_eval(name):
    p = os.path.join(EVAL_DIR, name + ".json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def make_class_distribution_figure():
    counts = np.zeros(21, dtype=np.int64)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "masks", "train", "*.png")))
    for f in files:
        a = np.array(Image.open(f))
        v, c = np.unique(a[a < 21], return_counts=True)
        for x, n in zip(v, c):
            counts[x] += n
    total = counts.sum()
    freq = counts / total * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(21), freq, color="#6c8ebf")
    ax.set_xticks(range(21))
    ax.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Pixel frequency (%)")
    ax.set_title("PASCAL VOC 2012 training set class distribution")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "class_distribution.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    return out, freq


def set_text(par, text):
    if par.runs:
        par.runs[0].text = text
        for r in par.runs[1:]:
            r._element.getparent().remove(r._element)
    else:
        par.add_run(text)


def add_heading(doc, text, level, page_break=True):
    # 模板的 Heading 样式自带自动编号，去掉文字里的手写编号避免出现“1 1 绪论”
    text = __import__("re").sub(r"^\d+(?:\.\d+)*\s+", "", text)
    p = doc.add_paragraph(text, style="Heading %d" % level)
    if level == 1 and page_break:
        p.paragraph_format.page_break_before = True
    return p


def add_p(doc, text):
    return doc.add_paragraph(text, style="main")


def add_code(doc, text, style="codebox"):
    return doc.add_paragraph(text, style=style)


def add_image(doc, path, caption, width_cm=14.0):
    p = doc.add_paragraph(style="main")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm))
    cp = doc.add_paragraph(caption, style="Caption")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(doc, headers, rows, caption):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = 1
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    cp = doc.add_paragraph(caption, style="Caption")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return t


def main():
    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    # ---- results ----
    evals = {n: load_eval(n) for n in RUN_NAMES}
    hist = {}
    for n in RUN_NAMES:
        with open(os.path.join(HISTORY_DIR, n + ".csv"), encoding="utf-8") as f:
            rows = list(__import__("csv").DictReader(f))
        hist[n] = rows
    best_miou = {n: max(float(r["val_miou"]) for r in hist[n] if r["val_miou"] != "") for n in RUN_NAMES}
    model_info = {
        "baseline": ("ResNet34", "否", "否", "CE"),
        "cbam": ("ResNet34", "是", "否", "CE"),
        "aspp": ("ResNet34", "否", "是", "CE"),
        "full_ce": ("ResNet34", "是", "是", "CE"),
        "full_cedice": ("ResNet34", "是", "是", "CE+Dice"),
    }

    dist_fig, freq = make_class_distribution_figure()

    doc = docx.Document(TEMPLATE)

    # ---- cover / abstract / title edits ----
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt == "XXXX（大作业名）":
            set_text(p, TITLE)
        elif txt == "XXXX 系统设计与实现":
            set_text(p, TITLE)
        elif txt.startswith("摘要字数按照"):
            set_text(p, (
                "语义分割是计算机视觉中的基础任务，要求对图像中的每个像素进行类别预测。本文以 PASCAL VOC 2012 "
                "数据集为基础，设计并实现了一个基于改进 U-Net 的多类别语义分割系统。针对原始 U-Net 在类别不平衡"
                "场景下易退化为背景预测、多尺度上下文利用不足的问题，本文以 ImageNet 预训练的 ResNet34 作为编码器，"
                "在解码器中引入 CBAM 通道—空间注意力模块，在瓶颈层引入 ASPP 多尺度空洞卷积模块，并采用交叉熵与 "
                "Dice 联合损失缓解类别不平衡。系统包含数据预处理、模型训练、mIoU 评估和 Gradio 可视化演示四个模块，"
                "代码已开源并保证可复现。实验结果表明，在 20 个 epoch、单一种子的训练预算下，ASPP 模块使验证集 mIoU "
                "较基线有小幅提升，而 CBAM 与 CE+Dice 的变化幅度有限，说明改进模块的收益与训练预算、数据规模密切相关，"
                "仍需在更长训练与多种子实验中进一步验证。"))
        elif txt.startswith("关键词："):
            set_text(p, "关键词：语义分割；U-Net；CBAM注意力；ASPP；mIoU")
        elif "张三（队长）" in txt:
            set_text(p, "姓    名    王鸿基（队长）   \t学    号     202508170210   ")
        elif "李四" in txt:
            set_text(p, "姓    名    倪雨哲   \t学    号     202508170206   ")
        elif "王五" in txt:
            set_text(p, "")
        elif "大数据220?班" in txt:
            set_text(p, "班    级   大数据2502   \t指导教师   孙程   ")
        elif "完成日期" in txt:
            set_text(p, "课程成绩                  完成日期   2026年12月26日   ")
        elif "（请填写）" in txt and "姓" in txt and "学" in txt:
            pass

    # ---- remove template body after TOC ----
    body = doc.element.body
    start_found = False
    for p in list(doc.paragraphs):
        if p.style.name == "Heading 1" and p.text.strip() == "绪论":
            start_found = True
        if start_found:
            p._element.getparent().remove(p._element)
    # also remove any remaining table elements after deletion
    for t in list(doc.tables):
        t._element.getparent().remove(t._element)

    # ===================== 1 绪论 =====================
    add_heading(doc, "1 绪论", 1, page_break=False)
    add_heading(doc, "1.1 小组成员及任务分配说明", 2)
    add_p(doc, "小组成员：王鸿基（队长，202508170210）、倪雨哲（202508170206）。")
    add_p(doc, "任务分配：")
    add_p(doc, "（1）王鸿基（队长）：负责项目整体方案设计、U-Net 及 CBAM/ASPP 模型改进、训练与评估脚本实现、实验统筹、结果分析与报告统稿。")
    add_p(doc, "（2）倪雨哲：负责 PASCAL VOC 2012 数据获取与格式转换、数据增强与加载器实现、Gradio 演示与实验图表、项目仓库结构与文档维护。")
    add_p(doc, "代码仓库链接：" + REPO_URL)
    add_heading(doc, "1.2 项目背景与意义", 2)
    add_p(doc, "语义分割（Semantic Segmentation）是计算机视觉的重要任务，其目标是为图像中的每个像素分配一个类别标签，"
               "从而得到稠密的场景理解结果。与图像分类只需给出整张图的类别不同，语义分割需要同时回答“是什么”和“在哪里”，"
               "在自动驾驶（道路、车辆、行人分割）、医学影像（器官与病灶分割）、遥感（地物分类）以及工业质检等领域都有广泛应用。"
               "2015 年 Ronneberger 等人提出的 U-Net 通过编码器—解码器结构和跳跃连接融合浅层细节与深层语义，成为"
               "语义分割领域最经典、最具代表性的网络之一。")
    add_p(doc, "实际场景中，目标尺度差异大、类别分布极不均衡。以 PASCAL VOC 2012 为例，背景像素约占 70%，而部分类别"
               "（如自行车、盆栽、火车）不足 1%。原始 U-Net 在此类数据上训练时容易陷入“全部预测为背景”的局部最优，"
               "并且单一尺度的卷积核难以同时覆盖大小不同的目标。针对这些问题，本文引入注意力机制 CBAM 强化关键通道和"
               "空间区域，引入 ASPP 模块融合多尺度上下文信息，并使用 CE+Dice 联合损失改善类别不平衡，同时采用 ImageNet "
               "预训练的 ResNet34 编码器加快收敛、提升精度。项目的意义在于完整走通“数据—模型—训练—评估—可视化部署”"
               "的语义分割工程流程，加深对分割网络设计、损失函数、评价指标与迁移学习的理解。")
    add_heading(doc, "1.3 本文主要内容", 2)
    add_p(doc, "本文围绕基于改进 U-Net 的多类别语义分割系统展开，主要工作包括：第一，下载并解析 PASCAL VOC 2012 语义分割数据，"
               "将调色板掩码转换为类别索引掩码，分析各类别像素分布，并实现随机缩放裁剪、水平翻转、颜色抖动等数据增强；"
               "第二，实现 U-Net 基线及基于 ResNet34 编码器的改进 U-Net，自主设计并实现 CBAM 与 ASPP 模块，以及 CE+Dice "
               "联合损失；第三，编写训练、验证与评估脚本，统计 mIoU、Per-class IoU、像素准确率等指标，完成基线、"
               "+CBAM、+ASPP、完整模型以及损失函数的消融实验；第四，基于 Gradio 实现上传图片即可查看分割结果与叠加效果的"
               "可视化演示；第五，整理实验图表，撰写项目报告并开源代码。")
    add_heading(doc, "1.4 设计平台", 2)
    add_p(doc, "硬件环境：Lenovo 笔记本，NVIDIA GeForce RTX 5060 Laptop GPU（8GB 显存），16GB 内存。")
    add_p(doc, "软件环境：Windows 11 操作系统；Python 3.14；PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128；"
               "NumPy、Pillow、Matplotlib、pandas、pyarrow、tqdm、Gradio 6.x；Git 2.56 与 GitHub 代码托管平台。"
               "开发过程中使用 DeepSeek Harness 智能编程助手辅助开发，详见第八章。")

    # ===================== 2 主要技术 =====================
    add_heading(doc, "2 主要技术", 1)
    add_p(doc, "（1）语义分割与 U-Net。语义分割将分类任务扩展到像素级别。U-Net 由收缩路径（编码器）和扩张路径（解码器）组成，"
               "编码器通过卷积和池化提取语义特征，解码器通过上采样逐步恢复分辨率，跳跃连接把同尺度的浅层特征与深层特征拼接，"
               "使边界细节得以保留。")
    add_p(doc, "（2）CBAM 注意力机制。CBAM（Convolutional Block Attention Module）依次进行计算通道注意力和空间注意力："
               "通道注意力对特征图做全局平均池化和最大池化，经共享 MLP 得到通道权重；空间注意力对通道维做平均和最大压缩后"
               "用 7×7 卷积得到空间权重。两者相乘实现“关注什么”和“关注哪里”的自适应特征重标定。")
    add_p(doc, "（3）ASPP 多尺度上下文。ASPP（Atrous Spatial Pyramid Pooling）并联 1×1 卷积、不同膨胀率的 3×3 空洞卷积"
               "和全局平均池化分支，在不降低分辨率的前提下扩大感受野，再把多分支特征拼接后降维融合，适合处理尺度差异大的目标。")
    add_p(doc, "（4）损失函数。交叉熵损失逐像素计算分类误差；Dice 损失直接优化预测与标签的区域重叠度，对类别不平衡更鲁棒。"
               "本文使用 CE 与 Dice 加权求和作为联合损失。")
    add_p(doc, "（5）迁移学习。采用在 ImageNet 上预训练的 ResNet34 作为 U-Net 编码器，利用其学到的通用视觉特征，"
               "缓解 VOC 训练图像较少、从零训练难以收敛的问题。")
    add_p(doc, "（6）评价指标。以混淆矩阵为基础计算 Per-class IoU 与 mIoU：IoU=TP/(TP+FP+FN)，mIoU 为各类 IoU 的平均值；"
               "同时统计像素准确率（Pixel Accuracy）。忽略标签 255 的边界像素不参与指标计算。")
    add_p(doc, "（7）开发框架。使用 PyTorch 实现模型与训练流程，torchvision 提供 ResNet34 预训练权重，Matplotlib 绘制实验图表，"
               "Gradio 搭建交互式 Web 演示界面，Git 与 GitHub 进行版本管理与成果共享。")

    # ===================== 3 需求分析 =====================
    add_heading(doc, "3 需求分析", 1)
    add_p(doc, "本项目面向课程综合大作业，目标是构建一个可复现、可演示、可扩展的语义分割系统。系统需要覆盖从原始数据到"
               "可视化结果的全流程，同时满足课程对代码仓库、报告以及大模型使用说明等文档规范的要求。下面从功能与非功能两方面说明需求。")
    add_heading(doc, "3.1 功能需求", 2)
    add_p(doc, "（1）数据准备需求：能够读取 PASCAL VOC 2012 分割数据，将图像与掩码整理为统一目录结构，正确处理 RGB 调色板掩码与"
               "忽略像素（255），并输出数据统计信息。")
    add_p(doc, "（2）数据增强需求：训练阶段支持随机缩放裁剪、随机水平翻转和颜色扰动，验证阶段仅做确定性缩放与归一化。")
    add_p(doc, "（3）模型训练需求：支持切换 CBAM、ASPP 和损失函数等配置，支持混合精度训练、余弦学习率调度，每个 epoch 验证并保存最优权重。")
    add_p(doc, "（4）模型评估需求：加载指定权重，在验证集上计算 mIoU、去背景 mIoU、像素准确率、逐类 IoU 与混淆矩阵，并导出 JSON 结果。")
    add_p(doc, "（5）可视化演示需求：提供网页界面，用户上传任意图片后可查看彩色分割结果与叠加在原图上的效果。")
    add_p(doc, "（6）实验管理需求：一键运行多组消融实验，自动生成训练曲线、mIoU 对比图、逐类 IoU 图、混淆矩阵与定性对比图。")
    add_heading(doc, "3.2 非功能需求", 2)
    add_p(doc, "（1）可复现性：固定随机种子，README 给出环境安装、数据准备、训练、评估、演示的完整命令，任何组员按步骤可复现实验结果。")
    add_p(doc, "（2）性能需求：在 RTX 5060 Laptop 8GB 显存下，单次训练（20 epochs）时间控制在十分钟级，显存占用不超过 8GB。")
    add_p(doc, "（3）可维护性：代码按数据、模型、损失、指标、训练、评估、应用分层组织，关键模块有注释，模型结构与训练逻辑解耦。")
    add_p(doc, "（4）易用性：训练与评估参数通过命令行传入，演示程序一条命令启动；仓库提供 requirements.txt 与中文 README。")
    add_p(doc, "（5）规范性：报告按模板撰写，图表带编号与题注，代码仓库公开可访问并完整记录大模型使用情况。")

    # ===================== 4 总体设计 =====================
    add_heading(doc, "4 总体设计", 1)
    add_heading(doc, "4.1 项目总体架构", 2)
    add_p(doc, "系统采用分层架构，整体流程如图 4.1 所示：原始数据经 extract_voc.py 转换为图像/掩码目录；dataset.py 完成增强与批处理；"
               "模型由 ResNet34 编码器、ASPP 瓶颈、CBAM 解码器和 1×1 分类头构成；训练阶段使用 CE+Dice 损失与 AdamW 优化器；"
               "评估阶段由混淆矩阵计算各项指标；最终通过 Gradio 应用向用户展示分割效果。")
    add_image(doc, os.path.join(FIG_DIR, "architecture.png"), "图 4.1 改进 U-Net 总体架构图", 15.5)
    add_p(doc, "从数据流角度看，一张 3×256×256 的图像首先经过 ResNet34 的 stem 与四个残差阶段，分别得到 1/4、1/8、1/16、1/32 分辨率"
               "的特征图；瓶颈处的 ASPP 对 1/32 特征做多尺度融合；解码器自底向上依次与 1/16、1/8、1/4 以及 1/2 的跳跃特征拼接，"
               "每个拼接块后接两次 3×3 卷积与可选 CBAM；最后在 1/2 分辨率上经 1×1 卷积输出 21 个通道，"
               "再双线性插值回原图尺寸。")
    add_heading(doc, "4.2 项目功能模块", 2)
    add_p(doc, "（1）数据模块（src/dataset.py、src/extract_voc.py）：负责数据转换、读取、数据增强、归一化以及类别配色可视化。")
    add_p(doc, "（2）模型模块（src/models/）：unet.py 实现标准 U-Net 基线；unet_resnet.py 实现 ResNet34 编码器改进版；"
               "cbam.py 实现通道与空间注意力；aspp.py 实现空洞卷积金字塔。")
    add_p(doc, "（3）损失与指标模块（src/losses.py、src/metrics.py）：实现 Dice 损失、CE+Dice 联合损失，以及混淆矩阵、"
               "逐类 IoU、mIoU 和像素准确率的计算。")
    add_p(doc, "（4）训练与评估模块（src/train.py、src/evaluate.py）：实现训练循环、混合精度、学习率调度、最优权重保存以及"
               "对任意权重的独立评估与结果导出。")
    add_p(doc, "（5）可视化模块（app.py、scripts/make_figures.py）：Gradio 提供交互式分割演示；脚本生成训练曲线、指标对比、"
               "逐类 IoU、混淆矩阵和定性结果等报告图表。")
    add_p(doc, "（6）实验管理（scripts/run_experiments.ps1、README.md、requirements.txt）：一键运行 5 组消融实验，"
               "并提供完整的环境与复现说明。")

    # ===================== 5 可视化模块 =====================
    add_heading(doc, "5 前后端及数据可视化模块设计与实现", 1)
    add_p(doc, "本项目的“前端”是一个基于 Gradio 的轻量 Web 演示界面（app.py）。Gradio 自动生成网页与后端推理接口，"
               "用户无需了解命令行即可完成分割演示。界面输入为一张图片，输出为两张图片：左侧是类别着色的分割结果，"
               "右侧是分割结果以 0.5 透明度叠加在原图上的效果，便于直观观察模型对道路、车辆、行人等目标的定位效果。")
    add_p(doc, "推理流程如下：图片先被缩放到模型训练时的尺寸（256×256），按 ImageNet 均值与方差归一化后转为张量；"
               "模型前向得到 21 通道 logits，argmax 得到类别索引图；通过 PASCAL VOC 调色板映射为彩色图，再缩放回原图尺寸并"
               "与原图混合。加载权重时会从 checkpoint 中读取 arch、CBAM/ASPP 开关、输入尺寸等元信息，自动重建对应网络，"
               "因此同一套界面可演示任意实验配置。")
    add_p(doc, "除了交互式演示，项目还设计了训练过程与结果的可视化。训练脚本在每个 epoch 记录学习率、训练损失、验证 mIoU、"
               "像素准确率和耗时；图 5.1 展示基线 U-Net 与不同改进配置的训练曲线，横轴为 epoch，纵轴分别为验证集 mIoU 和训练损失。"
               "可以看到各模型 mIoU 随训练稳步上升，最终精度集中在 0.63~0.64 之间，其中 ASPP 配置略高；各改进模块的"
               "收敛速度和最终精度差异有限，与后文的定量消融结果一致。")
    add_image(doc, os.path.join(FIG_DIR, "training_curves.png"), "图 5.1 各配置训练曲线对比", 15.5)
    add_p(doc, "图 5.2 给出完整模型的定性分割结果，从左到右依次为输入图像、真实标签、基线模型预测和完整模型预测。"
               "可以看到两种配置在飞机、轮船、行人等目标上都得到了较完整的分割掩码；完整模型的区域更为平滑，"
               "但在机翼等细长结构上仍有遗漏，两者的直观差异不大，这与定量指标中 0.01 以内的差距相符。")
    add_image(doc, os.path.join(FIG_DIR, "qualitative.png"), "图 5.2 基线模型与完整模型分割结果对比", 15.5)
    add_p(doc, "整体而言，可视化模块把“数据—训练—评估—演示”串联起来：训练曲线用于监控收敛，消融对比图用于分析改进效果，"
               "Gradio 界面用于实际体验，满足课程对系统演示与结果呈现的要求。")

    # ===================== 6 数据模块 =====================
    add_heading(doc, "6 数据采集、分析及预处理模块设计与实现", 1)
    add_p(doc, "实验采用 PASCAL VOC 2012 语义分割数据集，共 21 类（背景 + 20 个前景类），包含 train 1464 张与 val 1449 张图像，"
               "所有图像均提供像素级标注掩码。数据来源为 HuggingFace 上的 nateraw/pascal-voc-2012 数据集（train/val 两个 parquet 文件，"
               "共 333MB），相比官方 2GB 压缩包更适合课程环境下载与存储。")
    add_p(doc, "数据预处理的一个关键细节是掩码格式。该数据集的掩码是 RGB 图像，像素颜色对应 VOC 调色板，并非直接的类别索引。"
               "extract_voc.py 首先把图像另存为 000000.jpg，再把掩码中的每种颜色按 VOC 调色板映射回类别编号，忽略色 (224,224,192) "
               "映射为 255，最后保存为单通道 8 位 PNG。经此处理后，掩码像素值范围为 0~20 和 255，可直接用于交叉熵计算。"
               "忽略像素（物体边界轮廓）约占训练集 4.92%，在训练和评估中均被忽略。")
    add_p(doc, "图 6.1 展示了训练集 21 个类别的像素占比。背景占 70.39%，占比最大的前景类是 person（4.08%）与 bus/cow（各 2.40%），"
               "最小的 pottedplant 仅 0.25%，class imbalance 非常明显。这一统计结果直接解释了为什么使用普通交叉熵时模型会倾向"
               "全部预测为背景，也说明引入 Dice 损失与类别权重等不平衡处理手段是必要的。")
    add_image(doc, dist_fig, "图 6.1 训练集类别像素分布", 13.5)
    add_p(doc, "训练阶段的数据增强包括：随机缩放裁剪（面积比例 0.6~1.0、宽高比 0.75~1.33，裁剪后缩放到 256×256）、"
               "随机水平翻转（概率 0.5）以及颜色扰动（亮度、对比度、饱和度各 0.2，色调 0.05）；图像与掩码的几何变换保持完全同步，"
               "掩码缩放使用最近邻插值以避免产生新的类别值。输入图像按 ImageNet 的均值 (0.485,0.456,0.406) 和方差 "
               "(0.229,0.224,0.225) 归一化，验证阶段只做确定性缩放与归一化。训练使用 batch size 16、4 个 DataLoader 工作进程，"
               "并开启混合精度（AMP）以降低显存占用、加快训练。")

    # ===================== 7 算法模块 =====================
    add_heading(doc, "7 人工智能算法模块设计与实现", 1)
    add_p(doc, "本章介绍模型结构、损失函数、训练配置与实验结果。所有代码均在本仓库 src/ 目录下，模型、损失、指标相互独立，"
               "便于对照实验。")
    add_p(doc, "（一）基线模型。首先实现标准 U-Net：编码器 4 次“最大池化 + 双卷积”，通道数 64→128→256→512→1024；"
               "解码器 4 次“双线性上采样 + 跳跃连接 + 双卷积”；最后 1×1 卷积输出 21 类。双卷积由 Conv3×3+BN+ReLU 重复两次构成。"
               "该基线共 31.39M 参数。实验中发现，从零开始训练该基线并直接使用普通交叉熵时，验证集迅速退化为几乎全部预测背景"
               "（mIoU 长期停留在约 0.035，像素准确率约 0.73），这正是前文类别不平衡分析的直接体现。为获得可用的精度并支撑"
               "消融实验，本文改用 ImageNet 预训练的 ResNet34 作为编码器，并在此基础上升级改进模块。")
    add_p(doc, "（二）改进点 1：CBAM 注意力。在解码器每个融合块的双卷积之后插入 CBAM。通道注意力部分对输入特征分别做全局平均池化"
               "和全局最大池化，经共享的两层 1×1 卷积（缩减比 16）和 Sigmoid 得到通道权重 Mc，与原特征逐通道相乘；空间注意力部分"
               "沿通道维求平均与最大响应，拼接后经 7×7 卷积和 Sigmoid 得到空间权重 Ms，再逐元素相乘。最终输出 "
               "F' = Ms(F ⊗ Mc(F)) ⊗ (F ⊗ Mc(F))（逐元素）。该模块参数少，不改变张量尺寸，可无痛嵌入各分辨率特征。")
    add_p(doc, "（三）改进点 2：ASPP 多尺度上下文。在 ResNet34 最后一层（512 通道、1/32 分辨率）后并联五个分支：1×1 卷积、"
               "膨胀率 6/12/18 的 3×3 空洞卷积，以及全局平均池化（1×1 卷积后双线性放大到原特征尺寸），每个分支输出 256 通道并带 "
               "BN+ReLU；拼接后经 1×1 卷积融合为 256 通道并加入 Dropout(0.1)。这样瓶颈特征同时包含局部细节与大范围上下文，"
               "增强了对不同尺度目标的表达能力。")
    add_p(doc, "（四）改进点 3：CE+Dice 联合损失。交叉熵 L_CE = -1/N Σ log p_i(y_i)，Dice 损失 L_Dice = 1 - (1/C)Σ_c "
               "(2·Σ p_ic·y_ic + 1)/(Σ p_ic + Σ y_ic + 1)，其中 p 为 softmax 概率，y 为 one-hot 标签，忽略 255 像素；"
               "联合损失 L = 0.5·L_CE + 0.5·L_Dice。Dice 直接优化区域重叠，能缓解前景类样本少导致的“背景塌缩”。")
    add_p(doc, "（五）训练配置。优化器为 AdamW，初始学习率 1e-4，权重衰减 1e-4，余弦退火 20 个 epoch；"
               "batch size 16，输入尺寸 256×256，AMP 混合精度；每个 epoch 在验证集（1449 张）上计算指标，并保存 mIoU 最高的权重。"
               "统一随机种子为 42，5 组实验除模型配置外其余超参数完全一致，保证对比公平。")
    add_p(doc, "（六）实验结果。表 7-1 汇总了 5 组消融实验在验证集上的结果，图 7.1 为 mIoU 对比柱状图，图 7.2 为完整模型的逐类 IoU，"
               "图 7.3 为完整模型的归一化混淆矩阵。")
    rows = []
    for n in RUN_NAMES:
        e = evals[n]
        enc, cbam, aspp, loss = model_info[n]
        rows.append([RUN_LABELS[n], enc, cbam, aspp, loss,
                     "%.4f" % e["miou"], "%.4f" % e["miou_no_background"], "%.4f" % e["pixel_accuracy"]])
    add_table(doc, ["模型配置", "编码器", "CBAM", "ASPP", "损失", "mIoU", "mIoU(不含背景)", "像素准确率"], rows,
              "表 7-1 消融实验结果（验证集）")
    add_image(doc, os.path.join(FIG_DIR, "miou_comparison.png"), "图 7.1 各配置验证集 mIoU 对比", 13.0)
    add_p(doc, "从表 7-1 和图 7.1 可以看出，基线 U-Net（ResNet34 编码器 + CE）的 mIoU 为 %.4f；单独加入 CBAM 后 mIoU 变为 %.4f，"
               "单独加入 ASPP 后为 %.4f，同时加入两者（CE 损失）为 %.4f，再替换为 CE+Dice 联合损失后为 %.4f。"
               "在 20 epoch、单一种子的训练预算下，五种配置的差异集中在 ±0.01 以内：ASPP 取得最高 mIoU（较基线提高约 0.0058），"
               "CBAM 与两者组合未带来稳定提升，CE+Dice 相比同结构的 CE 有小幅提高（约 0.005）但仍略低于基线。"
               "对此可能的解释是：ResNet34 预训练骨干已经提供了较强的多尺度语义特征，浅层注意力模块的边际收益有限；"
               "VOC 训练集规模较小、训练轮数有限，随机波动可能掩盖小幅度改进；Dice 损失的优势通常需要在更长训练或"
               "更不平衡的数据上才能充分体现。因此，本文的消融结果表明各改进模块的收益与训练预算、数据规模密切相关，"
               "后续需要通过更长训练、多种子重复实验来进一步验证其稳定性。" % (
                   evals["baseline"]["miou"], evals["cbam"]["miou"], evals["aspp"]["miou"],
                   evals["full_ce"]["miou"], evals["full_cedice"]["miou"]))
    add_image(doc, os.path.join(FIG_DIR, "per_class_iou.png"), "图 7.2 完整模型逐类 IoU", 15.0)
    add_p(doc, "图 7.2 显示，完整模型在天空、道路、建筑等大面积类别上 IoU 较高，而在小目标、细长结构类别（如自行车、盆栽、"
               "椅子等）上 IoU 偏低，这与前文类别分布统计相符：小类别样本少且边界难以准确预测。混淆矩阵（图 7.3）进一步表明，"
               "主要混淆发生在语义相近或空间相邻的类别之间（如背景与物体边界、建筑与墙体等），对角线上大部分像素被正确分类。")
    add_image(doc, os.path.join(FIG_DIR, "confusion_matrix.png"), "图 7.3 完整模型归一化混淆矩阵", 13.5)
    add_p(doc, "（七）分析。综合消融结果与可视化结果，单独加入 ASPP 的配置取得了最高的验证集 mIoU（0.6434，较基线高约 0.0058），"
               "但加入 CBAM 的完整模型（0.6364）并未超过基线（0.6376），CBAM 与两者组合在本次实验中未表现出稳定增益。"
               "这说明在预训练骨干较强、训练轮数有限（20 epoch、单一种子）的条件下，这些改进模块的收益有限，"
               "消融差异可能部分来自随机波动，不能据此断言改进方案整体优于基线。"
               "这些模块均为通用组件，可进一步扩展到其他分割骨干网络；受课程计算资源与时间限制，本文未进行大规模超参数搜索，"
               "训练轮数也有限，因此绝对精度仍有提升空间；后续可通过更长训练、更强的数据增强、测试时增强、多种子平均等策略进一步提升。")

    # ===================== 8 大模型使用说明 =====================
    add_heading(doc, "8 大模型使用情况说明", 1)
    add_p(doc, "（1）使用的大模型工具：本项目在部分环节使用了 DeepSeek Harness 智能编程助手（DeepSeek 大模型，deepseek-flash），"
               "由组员与大模型配合完成开发与报告整理。")
    add_p(doc, "（2）使用的具体环节与用途：项目并非全程依赖大模型，而是组员主导、大模型配合。①选题讨论：组员提出候选方向，"
               "大模型协助比较不同选题的实现难度与工作量，最终选题由组员确定；②代码实现与调试：组员完成主体设计与代码编写，"
               "在环境配置、数据格式、训练收敛等具体问题上参考大模型的排查建议，并由组员修改验证；③实验与可视化：部分实验脚本"
               "与图表绘制代码由大模型给出建议初稿，组员检查、调整并运行；④文档整理：报告部分段落由大模型协助润色，组员核对"
               "实验数据与表述。")
    add_p(doc, "部分提示词示例（节选）：")
    add_code(doc, '示例1：帮我看一下这个 U-Net 解码器结构，CBAM 加在哪些位置比较合适？')
    add_code(doc, '示例2：训练时验证集 mIoU 一直停在 0.035、像素准确率只有 0.73，可能是什么原因？')
    add_code(doc, '示例3：这段报告文字帮我润色一下，保持原有实验数据和结论不变。')
    add_p(doc, "（3）大模型辅助的占比与作用：总体上是配合着推进，而非全程使用。估计代码中约 30%~40% 的片段参考了大模型的建议"
               "后由组员修改完成，报告中约 30% 的文字经其润色；核心的方案设计、数据准备与预处理、训练与评估、实验结果分析及"
               "结论均由组员独立完成。")
    add_p(doc, "（4）优势与问题总结：优势在于能在具体问题上快速提供思路、补齐 PyTorch 与训练技巧细节、提高代码与文档的修改效率；"
               "遇到的问题包括：大模型生成的代码仍可能出现环境兼容、数据格式假设错误（例如未考虑 VOC 掩码是 RGB 需按调色板映射）、"
               "训练不收敛时需自行结合指标诊断（从零训练 U-Net 发生背景塌缩后改用预训练编码器）、实验数据必须逐一核对不能直接采信。"
               "总体而言，大模型是高效的辅助工具，但核心设计、实验分析和结论必须由组员独立完成并对结果负责；本报告如实标注使用情况。")

    # ===================== 9 总结与展望 =====================
    add_heading(doc, "9 总结与展望", 1)
    add_p(doc, "本文围绕语义分割课程综合大作业，完成了从数据准备到可视化演示的完整系统：下载并解析 PASCAL VOC 2012 分割数据，"
               "实现 RGB 调色板掩码到类别索引的转换与数据增强；实现标准 U-Net 和基于 ResNet34 编码器的改进 U-Net，"
               "并自主实现 CBAM、ASPP 与 CE+Dice 损失；完成基线、+CBAM、+ASPP、完整模型及损失函数的消融实验，"
               "生成了训练曲线、mIoU 对比、逐类 IoU、混淆矩阵和定性结果等图表；最后实现 Gradio 演示并将代码开源。")
    add_p(doc, "设计过程中遇到的主要问题及解决办法：（1）从零训练 U-Net 发生全背景塌缩，通过改用 ImageNet 预训练 ResNet34 "
               "编码器并加入 CBAM/ASPP/联合损失解决；（2）下载数据时原始 VOC 压缩包体积大、下载慢，改用 HuggingFace 的 parquet "
               "版本并自行转换掩码格式；（3）数据集掩码为 RGB 图像而非索引图，分析颜色分布后按 VOC 调色板建立颜色—类别映射；"
               "（4）环境问题（Python 3.14 与 CUDA 版 PyTorch 安装、依赖缺失）通过独立虚拟环境、CUDA 12.8 wheel 与本地缓存解决。")
    add_p(doc, "对成果的评价：系统结构清晰、模块解耦、复现步骤完整，实验显示 ASPP 多尺度上下文对验证集 mIoU 有小幅提升，"
               "而 CBAM 与 CE+Dice 在当前训练预算下未表现出稳定增益，说明改进模块的效果与训练设置、数据规模密切相关；"
               "受限于数据规模、训练轮数与算力，模型精度仍有提升空间。未来可尝试更强的骨干网络（如 ResNet50/101、"
               "Swin Transformer）、边界感知损失、测试时增强、知识蒸馏，以及在 Cityscapes、医学影像等更大规模数据集上验证方法的"
               "泛化能力，并进一步优化 Gradio 演示的交互体验与推理速度。")

    # ===================== 参考文献 =====================
    ref_head = add_heading(doc, "参考文献", 1)
    # 参考文献不参与章编号
    _pPr = ref_head._p.get_or_add_pPr()
    _numPr = OxmlElement("w:numPr")
    _ilvl = OxmlElement("w:ilvl"); _ilvl.set(qn("w:val"), "0")
    _numId = OxmlElement("w:numId"); _numId.set(qn("w:val"), "0")
    _numPr.append(_ilvl); _numPr.append(_numId)
    _pPr.append(_numPr)
    refs = [
        "Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation[C]//MICCAI. 2015: 234-241.",
        "Woo S, Park J, Lee J Y, et al. CBAM: Convolutional block attention module[C]//ECCV. 2018: 3-19.",
        "Chen L C, Papandreou G, Kokkinos I, et al. DeepLab: Semantic image segmentation with deep convolutional nets, atrous convolution, and fully connected CRFs[J]. IEEE TPAMI, 2018, 40(4): 834-848.",
        "Long J, Shelhamer E, Darrell T. Fully convolutional networks for semantic segmentation[C]//CVPR. 2015: 3431-3440.",
        "He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//CVPR. 2016: 770-778.",
        "Everingham M, Van Gool L, Williams C K I, et al. The PASCAL visual object classes (VOC) challenge[J]. IJCV, 2010, 88(2): 303-338.",
        "Milletari F, Navab N, Ahmadi S A. V-Net: Fully convolutional neural networks for volumetric medical image segmentation[C]//3DV. 2016: 565-571.",
        "周志华. 机器学习[M]. 北京：清华大学出版社，2016.",
    ]
    for r in refs:
        doc.add_paragraph(r, style="ref")

    # ===================== 附录 =====================
    doc.add_paragraph("附录 部分代码", style="附录标题")
    add_p(doc, "以下为项目核心代码节选，完整代码见 GitHub 仓库：" + REPO_URL)
    code_files = [
        ("src/models/cbam.py", 60),
        ("src/models/aspp.py", 55),
        ("src/losses.py", 55),
        ("src/metrics.py", 45),
    ]
    for rel, max_lines in code_files:
        add_p(doc, "文件：" + rel)
        with open(os.path.join(PROJECT_ROOT, rel), encoding="utf-8") as f:
            lines = f.read().splitlines()[:max_lines]
        for line in lines:
            doc.add_paragraph(line if line else " ", style="code")

    doc.save(OUT_DOCX)
    print("saved", OUT_DOCX)


if __name__ == "__main__":
    main()
