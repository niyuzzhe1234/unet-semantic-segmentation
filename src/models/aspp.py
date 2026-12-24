"""ASPP (Atrous Spatial Pyramid Pooling) module for multi-scale context."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling.

    Branches: 1x1 conv, 3x3 atrous convs with dilations, and a global
    average pooling branch, followed by channel concatenation and a 1x1
    projection.

    Reference: Chen et al., "DeepLab: Semantic Image Segmentation with
    Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs".
    """

    def __init__(self, in_channels: int, out_channels: int = 256,
                 dilations=(6, 12, 18), dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList()
        # 1x1 branch
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ))
        # 3x3 atrous branches
        for dilation in dilations:
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3,
                          padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))
        # global pooling branch
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        num_branches = len(dilations) + 2
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * num_branches, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [branch(x) for branch in self.branches]
        global_feat = self.global_branch(x)
        global_feat = F.interpolate(global_feat, size=(h, w), mode="bilinear",
                                    align_corners=False)
        feats.append(global_feat)
        out = self.project(torch.cat(feats, dim=1))
        return out
