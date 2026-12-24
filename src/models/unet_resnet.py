"""U-Net with a pretrained ResNet34 encoder, optional CBAM and ASPP.

The ResNet34 encoder provides transfer learning from ImageNet, which keeps
training stable on PASCAL VOC (a from-scratch U-Net tends to collapse to the
background class under strong class imbalance).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from .aspp import ASPP
from .cbam import CBAM


class DecoderBlock(nn.Module):
    """Upsample -> concat skip -> two 3x3 convs -> optional CBAM."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int,
                 use_cbam: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels,
                               kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.cbam = CBAM(out_channels) if use_cbam else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return self.cbam(x)


class UNetResNet(nn.Module):
    """U-Net with ResNet34 encoder.

    Encoder stages (for 224x224 input):
        stem /2 (64) -> layer1 /4 (64) -> layer2 /8 (128)
        -> layer3 /16 (256) -> layer4 /32 (512)
    Bottleneck: optional ASPP. Decoder fuses layer3, layer2, layer1 and the
    stem skip, then predicts at /4 and bilinearly upsamples to the input size.
    """

    def __init__(self, num_classes: int = 21, use_cbam: bool = False,
                 use_aspp: bool = False, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.aspp = ASPP(512, 256) if use_aspp else nn.Identity()
        bottleneck_ch = 256 if use_aspp else 512
        self.dec1 = DecoderBlock(bottleneck_ch, 256, 256, use_cbam)
        self.dec2 = DecoderBlock(256, 128, 128, use_cbam)
        self.dec3 = DecoderBlock(128, 64, 64, use_cbam)
        self.dec4 = DecoderBlock(64, 64, 64, use_cbam)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

        nn.init.kaiming_normal_(self.head.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        s = self.stem(x)                 # /2, 64
        p = self.maxpool(s)              # /4
        c1 = self.layer1(p)              # /4, 64
        c2 = self.layer2(c1)             # /8, 128
        c3 = self.layer3(c2)             # /16, 256
        c4 = self.layer4(c3)             # /32, 512

        b = self.aspp(c4)
        d1 = self.dec1(b, c3)
        d2 = self.dec2(d1, c2)
        d3 = self.dec3(d2, c1)
        d4 = self.dec4(d3, s)
        logits = self.head(d4)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
