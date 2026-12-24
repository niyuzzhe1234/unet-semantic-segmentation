"""U-Net with optional CBAM attention and ASPP multi-scale context."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cbam import CBAM
from .aspp import ASPP


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2, optionally followed by CBAM."""

    def __init__(self, in_channels: int, out_channels: int, use_cbam: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.att = CBAM(out_channels) if use_cbam else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(self.conv(x))


class Down(nn.Module):
    """Max-pool 2x followed by DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, use_cbam: bool = False):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels, use_cbam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsample 2x, concatenate skip connection, then DoubleConv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int,
                 use_cbam: bool = False):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels, use_cbam)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """U-Net segmentation network with optional CBAM and ASPP.

    Args:
        num_classes: number of output classes (21 for PASCAL VOC incl. background).
        base_channels: channels of the first encoder stage (64 by default).
        use_cbam: apply CBAM after every double-conv block.
        use_aspp: apply ASPP at the bottleneck.
    """

    def __init__(self, num_classes: int = 21, base_channels: int = 64,
                 use_cbam: bool = False, use_aspp: bool = False):
        super().__init__()
        c = base_channels
        self.use_cbam = use_cbam
        self.use_aspp = use_aspp

        self.inc = DoubleConv(3, c, use_cbam)
        self.down1 = Down(c, c * 2, use_cbam)
        self.down2 = Down(c * 2, c * 4, use_cbam)
        self.down3 = Down(c * 4, c * 8, use_cbam)
        self.down4 = Down(c * 8, c * 16, use_cbam)

        self.aspp = ASPP(c * 16, c * 16) if use_aspp else nn.Identity()

        self.up1 = Up(c * 16, c * 8, c * 8, use_cbam)
        self.up2 = Up(c * 8, c * 4, c * 4, use_cbam)
        self.up3 = Up(c * 4, c * 2, c * 2, use_cbam)
        self.up4 = Up(c * 2, c, c, use_cbam)
        self.head = nn.Conv2d(c, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)            # H/1
        x2 = self.down1(x1)         # H/2
        x3 = self.down2(x2)         # H/4
        x4 = self.down3(x3)         # H/8
        x5 = self.down4(x4)         # H/16
        x5 = self.aspp(x5)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.head(x)
