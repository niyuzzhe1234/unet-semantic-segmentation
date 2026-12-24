"""Loss functions for semantic segmentation: cross-entropy and Dice."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss over all classes (ignores ignore_index pixels)."""

    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        valid = targets != self.ignore_index
        targets_safe = targets.clone()
        targets_safe[~valid] = 0

        one_hot = F.one_hot(targets_safe, self.num_classes).permute(0, 3, 1, 2).float()
        mask = valid.unsqueeze(1).float()
        one_hot = one_hot * mask
        probs = probs * mask

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        union = probs.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        # classes absent from both prediction and target get dice=1, contributing 0 loss
        return 1.0 - dice.mean()


class CEDiceLoss(nn.Module):
    """Combined Cross-Entropy and Dice loss.

    L = ce_weight * CE + dice_weight * Dice
    """

    def __init__(self, num_classes: int, ignore_index: int = 255,
                 ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes, ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, targets)
        dice = self.dice(logits, targets)
        return self.ce_weight * ce + self.dice_weight * dice


def build_criterion(name: str, num_classes: int, ignore_index: int = 255):
    if name == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    if name == "ce_dice":
        return CEDiceLoss(num_classes, ignore_index)
    raise ValueError(f"Unknown loss: {name}")
