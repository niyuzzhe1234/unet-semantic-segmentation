"""Metric utilities: confusion matrix, per-class IoU and mIoU."""
import torch


class ConfusionMatrix:
    """Accumulates a K x K confusion matrix on CPU."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """preds, targets: int tensors of shape (N, H, W)."""
        preds = preds.reshape(-1).cpu().long()
        targets = targets.reshape(-1).cpu().long()
        valid = targets != self.ignore_index
        preds = preds[valid]
        targets = targets[valid]
        idx = targets * self.num_classes + preds
        self.mat += torch.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes)

    def reset(self):
        self.mat.zero_()

    def iou(self) -> torch.Tensor:
        """Per-class IoU vector (len = num_classes)."""
        mat = self.mat.float()
        intersection = torch.diag(mat)
        union = mat.sum(0) + mat.sum(1) - intersection
        return intersection / (union + 1e-15)

    def miou(self, ignore_background: bool = False) -> float:
        iou = self.iou()
        if ignore_background:
            iou = iou[1:]
        return iou.mean().item()

    def pixel_accuracy(self) -> float:
        mat = self.mat.float()
        return (torch.diag(mat).sum() / (mat.sum() + 1e-15)).item()
