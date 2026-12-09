"""Combo loss and IoU/Dice evaluation metrics for binary document segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def intermediate_metric_calculation(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    use_dice: bool = False,
    smooth: float = 1e-6,
    dims: tuple[int, int] = (2, 3),
) -> torch.Tensor:
    """Compute mean batch-and-class IoU or Dice score from `(B, C, H, W)` tensors."""
    intersection = (predictions * targets).sum(dim=dims) + smooth
    summation = predictions.sum(dim=dims) + targets.sum(dim=dims) + smooth

    if use_dice:
        metric = (2.0 * intersection) / summation
    else:
        union = summation - intersection
        metric = intersection / union

    return metric.mean()


class ComboSegmentationLoss(nn.Module):
    """Combined Binary Cross-Entropy and soft IoU/Dice segmentation loss.

    Computes `L = BCE(sigmoid(logits), targets) + (1 - IoU_or_Dice)`.
    """

    def __init__(self, smooth: float = 1e-6, use_dice: bool = False) -> None:
        super().__init__()
        self.smooth = smooth
        self.use_dice = use_dice

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(predictions)
        pixel_loss = F.binary_cross_entropy(probs, targets, reduction="mean")
        mask_loss = 1.0 - intermediate_metric_calculation(
            probs, targets, use_dice=self.use_dice, smooth=self.smooth
        )
        return mask_loss + pixel_loss


def convert_2_onehot(matrix: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """Convert raw `(B, C, H, W)` class logits into hard one-hot tensors."""
    channel_last = matrix.permute(0, 2, 3, 1)
    class_indices = torch.argmax(channel_last, dim=-1)
    one_hot = F.one_hot(class_indices, num_classes=num_classes)
    return one_hot.permute(0, 3, 1, 2).float()


class SegmentationMetric(nn.Module):
    """Hard-thresholded mean IoU or Dice evaluation metric."""

    def __init__(
        self,
        num_classes: int = 2,
        smooth: float = 1e-6,
        use_dice: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.use_dice = use_dice

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        hard_preds = convert_2_onehot(predictions, num_classes=self.num_classes)
        return intermediate_metric_calculation(
            hard_preds, targets, use_dice=self.use_dice, smooth=self.smooth
        )
