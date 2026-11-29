"""Phase 4 - BCE + Soft Dice combined loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        p = torch.sigmoid(logits.float())
        inter = (p * target).sum((1, 2, 3))
        denom = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
        return 1.0 - ((2 * inter + self.smooth) / (denom + self.smooth)).mean()


class BCEDiceLoss(nn.Module):
    """L = w_bce * BCE + w_dice * (1 - SoftDice). BCE gives stable per-pixel gradients;
    Dice is overlap-based and robust to the head/background imbalance."""

    def __init__(self, w_bce=0.5, w_dice=0.5):
        super().__init__()
        self.w_bce, self.w_dice, self.dice = w_bce, w_dice, SoftDiceLoss()

    def forward(self, logits, target):
        logits = logits.float()
        return self.w_bce * F.binary_cross_entropy_with_logits(logits, target) + self.w_dice * self.dice(logits, target)
