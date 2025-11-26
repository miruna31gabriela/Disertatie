# utils.py
import torch
import torch.nn as nn


def dice_coefficient(pred, target, epsilon=1e-6):
    """
    pred, target: tensori binari (0/1) de dimensiune (B, 1, H, W)
    """
    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)

    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)

    dice = (2. * intersection + epsilon) / (union + epsilon)
    return dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        dice = dice_coefficient(preds, targets)
        dice_loss = 1.0 - dice
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss