import os
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
#  Dataset AISD PNG
# =========================

class AISDPngDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform

        # pacienții = numele folderelor din images_dir
        self.ids = sorted([p.name for p in self.images_dir.iterdir() if p.is_dir()])

        self.samples = []
        for pid in self.ids:
            img_folder = self.images_dir / pid
            for png_path in sorted(img_folder.glob("*.png")):
                slice_name = png_path.stem  # ex: "000"
                self.samples.append((pid, slice_name))

        print(f"[{self.images_dir}] Found {len(self.ids)} patients, {len(self.samples)} slices")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pid, slice_name = self.samples[idx]
        img_path = self.images_dir / pid / f"{slice_name}.png"
        msk_path = self.masks_dir  / pid / f"{slice_name}.png"

        # citire grayscale
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise RuntimeError(f"Nu pot citi imaginea: {img_path}")
        if msk is None:
            raise RuntimeError(f"Nu pot citi masca: {msk_path}")

        img = img.astype("float32")
        msk = msk.astype("int32")

        # masca binară: orice >0 devine leziune
        msk = (msk > 0).astype("float32")

        # normalizare simplă pe felie
        mean = img.mean()
        std = img.std()
        img = (img - mean) / (std + 1e-5)

        # adăugăm canal (1, H, W)
        img = np.expand_dims(img, axis=0)
        msk = np.expand_dims(msk, axis=0)

        img = torch.from_numpy(img)
        msk = torch.from_numpy(msk)

        if self.transform:
            img, msk = self.transform(img, msk)

        return img, msk


# =========================
#  UNet 2D simplu
# =========================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    def __init__(self, n_channels=1, n_classes=1):
        super().__init__()
        self.down1 = DoubleConv(n_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = DoubleConv(64, 32)

        self.out = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        c1 = self.down1(x)
        p1 = self.pool1(c1)

        c2 = self.down2(p1)
        p2 = self.pool2(c2)

        c3 = self.down3(p2)
        p3 = self.pool3(c3)

        bn = self.bottleneck(p3)

        u3 = self.up3(bn)
        u3 = torch.cat([u3, c3], dim=1)
        c3 = self.conv3(u3)

        u2 = self.up2(c3)
        u2 = torch.cat([u2, c2], dim=1)
        c2 = self.conv2(u2)

        u1 = self.up1(c2)
        u1 = torch.cat([u1, c1], dim=1)
        c1 = self.conv1(u1)

        logits = self.out(c1)  # (B,1,H,W)
        return logits


# =========================
#  Loss & metric
# =========================

def dice_coef(pred, target, eps=1e-5):
    """
    pred și target sunt tensori 0-1 (binari) sau [0,1].
    """
    # flatten
    pred = pred.contiguous().view(pred.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)

    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)

    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()


def dice_loss_from_logits(logits, targets):
    probs = torch.sigmoid(logits)
    return 1.0 - dice_coef(probs, targets)


# =========================
#  Train & validate
# =========================

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    bce = nn.BCEWithLogitsLoss()
    running_loss = 0.0

    for imgs, msks in loader:
        imgs = imgs.to(device)
        msks = msks.to(device)

        logits = model(imgs)

        loss_bce = bce(logits, msks)
        loss_dice = dice_loss_from_logits(logits, msks)
        loss = 0.5 * loss_bce + 0.5 * loss_dice

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    bce = nn.BCEWithLogitsLoss()
    running_loss = 0.0
    running_dice = 0.0

    for imgs, msks in loader:
        imgs = imgs.to(device)
        msks = msks.to(device)

        logits = model(imgs)

        loss_bce = bce(logits, msks)
        loss_dice = dice_loss_from_logits(logits, msks)
        loss = 0.5 * loss_bce + 0.5 * loss_dice

        running_loss += loss.item() * imgs.size(0)

        # pentru metrică Dice: threshold 0.5
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        dice = dice_coef(preds, msks)
        running_dice += dice.item() * imgs.size(0)

    avg_loss = running_loss / len(loader.dataset)
    avg_dice = running_dice / len(loader.dataset)
    return avg_loss, avg_dice


# =========================
#  Main
# =========================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # setează aici căile tale
    train_images = "data/train/images"
    train_masks  = "data/train/masks"
    val_images   = "data/val/images"
    val_masks    = "data/val/masks"

    train_dataset = AISDPngDataset(train_images, train_masks)
    val_dataset   = AISDPngDataset(val_images, val_masks)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=4, shuffle=False, num_workers=0)

    model = UNet2D(n_channels=1, n_classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 4
    best_val_dice = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_dice = eval_one_epoch(model, val_loader, device)

        print(f"Epoch {epoch:02d}: "
              f"train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | "
              f"val_dice={val_dice:.4f}")

        # salvează cel mai bun model după Dice pe val
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "checkpoints/best_unet.pth")
            print(f"  🔥 New best model saved (Dice={best_val_dice:.4f})")

    print("Training done. Best val Dice:", best_val_dice)


if __name__ == "__main__":
    main()