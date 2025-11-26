import os
from pathlib import Path
from tqdm.auto import tqdm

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


import torch
import torch.nn as nn
import torch.nn.functional as F

# Presupun că ai deja DoubleConv definită.
# Dacă nu, o pui pe asta:
# class DoubleConv(nn.Module):
#     def _init_(self, in_ch, out_ch):
#         super()._init_()
#         self.net = nn.Sequential(
#             nn.Conv2d(in_ch, out_ch, 3, padding=1),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(out_ch, out_ch, 3, padding=1),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#         )
#     def forward(self, x):
#         return self.net(x)


class HookNet2D(nn.Module):
    """
    Variantă simplificată de HookNet 2D:
    - branch local: U-Net clasic pe imaginea full-res
    - branch global: encoder pe imagine downsample-uită 2x (context)
    - HOOK la bottleneck: concatenăm bottleneck_local cu bottleneck_global upsample-uit
    """

    def __init__(self, n_channels=1, n_classes=1, base_ch=32):
        super().__init__()
        # ----------------------------
        # Local (high-res) encoder
        # ----------------------------
        self.l_down1 = DoubleConv(n_channels, base_ch)         # 1 -> 32
        self.l_pool1 = nn.MaxPool2d(2)                         # /2
        self.l_down2 = DoubleConv(base_ch, base_ch * 2)        # 32 -> 64
        self.l_pool2 = nn.MaxPool2d(2)                         # /4
        self.l_down3 = DoubleConv(base_ch * 2, base_ch * 4)    # 64 -> 128
        self.l_pool3 = nn.MaxPool2d(2)                         # /8

        self.l_bottleneck = DoubleConv(base_ch * 4, base_ch * 8)  # 128 -> 256

        # ----------------------------
        # Global (low-res) encoder
        # ----------------------------
        g_base = base_ch // 2  # mai mic, ca să nu mănânce prea multă memorie
        self.g_down1 = DoubleConv(n_channels, g_base)          # 1 -> 16
        self.g_pool1 = nn.MaxPool2d(2)
        self.g_down2 = DoubleConv(g_base, g_base * 2)          # 16 -> 32
        self.g_pool2 = nn.MaxPool2d(2)
        self.g_down3 = DoubleConv(g_base * 2, g_base * 4)      # 32 -> 64
        self.g_pool3 = nn.MaxPool2d(2)

        self.g_bottleneck = DoubleConv(g_base * 4, g_base * 8)  # 64 -> 128

        # 1x1 conv pt a adapta canalele branch-ului global înainte de hook
        self.g_hook_conv = nn.Conv2d(g_base * 8, base_ch * 4, kernel_size=1)
        # după hook vom avea: l_bottleneck (base_ch * 8) + g_hook (base_ch * 4) = base_ch * 12

        # ----------------------------
        # Decoder (pornește din bottleneck combinat)
        # ----------------------------
        self.up3 = nn.ConvTranspose2d(base_ch * 12, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)  # concat cu l_down3 (base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)  # concat cu l_down2

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)      # concat cu l_down1

        self.out = nn.Conv2d(base_ch, n_classes, kernel_size=1)

    def forward(self, x):
        # x: (B, 1, H, W)

        # ----------------------------
        # Local branch (full-res)
        # ----------------------------
        l1 = self.l_down1(x)       # (B, 32, H,   W)
        lp1 = self.l_pool1(l1)     # (B, 32, H/2, W/2)

        l2 = self.l_down2(lp1)     # (B, 64, H/2, W/2)
        lp2 = self.l_pool2(l2)     # (B, 64, H/4, W/4)

        l3 = self.l_down3(lp2)     # (B, 128, H/4, W/4)
        lp3 = self.l_pool3(l3)     # (B, 128, H/8, W/8)

        l_bn = self.l_bottleneck(lp3)  # (B, 256, H/8, W/8)

        # ----------------------------
        # Global branch (downsample input)
        # ----------------------------
        # downsample x 2x pt context mai mare
        x_down = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)

        g1 = self.g_down1(x_down)  # (B, 16, H/2, W/2)
        gp1 = self.g_pool1(g1)     # (B, 16, H/4, W/4)

        g2 = self.g_down2(gp1)     # (B, 32, H/4, W/4)
        gp2 = self.g_pool2(g2)     # (B, 32, H/8, W/8)

        g3 = self.g_down3(gp2)     # (B, 64, H/8, W/8)
        gp3 = self.g_pool3(g3)     # (B, 64, H/16, W/16)

        g_bn = self.g_bottleneck(gp3)  # (B, 128, H/16, W/16)

        # upsample bottleneck global la aceeași rezoluție ca l_bn (H/8, W/8)
        g_bn_up = F.interpolate(g_bn, size=l_bn.shape[2:], mode="bilinear", align_corners=False)
        g_bn_up = self.g_hook_conv(g_bn_up)  # (B, base_ch*4, H/8, W/8) = (B, 128, H/8, W/8)

        # ----------------------------
        # HOOK: combinăm contextul global cu bottleneck-ul local
        # ----------------------------
        bn_combined = torch.cat([l_bn, g_bn_up], dim=1)  # (B, 256+128=384, H/8, W/8)

        # ----------------------------
        # Decoder (ca la U-Net, dar pornind din bn_combined)
        # ----------------------------
        u3 = self.up3(bn_combined)          # (B, 128, H/4, W/4)
        u3 = torch.cat([u3, l3], dim=1)     # (B, 128+128=256, H/4, W/4)
        d3 = self.dec3(u3)                  # (B, 128, H/4, W/4)

        u2 = self.up2(d3)                   # (B, 64, H/2, W/2)
        u2 = torch.cat([u2, l2], dim=1)     # (B, 64+64=128, H/2, W/2)
        d2 = self.dec2(u2)                  # (B, 64, H/2, W/2)

        u1 = self.up1(d2)                   # (B, 32, H, W)
        u1 = torch.cat([u1, l1], dim=1)     # (B, 32+32=64, H, W)
        d1 = self.dec1(u1)                  # (B, 32, H, W)

        logits = self.out(d1)               # (B, 1, H, W)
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

def train_one_epoch(model, loader, optimizer, device, epoch, total_epochs):
    model.train()
    bce = nn.BCEWithLogitsLoss()
    running_loss = 0.0

    # progress bar pentru antrenare
    progress_bar = tqdm(
        loader,
        desc=f"Train epoch {epoch}/{total_epochs}",
        unit="batch"
    )

    for imgs, msks, *_ in progress_bar:   # * permite batch-uri cu sau fără pid/slice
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

        # actualizează informația afișată live în bară
        progress_bar.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss


@torch.no_grad()
def eval_one_epoch(model, loader, device, epoch, total_epochs):
    model.eval()
    bce = nn.BCEWithLogitsLoss()
    running_loss = 0.0
    running_dice = 0.0

    progress_bar = tqdm(
        loader,
        desc=f"Val   epoch {epoch}/{total_epochs}",
        unit="batch"
    )

    for imgs, msks, *_ in progress_bar:
        imgs = imgs.to(device)
        msks = msks.to(device)

        logits = model(imgs)
        loss_bce = bce(logits, msks)
        loss_dice = dice_loss_from_logits(logits, msks)
        loss = 0.5 * loss_bce + 0.5 * loss_dice

        running_loss += loss.item() * imgs.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        dice_val = dice_coef(preds, msks).item()
        running_dice += dice_val * imgs.size(0)

        progress_bar.set_postfix(loss=loss.item(), dice=dice_val)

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

    # pentru U-Net baseline
    # model = UNet2D(n_channels=1, n_classes=1).to(device)

    # pentru HookNet:
    model = HookNet2D(n_channels=1, n_classes=1, base_ch=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 1
    best_val_dice = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, num_epochs)
        val_loss, val_dice = eval_one_epoch(model, val_loader, device, epoch, num_epochs)

        print(f"\nEpoch {epoch:02d}: "
              f"train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | "
              f"val_dice={val_dice:.4f}")

        # salvează cel mai bun model după Dice pe val
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "checkpoints/best_hooknet.pth")
            print(f"  🔥 New best model saved (Dice={best_val_dice:.4f})")

    print("Training done. Best val Dice:", best_val_dice)


if __name__ == "__main__":
    main()