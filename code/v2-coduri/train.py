# train.py
import os
import time
import random

import torch
from torch.utils.data import DataLoader, random_split

from model import UNet
from dataset import StrokeDataset
from utils import BCEDiceLoss, dice_coefficient


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(
    data_path,
    epochs=40,
    batch_size=4,
    lr=1e-4,
    device="cuda",
    num_workers=2,
    val_ratio=0.2,
    out_dir="checkpoints"
):
    set_seed(42)
    os.makedirs(out_dir, exist_ok=True)

    dataset = StrokeDataset(data_path)
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    model = UNet(in_channels=1, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = BCEDiceLoss(bce_weight=0.5)

    best_val_dice = 0.0

    print(f"Start training on {device} | epochs={epochs}, batch_size={batch_size}")
    global_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        start = time.time()
        for batch in train_loader:
            images, masks, _ = batch
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        avg_loss = epoch_loss / len(train_loader.dataset)

        # validare
        model.eval()
        dices = []
        with torch.no_grad():
            for batch in val_loader:
                images, masks, _ = batch
                images = images.to(device)
                masks = masks.to(device)

                logits = model(images)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()

                dice = dice_coefficient(preds, masks)
                dices.append(dice.item())

        mean_val_dice = sum(dices) / max(len(dices), 1)
        elapsed = time.time() - start

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Loss: {avg_loss:.4f}  "
            f"Val Dice: {mean_val_dice:.4f}  "
            f"Time/epoch: {elapsed/60:.2f} min"
        )

        # salvăm cel mai bun model
        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            ckpt_path = os.path.join(out_dir, "best_model.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  → Model îmbunătățit, salvat în {ckpt_path}")

    total_time = time.time() - global_start
    print(f"Training complet în {total_time/3600:.2f} ore. Best Val Dice: {best_val_dice:.4f}")

    return os.path.join(out_dir, "best_model.pth")