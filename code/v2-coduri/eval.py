# eval.py
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from model import UNet
from dataset import StrokeDataset
from utils import dice_coefficient


def make_overlay(ct_slice, gt_mask, pred_mask, alpha=0.6):
    # Normalizare CT 0–1
    ct = ct_slice.astype(np.float32)
    ct_norm = (ct - ct.min()) / (ct.max() - ct.min() + 1e-8)
    ct_rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)

    gt = gt_mask.astype(bool)
    pred = pred_mask.astype(bool)

    tp = gt & pred          # corect (verde)
    fp = ~gt & pred         # fals pozitiv (roșu)
    fn = gt & ~pred         # fals negativ (galben)

    overlay = ct_rgb.copy()

    color_tp = np.array([0.0, 1.0, 0.0])  # verde
    color_fp = np.array([1.0, 0.0, 0.0])  # roșu
    color_fn = np.array([1.0, 1.0, 0.0])  # galben

    for mask, color in [(tp, color_tp), (fp, color_fp), (fn, color_fn)]:
        overlay[mask] = (1 - alpha) * overlay[mask] + alpha * color

    return overlay


def torch_to_np_slice(img_t, gt_t, pred_t):
    img = img_t.squeeze().cpu().numpy()
    gt = gt_t.squeeze().cpu().numpy()
    pred = pred_t.squeeze().cpu().numpy()
    return img, gt, pred


def evaluate_model(
    data_path,
    checkpoint_path,
    batch_size=4,
    device="cuda",
    num_workers=2,
    save_example_path="example_overlay.png"
):
    dataset = StrokeDataset(data_path)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    all_dices = []

    with torch.no_grad():
        for images, masks, _ in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            dice = dice_coefficient(preds, masks)
            all_dices.append(dice.item())

    all_dices = np.array(all_dices)
    mean_dice = all_dices.mean()
    std_dice = all_dices.std()
    min_dice = all_dices.min()
    max_dice = all_dices.max()

    print("========== TEST RESULTS ==========")
    print(f"Mean Dice:   {mean_dice:.4f}")
    print(f"Std  Dice:   {std_dice:.4f}")
    print(f"Min / Max:   {min_dice:.4f} / {max_dice:.4f}")

    # salvăm un exemplu vizual
    images, masks, names = next(iter(loader))
    images = images.to(device)
    masks = masks.to(device)

    logits = model(images)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    img_np, gt_np, pred_np = torch_to_np_slice(
        images[0], masks[0], preds[0]
    )

    overlay_img = make_overlay(img_np, gt_np, pred_np)

    fig = plt.figure(figsize=(12, 5))
    text = (
        "=========== TEST RESULTS ===========\n"
        f"Mean Dice:  {mean_dice:.4f}\n"
        f"Std  Dice:  {std_dice:.4f}\n"
        f"Min / Max:  {min_dice:.4f} / {max_dice:.4f}"
    )
    fig.text(0.02, 0.90, text, fontsize=11, family="monospace")

    ax1 = fig.add_subplot(1, 4, 1)
    ax1.imshow(img_np, cmap="gray")
    ax1.set_title("CT")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 4, 2)
    ax2.imshow(gt_np, cmap="gray")
    ax2.set_title("GT Mask")
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 4, 3)
    ax3.imshow(pred_np, cmap="gray")
    ax3.set_title("Prediction")
    ax3.axis("off")

    ax4 = fig.add_subplot(1, 4, 4)
    ax4.imshow(overlay_img)
    ax4.set_title("Overlay")
    ax4.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.85])
    plt.savefig(save_example_path, dpi=200, bbox_inches="tight")
    plt.show()

    return mean_dice, std_dice, min_dice, max_dice