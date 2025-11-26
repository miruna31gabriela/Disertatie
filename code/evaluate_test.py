import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from unet import UNet2D, AISDPngDataset, dice_coef  # importă din fișierul unde ai clasa/modelul
from hooknet import HookNet2D, AISDPngDataset, dice_coef

def evaluate_on_test(
    model_path="checkpoints/best_hooknet.pth",
    test_images="data/test/images",
    test_masks="data/test/masks",
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 1. dataset + sanity check
    test_dataset = AISDPngDataset(test_images, test_masks)
    print("Test set slices:", len(test_dataset))
    if len(test_dataset) == 0:
        print("⚠ Test dataset e gol – verifică folderul data/test.")
        return

    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)

    # 2. încărcăm modelul
    model = HookNet2D().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_dice = []

    # 3. loop cu progress bar
    progress = tqdm(test_loader, desc="Evaluating on test", unit="batch")

    with torch.no_grad():
        for batch in progress:
            # dacă Dataset-ul tău întoarce (img, msk, pid, slice)
            if len(batch) == 4:
                imgs, msks, _, _ = batch
            else:
                imgs, msks = batch

            imgs = imgs.to(device)
            msks = msks.to(device)

            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            dice = dice_coef(preds, msks).item()
            all_dice.append(dice)

            progress.set_postfix(dice=dice)

    all_dice = np.array(all_dice)
    print("\n========== TEST RESULTS ==========")
    print(f"Mean Dice:   {all_dice.mean():.4f}")
    print(f"Std  Dice:   {all_dice.std():.4f}")
    print(f"Min / Max:   {all_dice.min():.4f} / {all_dice.max():.4f}")


if __name__ == "__main__":
    evaluate_on_test()