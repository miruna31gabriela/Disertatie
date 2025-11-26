import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from hooknet import HookNet2D
#from unet import UNet2D

device = "cuda" if torch.cuda.is_available() else "cpu"

def load_image(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype("float32")

def normalize(img):
    return (img - img.mean()) / (img.std() + 1e-5)

def predict_slice(model, img):
    img_norm = normalize(img)
    img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img_tensor)
        prob = torch.sigmoid(logits)[0,0].cpu().numpy()
        pred = (prob > 0.5).astype("float32")
    return pred

def visualize(patient_id, slice_id):
    img_path = Path(f"data/test/images/{patient_id}/{slice_id}.png")
    msk_path = Path(f"data/test/masks/{patient_id}/{slice_id}.png")

    img = load_image(img_path)  # float32
    msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)

    # binarizăm masca GT
    gt = (msk > 0).astype("float32")
    pred = predict_slice(model, img)   # 0/1 float din funcția ta

    plt.figure(figsize=(14, 4))

    # CT
    plt.subplot(1, 4, 1)
    plt.title("CT")
    plt.imshow(img, cmap="gray")
    plt.axis("off")

    # GT
    plt.subplot(1, 4, 2)
    plt.title("GT Mask")
    plt.imshow(gt, cmap="gray")
    plt.axis("off")

    # Pred
    plt.subplot(1, 4, 3)
    plt.title("Prediction")
    plt.imshow(pred, cmap="gray")
    plt.axis("off")

    # --------- OVERLAY ESTETIC (mov + TP/FP/FN soft) --------- #

    gt_bool = gt.astype(bool)
    pred_bool = pred.astype(bool)

    TP = gt_bool & pred_bool       # corect
    FP = (~gt_bool) & pred_bool    # modelul a pus în plus
    FN = gt_bool & (~pred_bool)    # modelul a ratat

    # normalizăm CT în [0,1]
    ct_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)

    # baza RGB cu tentă mov (TN = doar acest filtru)
    ct_rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    purple_tint = np.array([0.7, 0.55, 0.85])  # mov soft
    overlay = ct_rgb * purple_tint

    # culori pastel pentru TP / FP / FN
    color_tp = np.array([0.60, 0.90, 0.60])  # verde soft
    color_fp = np.array([0.96, 0.60, 0.60])  # roșu soft
    color_fn = np.array([0.98, 0.2, 0.60])  # galben soft

    alpha = 0.65  # transparență (0 = invizibil, 1 = culoare plină)

    for mask, color in [(TP, color_tp), (FP, color_fp), (FN, color_fn)]:
        overlay[mask] = (1 - alpha) * overlay[mask] + alpha * color

    # TN = nimic special, rămâne doar filtrul mov de mai sus 💜

    plt.subplot(1, 4, 4)
    plt.title("Overlay")
    plt.imshow(overlay)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    model = HookNet2D(n_channels=1, n_classes=1, base_ch=32).to(device)
    model.load_state_dict(torch.load("checkpoints/best_hooknet.pth", map_location=device))
    model.eval()

    # ALEGE TU UN PACIENT CU INFARCT
    visualize("0226128", "016") #test
    #visualize("0019983", "010") #train