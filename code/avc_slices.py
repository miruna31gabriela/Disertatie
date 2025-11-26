import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

images_dir = Path("images")
masks_dir  = Path("mask")
pat_id = "0226128" # pune aici un ID din folderul tău

mask_folder = masks_dir / pat_id

has_lesion = []

for png_path in sorted(mask_folder.glob("*.png")):
    msk = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if msk is None:
        print("Nu pot citi:", png_path)
        continue

    if np.max(msk) > 0:
        has_lesion.append(png_path.name)

print("Slice-uri cu leziune pentru pacientul", pat_id, ":")
print(has_lesion)
print("Număr total slice-uri:", len(list(mask_folder.glob('*.png'))))
print("Număr cu leziune:", len(has_lesion))

slice_name = has_lesion[6]  # de exemplu primul
img_path = images_dir / pat_id / slice_name
msk_path = masks_dir  / pat_id / slice_name

img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)

# mască binară 0/1
msk_bin = (msk > 0).astype(np.uint8)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.title("CT"); plt.imshow(img, cmap="gray"); plt.axis("off")
plt.subplot(1,3,2); plt.title("Mask"); plt.imshow(msk, cmap="gray"); plt.axis("off")
plt.subplot(1,3,3); plt.title("Overlay");
plt.imshow(img, cmap="gray"); plt.imshow(msk_bin, alpha=0.4); plt.axis("off")
plt.tight_layout()
plt.show()