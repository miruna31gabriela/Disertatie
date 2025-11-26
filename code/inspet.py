import numpy as np
import cv2
from pathlib import Path

img_path = Path(r"images/0019983/001.png")  # adaptează la un ID real
msk_path = Path(r"mask/0019983/001.png")

# imaginea CT – o vrem în grayscale
img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

# masca – o vrem exact cum e (fără normalizare), ca să vedem label-urile
msk = cv2.imread(str(msk_path), cv2.IMREAD_UNCHANGED)

print("IMG:", img.shape, img.dtype)
print("MSK:", msk.shape, msk.dtype)
print("MSK unique:", np.unique(msk))