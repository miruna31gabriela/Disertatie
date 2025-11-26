# dataset.py
import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


def load_image(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        img = np.load(path)
    else:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Nu pot citi imaginea: {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


class StrokeDataset(Dataset):
    def __init__(self, root_dir):
        """
        root_dir:
            StrokeDataset/
                images/<patient_id>/*.png
                masks/<patient_id>/*.png
        """
        self.images_dir = os.path.join(root_dir, "images")
        self.masks_dir = os.path.join(root_dir, "masks")

        if not os.path.isdir(self.images_dir):
            raise RuntimeError(f"Folderul images NU există: {self.images_dir}")

        # ADUNĂM TOATE FIȘIERELE DIN TOATE SUBFOLDERELE (cu os.walk)
        self.image_paths = []
        for r, dirs, files in os.walk(self.images_dir):
            for f in files:
                # dacă vrei doar PNG, decomentezi linia următoare:
                # if not f.lower().endswith(".png"): continue
                self.image_paths.append(os.path.join(r, f))

        self.image_paths = sorted(self.image_paths)

        print(f"[DEBUG] images_dir = {self.images_dir}")
        print(f"[DEBUG] Număr fișiere imagine găsite: {len(self.image_paths)}")

        if len(self.image_paths) == 0:
            raise RuntimeError(f"Nu am găsit NICIUN fișier imagine în {self.images_dir}")

        # construim căile pentru măști pe aceeași structură
        self.mask_paths = []
        for img_path in self.image_paths:
            # ex: images/0072729/000.png -> 0072729/000.png
            rel_path = os.path.relpath(img_path, self.images_dir)
            mask_path = os.path.join(self.masks_dir, rel_path)

            if not os.path.exists(mask_path):
                raise RuntimeError(f"Lipsește masca pentru {rel_path}: {mask_path}")

            self.mask_paths.append(mask_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        img = load_image(img_path)
        mask = load_image(mask_path)

        # normalizare [0,1]
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        mask = (mask > 0.5).astype(np.float32)

        # (H, W) -> (1, H, W)
        img = np.expand_dims(img, axis=0)
        mask = np.expand_dims(mask, axis=0)

        img_t = torch.from_numpy(img)
        mask_t = torch.from_numpy(mask)

        return img_t, mask_t, os.path.relpath(img_path, self.images_dir)