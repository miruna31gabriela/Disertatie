import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from pathlib import Path

LESION_LABELS = {1, 2, 3, 5}

class AISDPngDataset(Dataset):
    def _init_(self, images_dir, masks_dir, transform=None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform

        # pacienții = numele folderelor din images_dir
        self.ids = sorted([p.name for p in self.images_dir.iterdir() if p.is_dir()])

        self.samples = []
        for pid in self.ids:
            for png_path in sorted((self.images_dir / pid).glob("*.png")):
                slice_name = png_path.stem
                self.samples.append((pid, slice_name))

    def _len_(self):
        return len(self.samples)

    def _getitem_(self, idx):
        pid, slice_name = self.samples[idx]
        img_path = self.images_dir / pid / f"{slice_name}.png"
        msk_path = self.masks_dir  / pid / f"{slice_name}.png"

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).astype("float32")
        msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE).astype("int32")

        msk = (msk > 0).astype("float32")  # 0/1

        img = (img - img.mean()) / (img.std() + 1e-5)

        img = torch.from_numpy(img).unsqueeze(0)
        msk = torch.from_numpy(msk).unsqueeze(0)

        return img, msk

train_dataset = AISDPngDataset(
    images_dir="data/train/images",
    masks_dir="data/train/masks"
)