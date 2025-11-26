from pathlib import Path
import numpy as np
import shutil

images_dir = Path("images")
masks_dir  = Path("mask")

all_ids = sorted([p.name for p in images_dir.iterdir() if p.is_dir()])

np.random.seed(42)
np.random.shuffle(all_ids)

n = len(all_ids)
n_train = int(0.7 * n)
n_val   = int(0.15 * n)

train_ids = all_ids[:n_train]
val_ids   = all_ids[n_train:n_train+n_val]
test_ids  = all_ids[n_train+n_val:]

print("Train:", len(train_ids))
print("Val:", len(val_ids))
print("Test:", len(test_ids))

# Create folders
for split in ["train", "val", "test"]:
    Path(f"data/{split}/images").mkdir(parents=True, exist_ok=True)
    Path(f"data/{split}/masks").mkdir(parents=True, exist_ok=True)

# Copy files
def copy_ids(ids, split):
    for pid in ids:
        shutil.copytree(images_dir / pid, Path(f"data/{split}/images") / pid)
        shutil.copytree(masks_dir / pid,  Path(f"data/{split}/masks") / pid)

copy_ids(train_ids, "train")
copy_ids(val_ids, "val")
copy_ids(test_ids, "test")

