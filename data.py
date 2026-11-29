"""
Phase 1 - HC18 data pipeline.

Expected layout (Zenodo / Kaggle "HC18"):
    <root>/training_set/000_HC.png, 000_HC_Annotation.png, 001_HC.png, 001_2HC.png, ...
    <root>/training_set_pixel_size_and_HC.csv   (filename, pixel size(mm), head circumference (mm))

The HC18 *test* set has no public annotations, so we carve Train/Val/Test out of the
999 annotated images. IMPORTANT: several images belong to the same patient
(e.g. 001_HC.png and 001_2HC.png), so we split by PATIENT ID to avoid leakage.

Usage (one-off preparation):
    python data.py --root data/HC18 --seed 42
"""
import argparse
import json
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from scipy import ndimage as ndi
from torch.utils.data import Dataset

IMG_H, IMG_W = 256, 384  # both divisible by 16 (4 pooling levels); ~ HC18 aspect ratio 800x540


# ----------------------------------------------------------------------------- preparation
def list_images(root):
    d = Path(root) / "training_set"
    return sorted(p.name for p in d.glob("*.png") if "Annotation" not in p.name)


def patient_id(fname):
    return fname.split("_")[0]


def fill_annotation(path):
    """HC18 annotations are 1-px-wide ellipse OUTLINES -> convert to filled binary masks."""
    ann = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    outline = ann > 127
    filled = ndi.binary_fill_holes(outline)
    if filled.sum() <= 1.5 * outline.sum():  # outline not closed -> try closing, then ellipse fit
        closed = cv2.morphologyEx(outline.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        filled = ndi.binary_fill_holes(closed)
        if filled.sum() <= 1.5 * outline.sum():
            pts = np.column_stack(np.nonzero(outline))[:, ::-1].astype(np.float32)
            canvas = np.zeros_like(ann, dtype=np.uint8)
            cv2.ellipse(canvas, cv2.fitEllipse(pts), 1, -1)
            filled = canvas > 0
    return filled.astype(np.uint8) * 255


def build_filled_masks(root):
    root = Path(root)
    out = root / "filled_masks"
    out.mkdir(exist_ok=True)
    for name in list_images(root):
        ann = root / "training_set" / name.replace(".png", "_Annotation.png")
        cv2.imwrite(str(out / name), fill_annotation(ann))
    print(f"Wrote filled masks to {out}")


def make_splits(root, seed=42, ratios=(0.70, 0.15, 0.15)):
    """Patient-level, seeded split saved to <root>/splits.json (reproducible)."""
    files = list_images(root)
    pids = sorted({patient_id(f) for f in files})
    random.Random(seed).shuffle(pids)
    n = len(pids)
    n_tr, n_va = int(ratios[0] * n), int(ratios[1] * n)
    groups = {"train": pids[:n_tr], "val": pids[n_tr:n_tr + n_va], "test": pids[n_tr + n_va:]}
    splits = {k: [f for f in files if patient_id(f) in set(v)] for k, v in groups.items()}
    with open(Path(root) / "splits.json", "w") as f:
        json.dump({"seed": seed, **splits}, f, indent=1)
    print({k: len(v) for k, v in splits.items()})
    return splits


def load_splits(root):
    with open(Path(root) / "splits.json") as f:
        return json.load(f)


def load_meta(root):
    df = pd.read_csv(Path(root) / "training_set_pixel_size_and_HC.csv").iloc[:, :3]
    df.columns = ["filename", "pixel_size", "hc_mm"]
    return df.set_index("filename")


# ----------------------------------------------------------------------------- augmentation
def get_train_transforms(h=IMG_H, w=IMG_W):
    """Geometric + photometric aug. tailored to ultrasound.
    - No vertical flip / large rotations: probe orientation is anatomically meaningful.
    - Gain/gamma/contrast mimic different machine settings.
    - Gaussian + multiplicative (speckle-like) noise and slight blur mimic speckle variability."""
    return A.Compose([
        A.Resize(h, w),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.85, 1.15), rotate=(-20, 20), translate_percent=(-0.05, 0.05), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.OneOf([
            A.GaussNoise(std_range=(0.02, 0.08)),
            A.MultiplicativeNoise(multiplier=(0.9, 1.1), elementwise=True),
        ], p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.Normalize(mean=0.5, std=0.5),
        ToTensorV2(),
    ])


def get_eval_transforms(h=IMG_H, w=IMG_W):
    return A.Compose([A.Resize(h, w), A.Normalize(mean=0.5, std=0.5), ToTensorV2()])


# ----------------------------------------------------------------------------- dataset
class HC18Dataset(Dataset):
    """Returns {'image': (C,H,W), 'mask': (1,H,W)}.
    with_meta=True (use batch_size=1) additionally returns the full-resolution GT mask, pixel
    size (mm/px) and clinical HC (mm) needed for evaluation in physical units."""

    def __init__(self, root, filenames, transform, in_channels=1, with_meta=False):
        self.root, self.files = Path(root), list(filenames)
        self.transform, self.in_channels, self.with_meta = transform, in_channels, with_meta
        self.meta = load_meta(root)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]
        img = cv2.imread(str(self.root / "training_set" / name), cv2.IMREAD_GRAYSCALE)
        mask = (cv2.imread(str(self.root / "filled_masks" / name), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        img = img[..., None] if self.in_channels == 1 else np.repeat(img[..., None], 3, axis=2)
        out = self.transform(image=img, mask=mask)
        item = {"image": out["image"], "mask": out["mask"].float().unsqueeze(0)}
        if self.with_meta:
            row = self.meta.loc[name]
            item.update(name=name, mask_full=torch.from_numpy(mask).unsqueeze(0),
                        orig_hw=torch.tensor(mask.shape), pixel_size=float(row.pixel_size),
                        hc_gt=float(row.hc_mm))
        return item


def worker_init_fn(worker_id):
    """Give every DataLoader worker a distinct augmentation seed."""
    import random as _r
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed); _r.seed(seed)
    ds = torch.utils.data.get_worker_info().dataset
    if hasattr(ds.transform, "set_random_seed"):
        ds.transform.set_random_seed(seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_filled_masks(a.root)
    make_splits(a.root, a.seed)
