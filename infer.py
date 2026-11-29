"""
Inference + Dice on a single image (or on the whole held-out test split).

Single image (mask is the HC18-style 1px ellipse OUTLINE):
    python infer.py --ckpt runs/attunet/best.pt --image prof.png --mask prof_Annotation.png --outline

Single image (mask already a filled binary mask):
    python infer.py --ckpt runs/attunet/best.pt --image prof.png --mask prof_mask.png

No mask yet (just show the segmentation):
    python infer.py --ckpt runs/attunet/best.pt --image prof.png

Whole test split (patients never seen in train/val):
    python infer.py --ckpt runs/attunet/best.pt --root data/HC18 --eval-test
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import fill_annotation, get_eval_transforms, load_splits
from models import build_model
from utils import get_device


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["model_name"], **ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"Loaded {ck['model_name']} (epoch {ck['epoch']}, logged val Dice {ck['val_dice']:.4f})")
    return model, ck["model_kwargs"]["in_channels"]


@torch.no_grad()
def predict_prob(model, img_gray, in_channels, device):
    """Returns probability map at the ORIGINAL image resolution."""
    h, w = img_gray.shape
    x = img_gray[..., None] if in_channels == 1 else np.repeat(img_gray[..., None], 3, axis=2)
    t = get_eval_transforms()(image=x)["image"].unsqueeze(0).to(device)
    prob = torch.sigmoid(model(t))[0, 0].cpu().numpy()          # (256, 384)
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def dice(pred, gt, eps=1e-6):
    pred, gt = pred.astype(np.float32), gt.astype(np.float32)
    return float((2 * (pred * gt).sum() + eps) / (pred.sum() + gt.sum() + eps))


def iou(pred, gt, eps=1e-6):
    pred, gt = pred.astype(bool), gt.astype(bool)
    return float(((pred & gt).sum() + eps) / ((pred | gt).sum() + eps))


def load_gt(mask_path, outline):
    if outline:                                   # same conversion used for training masks
        return (fill_annotation(mask_path) > 127).astype(np.uint8)
    return (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def single(args, model, in_ch, device):
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    prob = predict_prob(model, img, in_ch, device)
    pred = (prob > args.thr).astype(np.uint8)

    gt = None
    if args.mask:
        gt = load_gt(args.mask, args.outline)
        if gt.shape != pred.shape:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)
        print(f"Dice: {dice(pred, gt):.4f} | IoU: {iou(pred, gt):.4f}")

    # visualization
    n = 4 if gt is not None else 3
    fig, ax = plt.subplots(1, n, figsize=(5 * n, 4))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("Input")
    ax[1].imshow(prob, cmap="jet"); ax[1].set_title("Probability")
    ax[2].imshow(img, cmap="gray")
    ax[2].contour(pred, levels=[0.5], colors="r", linewidths=1.5)
    if gt is not None:
        ax[2].contour(gt, levels=[0.5], colors="lime", linewidths=1.5)
        ax[2].set_title("Overlay (red=pred, green=GT)")
        ax[3].imshow(pred, cmap="gray"); ax[3].set_title(f"Pred mask | Dice={dice(pred, gt):.4f}")
    else:
        ax[2].set_title("Overlay (red=pred)")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig("result.png", dpi=150); plt.show()


def eval_test(args, model, in_ch, device):
    root = Path(args.root)
    files = load_splits(root)["test"]
    scores = []
    for f in files:
        img = cv2.imread(str(root / "training_set" / f), cv2.IMREAD_GRAYSCALE)
        gt = (cv2.imread(str(root / "filled_masks" / f), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        pred = (predict_prob(model, img, in_ch, device) > args.thr).astype(np.uint8)
        scores.append(dice(pred, gt))
    s = np.array(scores)
    print(f"TEST ({len(s)} images, unseen patients): mean Dice {s.mean():.4f} +/- {s.std():.4f} | "
          f"min {s.min():.4f} | max {s.max():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image")
    ap.add_argument("--mask")
    ap.add_argument("--outline", action="store_true", help="mask is an HC18 ellipse outline, not filled")
    ap.add_argument("--root", help="HC18 root (for --eval-test)")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    device = get_device()
    model, in_ch = load_model(args.ckpt, device)
    if args.eval_test:
        eval_test(args, model, in_ch, device)
    else:
        single(args, model, in_ch, device)