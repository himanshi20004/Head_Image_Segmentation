"""
Pixel-level confusion matrix of each model on the TEST set (head vs background), at the original image resolution.

    python confusion_matrix.py --root data/HC18 --runs runs --out confusion --models unet attunet resnet_attunet trans_resnet_attunet

Every test pixel is counted once, summed over all test images:
    rows    = true class (ground truth)      columns = predicted class
                    predicted background | predicted head
    true background        TN            |      FP
    true head              FN            |      TP
Output (folder --out): confusion_<model>.png (one per model), confusion_all.png (side by side),
confusion_metrics.csv (precision, recall, specificity, accuracy, pooled Dice and IoU), confusion_<model>.json (raw counts).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"unet": "Baseline U-Net", "attunet": "Attention U-Net", "resnet_attunet": "ResNet Attention U-Net",
         "trans_resnet_attunet": "Trans-ResNet Attention U-Net"}
LABELS = ["Background", "Fetal head"]


def confusion(pred, gt):
    """2x2 pixel counts [[TN, FP], [FN, TP]] for boolean masks of equal shape."""
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    return np.array([[(~p & ~g).sum(), (p & ~g).sum()], [(~p & g).sum(), (p & g).sum()]], dtype=np.int64)


def derived(cm):
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return dict(precision=tp / (tp + fp), recall_sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                pixel_accuracy=(tp + tn) / (tp + tn + fp + fn), dice_pooled=2 * tp / (2 * tp + fp + fn), iou_pooled=tp / (tp + fp + fn))


def draw(ax, cm, title):
    pct = cm / cm.sum(1, keepdims=True) * 100          # each row sums to 100 %
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{pct[i, j]:.2f} %\n{cm[i, j]:,} px", ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if pct[i, j] > 55 else "#0f1b2d")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted\nbackground", "Predicted\nhead"], fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True\nbackground", "True\nhead"], fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")


def save_figures(cms, out):
    for m, cm in cms.items():
        fig, ax = plt.subplots(figsize=(5.6, 4.9)); draw(ax, cm, NAMES.get(m, m))
        fig.text(0.5, 0.01, "Percentages are per true class (rows sum to 100 %). Counts are pixels over all test images.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / f"confusion_{m}.png", dpi=200, facecolor="white"); plt.close(fig)
    fig, axes = plt.subplots(1, len(cms), figsize=(5.4 * len(cms), 4.9), squeeze=False)
    for ax, (m, cm) in zip(axes[0], cms.items()):
        draw(ax, cm, NAMES.get(m, m))
    fig.tight_layout(); fig.savefig(out / "confusion_all.png", dpi=200, facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="confusion")
    ap.add_argument("--models", nargs="+", default=["unet", "attunet"])
    ap.add_argument("--no-postprocess", action="store_true")
    a = ap.parse_args()

    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from data import HC18Dataset, get_eval_transforms, load_splits
    from metrics import postprocess
    from utils import get_device, load_model, predict_full_res

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device, splits = get_device(), load_splits(a.root)
    cms = {}
    for m in a.models:
        model, ck = load_model(Path(a.runs) / m / "best.pt", device)
        ds = HC18Dataset(a.root, splits["test"], get_eval_transforms(), in_channels=ck["model_kwargs"]["in_channels"], with_meta=True)
        cm = np.zeros((2, 2), np.int64)
        for b in tqdm(DataLoader(ds, batch_size=1, num_workers=2), desc=m):
            H, W = b["orig_hw"][0].tolist()
            pred = predict_full_res(model, b["image"], (H, W), device)
            if not a.no_postprocess:
                pred = postprocess(pred)
            cm += confusion(pred, b["mask_full"][0, 0].numpy())
        cms[m] = cm
        json.dump(dict(TN=int(cm[0, 0]), FP=int(cm[0, 1]), FN=int(cm[1, 0]), TP=int(cm[1, 1])), open(out / f"confusion_{m}.json", "w"), indent=1)

    save_figures(cms, out)
    table = pd.DataFrame({NAMES.get(m, m): derived(cm) for m, cm in cms.items()}).T
    table.to_csv(out / "confusion_metrics.csv", float_format="%.4f")
    print(table.round(4).to_string())
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()