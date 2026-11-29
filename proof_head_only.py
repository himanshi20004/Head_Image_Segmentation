"""
Evidence figure: the HC18 ground truth outlines the fetal HEAD (outer skull edge), not the whole fetus.

    python proof_head_only.py --root data/HC18 --n 4 --out figures/proof_head_only.png

Per row:  raw ultrasound | official annotation (red) drawn on it | filled mask (green) + numeric check.
The numeric check compares the head circumference (HC) computed from the filled mask with the clinical
HC given by the challenge organisers in the CSV file. Agreement within about a millimetre shows that the
annotated ellipse is the circumference of the head (a whole-fetus outline would be far larger).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import fill_annotation, list_images, load_meta
from metrics import ellipse_circumference, fit_ellipse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="figures/proof_head_only.png")
    a = ap.parse_args()

    root, meta, names = Path(a.root), load_meta(a.root), list_images(a.root)
    idx = np.linspace(0, len(names) - 1, a.n).astype(int)  # spread over the whole dataset, not cherry-picked
    fig, ax = plt.subplots(a.n, 3, figsize=(13, 3.5 * a.n))
    ax = np.atleast_2d(ax)
    print(f"{'image':<14}{'clinical HC (mm)':>18}{'HC from mask (mm)':>20}{'difference (mm)':>17}{'mask / image area':>19}")
    for r, i in enumerate(idx):
        name = names[i]
        ann_path = root / "training_set" / name.replace(".png", "_Annotation.png")
        img = cv2.imread(str(root / "training_set" / name), cv2.IMREAD_GRAYSCALE)
        ann = cv2.imread(str(ann_path), cv2.IMREAD_GRAYSCALE) > 127
        mask = fill_annotation(ann_path) > 127
        px, hc = float(meta.loc[name].pixel_size), float(meta.loc[name].hc_mm)
        hc_fit = ellipse_circumference(*fit_ellipse(mask)) * px

        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        rgb[cv2.dilate(ann.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 0, 0)  # thicken for visibility
        ov = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(float)
        ov[mask] = 0.55 * ov[mask] + 0.45 * np.array([0, 255, 0])

        ax[r, 0].imshow(img, cmap="gray"); ax[r, 0].set_title(f"{name}: raw ultrasound", fontsize=10)
        ax[r, 1].imshow(rgb); ax[r, 1].set_title("official annotation (red) = outer skull edge", fontsize=10)
        ax[r, 2].imshow(ov.astype(np.uint8))
        ax[r, 2].set_title(f"filled mask | HC from mask {hc_fit:.1f} mm vs clinical {hc:.1f} mm", fontsize=10)
        for c in range(3):
            ax[r, c].axis("off")
        print(f"{name:<14}{hc:>18.1f}{hc_fit:>20.1f}{abs(hc_fit - hc):>17.2f}{mask.mean():>19.2f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
