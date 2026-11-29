"""
Phase 6 - curves, qualitative comparison, Markdown results table.
 
    python visualize.py --root data/HC18 --runs runs --results results --out figures
    python visualize.py ... --style mask      # old look: white mask on black background
 
The qualitative figure now shows EXTRACTED images: the real ultrasound pixels inside the ground-truth /
predicted head region are kept, everything outside is white.
"""
import argparse
import json
from pathlib import Path
 
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from data import HC18Dataset, get_eval_transforms, load_splits
from metrics import postprocess
from utils import get_device, load_model, predict_full_res
 
NAMES = {"unet": "Baseline U-Net", "attunet": "Attention U-Net", "attresunet": "Attention ResUNet",
         "resnet_attunet": "ResNet34 Attn U-Net", "trans_resnet_attunet": "ResNet34 Attn U-Net + Transformer"}
COLORS = {"unet": "tab:blue", "attunet": "tab:red", "attresunet": "tab:green",
          "resnet_attunet": "tab:green", "trans_resnet_attunet": "tab:purple"}
 
 
def plot_curves(models, runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for m in models:
        h = pd.DataFrame(json.load(open(Path(runs) / m / "history.json")))
        c, lab = COLORS.get(m), NAMES.get(m, m)
        ax[0].plot(h.epoch, h.train_loss, "--", color=c, alpha=.6, label=f"{lab} train")
        ax[0].plot(h.epoch, h.val_loss, "-", color=c, label=f"{lab} val")
        ax[1].plot(h.epoch, h.train_dice, "--", color=c, alpha=.6, label=f"{lab} train")
        ax[1].plot(h.epoch, h.val_dice, "-", color=c, label=f"{lab} val")
        be = h.val_dice.idxmax()
        ax[1].scatter(h.epoch[be], h.val_dice[be], color=c, marker="*", s=120, zorder=5)
    ax[0].set(title="BCE + Soft-Dice loss", xlabel="Epoch", ylabel="Loss")
    ax[1].set(title="Dice coefficient (resized resolution)", xlabel="Epoch", ylabel="Dice", ylim=(0.8, 1.0))
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(out) / "training_curves.png", dpi=300); plt.close(fig)
 
 
def cutout(raw, mask):
    """Extracted image: ultrasound pixels where mask is True, pure white everywhere else."""
    out = np.full(raw.shape, 255, np.uint8)
    out[mask] = raw[mask]
    return out
 
 
def plot_qualitative(models, args, out, n=6, style="extract"):
    """Rows = test images at evenly spaced quantiles of baseline Dice (worst -> best), so the figure
    shows failure cases as well as typical cases (avoids cherry-picking).
    style='extract': GT / predictions shown as the extracted head region of the ultrasound on white.
    style='mask'   : GT / predictions shown as binary masks (white on black)."""
    device, splits = get_device(), load_splits(args.root)
    ref = pd.read_csv(Path(args.results) / f"per_image_{models[0]}.csv").sort_values("dice").reset_index(drop=True)
    chosen = ref.iloc[np.linspace(0, len(ref) - 1, n).astype(int)].filename.tolist()
    nets = {m: load_model(Path(args.runs) / m / "best.pt", device) for m in models}
    ds = HC18Dataset(args.root, splits["test"], get_eval_transforms(), with_meta=True)
    extract = style == "extract"
 
    fig, axes = plt.subplots(n, 2 + len(models), figsize=(3.2 * (2 + len(models)), 2.5 * n), facecolor="white")
    for r, name in enumerate(chosen):
        it = ds[splits["test"].index(name)]
        raw = cv2.imread(str(Path(args.root) / "training_set" / name), cv2.IMREAD_GRAYSCALE)
        gt = it["mask_full"][0].numpy().astype(bool)
        panels = [(raw, "Ultrasound", False), (cutout(raw, gt) if extract else gt, "Ground truth", not extract)]
        for m, (net, _) in nets.items():
            p = postprocess(predict_full_res(net, it["image"].unsqueeze(0), raw.shape, device))
            dsc = 2 * (p & gt).sum() / (p.sum() + gt.sum() + 1e-7)
            panels.append((cutout(raw, p) if extract else p, f"{NAMES.get(m, m)}\nDice={dsc:.3f}", not extract))
        for c, (im, t, is_mask) in enumerate(panels):
            if is_mask:
                axes[r, c].imshow(im, cmap="gray", vmin=0, vmax=1)
            else:
                axes[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)  # fixed range keeps white = 255
            axes[r, c].axis("off")
            if r == 0 or c >= 2:
                axes[r, c].set_title(t if r == 0 else t.split("\n")[-1], fontsize=9)
    fname = "qualitative_comparison.png" if extract else "qualitative_comparison_mask.png"
    fig.tight_layout(); fig.savefig(Path(out) / fname, dpi=200, facecolor="white"); plt.close(fig)
 
 
def make_table(models, results, out):
    cols = [("dice", "DSC ↑", 4), ("iou", "IoU ↑", 4), ("hd95_mm", "HD95 (mm) ↓", 2),
            ("hc_abs_err_mm", "Mean HC error (mm) ↓", 2), ("hc_pct_err", "HC error (%) ↓", 2),
            ("bpd_abs_err_mm", "BPD error (mm) ↓", 2)]
    lines = ["| Model | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    best = {k: (max if k in ("dice", "iou") else min)(
        pd.read_csv(Path(results) / f"per_image_{m}.csv")[k].mean() for m in models) for k, _, _ in cols}
    for m in models:
        d, cells = pd.read_csv(Path(results) / f"per_image_{m}.csv"), []
        for k, _, p in cols:
            mu, sd = d[k].mean(), d[k].std()
            s = f"{mu:.{p}f} ± {sd:.{p}f}"
            cells.append(f"**{s}**" if np.isclose(mu, best[k]) else s)
        lines.append(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines) + "\n\n*Mean ± SD over test images (original resolution); best value in bold.*\n"
    sp = Path(results) / "summary.json"
    if sp.exists():
        w = json.load(open(sp)).get("wilcoxon_p")
        if w:
            txt += (f"\nPaired Wilcoxon signed-rank p-values ({w['models'][0]} vs {w['models'][1]}): "
                    f"DSC p={w['dice']:.3g}, HD95 p={w['hd95_mm']:.3g}, HC error p={w['hc_abs_err_mm']:.3g}.\n")
    (Path(out) / "results_table.md").write_text(txt, encoding="utf-8")
    print(txt)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--models", nargs="+", default=["unet", "attunet"])
    ap.add_argument("--n-examples", type=int, default=6)
    ap.add_argument("--style", choices=["extract", "mask"], default="extract",
                    help="extract: head cut out of the ultrasound on white (default); mask: binary masks")
    args = ap.parse_args()
    Path(args.out).mkdir(exist_ok=True, parents=True)
    plot_curves(args.models, args.runs, args.out)
    plot_qualitative(args.models, args, args.out, args.n_examples, args.style)
    make_table(args.models, args.results, args.out)
 
 
if __name__ == "__main__":
    main()
 