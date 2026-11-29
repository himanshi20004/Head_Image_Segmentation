"""
Is the model overfitted? Four checks.

    python check_overfitting.py --root data/HC18 --runs runs --results results --models unet attunet resnet_attunet trans_resnet_attunet

1. Leakage    : no image and no patient is shared between train / val / test.
2. History    : from runs/<model>/history.json: train-vs-validation gap, and whether validation loss rises while training loss falls.
3. Gap table  : Dice of the best checkpoint on the TRAIN, VAL and TEST images (no augmentation). Overfitting = train much higher than val/test.
4. Uncertainty: bootstrap 95 % confidence intervals of the test metrics, and of the DIFFERENCE between models (paired, same images).
Steps 3 needs PyTorch and the data; steps 1, 2, 4 only need pandas/numpy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# 1 ---------------------------------------------------------------------------------------------
def leakage_check(splits):
    pid = lambda f: f.split("_")[0]
    S = {k: set(splits[k]) for k in ("train", "val", "test")}
    P = {k: {pid(f) for f in v} for k, v in S.items()}
    ok = True
    print("\n[1] Leakage check")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        fi, pi = S[a] & S[b], P[a] & P[b]
        print(f"    {a:>5} / {b:<5}: shared images {len(fi)}, shared patients {len(pi)}")
        ok = ok and not fi and not pi
    print("    ->", "OK, splits are disjoint" if ok else "PROBLEM: splits overlap, scores are inflated")
    return ok


# 2 ---------------------------------------------------------------------------------------------
def history_report(name, path):
    h = pd.DataFrame(json.load(open(path)))
    b, last = int(h.val_dice.idxmax()), h.iloc[-1]
    gap = last.train_dice - last.val_dice
    rise = 100 * (last.val_loss - h.val_loss.min()) / h.val_loss.min()
    flags = []
    if gap > 0.02: flags.append(f"train Dice exceeds val Dice by {gap:.3f} (> 0.02)")
    if rise > 10 and last.train_loss < h.train_loss.iloc[int(h.val_loss.idxmin())]:
        flags.append(f"val loss is {rise:.0f} % above its minimum while train loss keeps falling")
    print(f"    {name:<22} epochs {len(h):>2} | best val Dice {h.val_dice.max():.4f} @ epoch {b + 1} | last: train {last.train_dice:.4f} "
          f"val {last.val_dice:.4f} (gap {gap:+.4f}) | val loss vs its min {rise:+.1f} %  ->  "
          + ("OVERFITTING SIGNS: " + "; ".join(flags) if flags else "no overfitting signs"))


# 3 ---------------------------------------------------------------------------------------------
def split_dice(name, args, splits, device):
    import torch
    from torch.utils.data import DataLoader
    from data import HC18Dataset, get_eval_transforms
    from utils import load_model
    model, ck = load_model(Path(args.runs) / name / "best.pt", device)
    out = {}
    for split in ("train", "val", "test"):
        ds = HC18Dataset(args.root, splits[split], get_eval_transforms(), in_channels=ck["model_kwargs"]["in_channels"])
        d = []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=16, num_workers=2):
                x, y = b["image"].to(device), b["mask"].to(device)
                p = (torch.sigmoid(model(x)) > 0.5).float()
                d += ((2 * (p * y).sum((1, 2, 3)) + 1e-6) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1e-6)).cpu().tolist()
        out[split] = np.array(d)
    return out


# 4 ---------------------------------------------------------------------------------------------
def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", nargs="+", default=["unet", "attunet"])
    ap.add_argument("--skip-dice", action="store_true", help="skip step 3 (no PyTorch / data needed then)")
    a = ap.parse_args()
    splits = json.load(open(Path(a.root) / "splits.json"))
    leakage_check(splits)

    print("\n[2] Training history (from history.json)")
    for m in a.models:
        p = Path(a.runs) / m / "history.json"
        history_report(m, p) if p.exists() else print(f"    {m}: no history.json")

    if not a.skip_dice:
        from utils import get_device
        print("\n[3] Dice on train / val / test images (best checkpoint, no augmentation, resized resolution)")
        print(f"    {'model':<22}{'train':>9}{'val':>9}{'test':>9}   train-test gap")
        for m in a.models:
            d = split_dice(m, a, splits, get_device())
            print(f"    {m:<22}{d['train'].mean():>9.4f}{d['val'].mean():>9.4f}{d['test'].mean():>9.4f}   {d['train'].mean() - d['test'].mean():+.4f}")

    print("\n[4] Uncertainty on the test set (bootstrap 95 % CI over test images)")
    T = {m: pd.read_csv(Path(a.results) / f"per_image_{m}.csv") for m in a.models if (Path(a.results) / f"per_image_{m}.csv").exists()}
    for m, d in T.items():
        r = [boot_ci(d[k]) for k in ("dice", "hc_abs_err_mm")]
        print(f"    {m:<22} Dice {r[0][0]:.4f} [{r[0][1]:.4f}, {r[0][2]:.4f}]   HC error {r[1][0]:.2f} mm [{r[1][1]:.2f}, {r[1][2]:.2f}]")
    names = list(T)
    print("    Paired differences (A - B on the same images; a CI that includes 0 means no clear difference):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            mg = T[names[i]].merge(T[names[j]], on="filename", suffixes=("_a", "_b"))
            for k, lab in (("dice", "Dice"), ("hc_abs_err_mm", "HC err (mm)")):
                mu, lo, hi = boot_ci(mg[k + "_a"] - mg[k + "_b"])
                print(f"    {names[i]} - {names[j]}  {lab:<12} {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]" + ("   <- clear difference" if lo > 0 or hi < 0 else ""))


if __name__ == "__main__":
    main()
