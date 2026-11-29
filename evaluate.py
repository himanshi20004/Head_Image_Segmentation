"""
Phase 5 - test-set evaluation of all trained models.

    python evaluate.py --root data/HC18 --runs runs --out results --models unet attunet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import HC18Dataset, get_eval_transforms, load_splits
from metrics import compute_all, postprocess
from utils import get_device, load_model, predict_full_res

METRICS = ["dice", "iou", "hd95_mm", "hc_abs_err_mm", "hc_pct_err", "bpd_abs_err_mm"]


def evaluate_model(name, args, splits, device):
    model, ck = load_model(Path(args.runs) / name / "best.pt", device)
    ds = HC18Dataset(args.root, splits["test"], get_eval_transforms(),
                     in_channels=ck["model_kwargs"]["in_channels"], with_meta=True)
    rows = []
    for b in tqdm(DataLoader(ds, batch_size=1, num_workers=2), desc=f"eval {name}"):
        H, W = b["orig_hw"][0].tolist()
        pred = predict_full_res(model, b["image"], (H, W), device, tta_flip=args.tta)
        if not args.no_postprocess:
            pred = postprocess(pred)
        gt = b["mask_full"][0, 0].numpy().astype(bool)
        m = compute_all(pred, gt, float(b["pixel_size"][0]), float(b["hc_gt"][0]))
        m["filename"] = b["name"][0]
        rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out) / f"per_image_{name}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+", default=["unet", "attunet"])
    ap.add_argument("--tta", action="store_true", help="horizontal-flip test-time augmentation")
    ap.add_argument("--no-postprocess", action="store_true")
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    device, splits = get_device(), load_splits(args.root)
    dfs = {n: evaluate_model(n, args, splits, device) for n in args.models}

    summary = {n: {m: dict(mean=float(np.nanmean(d[m])), std=float(np.nanstd(d[m])),
                           median=float(np.nanmedian(d[m]))) for m in METRICS}
               | {"n_test": len(d), "n_ellipse_fit_failures": int(d["hc_pred_mm"].isna().sum())}
               for n, d in dfs.items()}

    # paired Wilcoxon signed-rank test (same test images for both models)
    if len(args.models) == 2:
        a, b = (dfs[n] for n in args.models)
        tests = {}
        for m in ["dice", "hd95_mm", "hc_abs_err_mm"]:
            ok = a[m].notna() & b[m].notna()
            try:
                tests[m] = float(wilcoxon(a[m][ok], b[m][ok]).pvalue)
            except ValueError:
                tests[m] = float("nan")
        summary["wilcoxon_p"] = {"models": args.models, **tests}

    json.dump(summary, open(Path(args.out) / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
