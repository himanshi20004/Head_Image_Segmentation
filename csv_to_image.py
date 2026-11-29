import argparse
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
NAMES = {
    "unet": "Baseline U-Net", 
    "attunet": "Attention U-Net", 
    "attresunet": "Attention ResUNet",
    "resnet_attunet": "ResNet Attention U-Net",
    "trans_resnet_attunet": "Trans-ResNet Attention U-Net"
}

COL = {
    "unet": "#2563EB", 
    "attunet": "#EA580C", 
    "attresunet": "#16A34A",
    "resnet_attunet": "#9333EA",
    "trans_resnet_attunet": "#06B6D4"
}

plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "axes.titleweight": "bold"})
nm = lambda m: NAMES.get(m, m)
 
 
def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", name)
 
 
def label_bars(ax, bars, fmt):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h), ha="center", va="bottom", fontsize=13, fontweight="bold")
 
 
def style_header(t, ncols):
    for j in range(ncols):
        c = t[0, j]; c.set_facecolor("#0F1B2D"); c.get_text().set_color("white"); c.get_text().set_fontweight("bold")
 
 
# 1 --------------------------------------------------------------------------------------
def scorecard(D, out):
    rows = [("Dice ↑", "dice", "{:.4f}", True), ("IoU ↑", "iou", "{:.4f}", True), ("HD95 (mm) ↓", "hd95_mm", "{:.2f}", False),
            ("HC error (mm) ↓", "hc_abs_err_mm", "{:.2f}", False), ("HC error (%) ↓", "hc_pct_err", "{:.2f}", False),
            ("BPD error (mm) ↓", "bpd_abs_err_mm", "{:.2f}", False)]
    ms, cells, best = list(D), [], []
    for lab, k, f, hi in rows:
        mu, sd = [D[m][k].mean() for m in ms], [D[m][k].std() for m in ms]
        cells.append([lab] + [f"{f.format(a)} ± {f.format(b)}" for a, b in zip(mu, sd)])
        best.append(int(np.argmax(mu) if hi else np.argmin(mu)))
    fig, ax = plt.subplots(figsize=(11, 0.85 * len(rows) + 1.6)); ax.axis("off")
    t = ax.table(cellText=cells, colLabels=["Metric"] + [nm(m) for m in ms], loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(15); t.scale(1, 2.3)
    style_header(t, len(ms) + 1)
    for i, b in enumerate(best):
        c = t[i + 1, b + 1]; c.set_facecolor("#C7F0D2"); c.get_text().set_fontweight("bold")
    ax.set_title(f"Test results, mean ± SD over {len(next(iter(D.values())))} images (best in green)", fontsize=16, pad=8)
    save(fig, out, "1_scorecard.png")
 
 
# 2 --------------------------------------------------------------------------------------
def overlap_bars(D, out):
    ms, w = list(D), 0.38
    fig, ax = plt.subplots(figsize=(9, 5.2)); x = np.arange(2)
    for i, m in enumerate(ms):
        b = ax.bar(x + (i - (len(ms) - 1) / 2) * w, [D[m].dice.mean(), D[m].iou.mean()], w, color=COL.get(m), label=nm(m))
        label_bars(ax, b, "{:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(["Dice (DSC)", "IoU"]); ax.set_ylim(0.8, 1.02)
    ax.set_ylabel("score (higher is better)"); ax.legend(loc="lower right")
    ax.set_title("How well the mask overlaps the truth\n(y-axis starts at 0.80)", fontsize=15)
    save(fig, out, "2_overlap_bars.png")
 
 
# 3 --------------------------------------------------------------------------------------
def error_bars(D, out):
    ms = list(D)
    panels = [("Mean HC error (mm)", lambda d: d.hc_abs_err_mm.mean()), ("Median HC error (mm)", lambda d: d.hc_abs_err_mm.median()),
              ("Mean boundary error HD95 (mm)", lambda d: d.hd95_mm.mean())]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, (t, f) in zip(ax, panels):
        b = a.bar([nm(m) for m in ms], [f(D[m]) for m in ms], color=[COL.get(m) for m in ms], width=0.55)
        label_bars(a, b, "{:.2f}"); a.set_title(t, fontsize=14); a.set_ylabel("millimetres (lower is better)")
        a.tick_params(axis="x", labelsize=12)
    save(fig, out, "3_error_bars.png")
 
 
# 4 --------------------------------------------------------------------------------------
def bands(D, out):
    specs = [("dice", [0, .90, .95, .97, 1.0001], ["Poor  < 0.90", "Fair  0.90–0.95", "Good  0.95–0.97", "Excellent  ≥ 0.97"],
              ["#DC2626", "#F59E0B", "#84CC16", "#16A34A"], "Mask quality (Dice per image)"),
             ("hc_abs_err_mm", [0, 2, 5, np.inf], ["< 2 mm", "2–5 mm", "≥ 5 mm"], ["#16A34A", "#F59E0B", "#DC2626"],
              "Head-circumference error per image")]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.2))
    for a, (k, bins, labs, cols, title) in zip(ax, specs):
        for r, m in enumerate(D):
            share = pd.cut(D[m][k], bins, labels=labs, right=False).value_counts(normalize=True).reindex(labs).fillna(0) * 100
            left = 0
            for l, c, v in zip(labs, cols, share):
                a.barh(r, v, left=left, color=c, label=l if r == 0 else None, edgecolor="white")
                if v >= 4: a.text(left + v / 2, r, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=14)
                left += v
        a.set_yticks(range(len(D))); a.set_yticklabels([nm(m) for m in D]); a.invert_yaxis(); a.set_xlim(0, 100)
        a.set_xlabel("% of test images"); a.set_title(title, fontsize=15)
        a.legend(ncol=len(labs), loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=12)
    save(fig, out, "4_quality_bands.png")
 
 
# 5 --------------------------------------------------------------------------------------
def hc_scatter(D, out):
    ms = list(D)
    lo = min(d.hc_gt_mm.min() for d in D.values()) * 0.9; hi = max(d.hc_gt_mm.max() for d in D.values()) * 1.05
    fig, ax = plt.subplots(1, len(ms), figsize=(6.4 * len(ms), 5.8), squeeze=False)
    for a, m in zip(ax[0], ms):
        d = D[m].dropna(subset=["hc_pred_mm"])
        a.scatter(d.hc_gt_mm, d.hc_pred_mm, s=30, alpha=.65, color=COL.get(m))
        a.plot([lo, hi], [lo, hi], "k--", lw=1.6)
        a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Clinical head circumference (mm)", ylabel="Predicted head circumference (mm)")
        a.set_title(nm(m)); a.set_aspect("equal")
        a.text(0.04, 0.95, f"mean error {d.hc_abs_err_mm.mean():.2f} mm\ncorrelation r = {np.corrcoef(d.hc_gt_mm, d.hc_pred_mm)[0, 1]:.4f}",
               transform=a.transAxes, va="top", fontsize=13, bbox=dict(fc="white", ec="#CBD5E1"))
    save(fig, out, "5_hc_pred_vs_clinical.png")
 
 
# 6 --------------------------------------------------------------------------------------
def paired(D, out):
    if len(D) < 2: return
    A, B = list(D)[:2]
    m = D[A].merge(D[B], on="filename", suffixes=("_a", "_b"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.8))
    for a, (col, title, high) in zip(ax, [("dice", "Dice per image (higher is better)", True), ("hc_abs_err_mm", "HC error per image, mm (lower is better)", False)]):
        x, y = m[col + "_a"], m[col + "_b"]; lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        a.scatter(x, y, s=28, alpha=.65, color="#475569"); a.plot([lo, hi], [lo, hi], "k--", lw=1.6)
        win = int((y > x).sum() if high else (y < x).sum())
        a.set(xlabel=nm(A), ylabel=nm(B)); a.set_title(title, fontsize=14)
        a.text(0.04, 0.95, f"{nm(B)} is better\non {win} of {len(m)} images", transform=a.transAxes, va="top", fontsize=13,
               bbox=dict(fc="white", ec="#CBD5E1"))
    save(fig, out, "6_paired_models.png")
 
 
# 7 --------------------------------------------------------------------------------------
def by_size(D, out):
    bins, labs = [0, 100, 200, 300, 1000], ["< 100", "100–200", "200–300", "> 300"]
    ref = D[next(iter(D))]; n = pd.cut(ref.hc_gt_mm, bins, labels=labs).value_counts().reindex(labs).fillna(0).astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2)); x, w = np.arange(4), 0.38
    for a, (col, yl, fmt) in zip(ax, [("hc_abs_err_mm", "Mean HC error (mm), lower is better", "{:.1f}"), ("dice", "Mean Dice, higher is better", "{:.3f}")]):
        for i, m in enumerate(D):
            g = D[m].groupby(pd.cut(D[m].hc_gt_mm, bins, labels=labs), observed=False)[col].mean().reindex(labs)
            label_bars(a, a.bar(x + (i - (len(D) - 1) / 2) * w, g.values, w, color=COL.get(m), label=nm(m)), fmt)
        a.set_xticks(x); a.set_xticklabels([f"{l} mm\n(n={n[l]})" for l in labs]); a.set_ylabel(yl, fontsize=12)
        a.set_xlabel("clinical head circumference")
    ax[1].set_ylim(0.9, 1.0); ax[0].legend(fontsize=12)
    fig.suptitle("Does head size matter?", fontsize=16, fontweight="bold")
    save(fig, out, "7_by_head_size.png")
 
 
# 8 --------------------------------------------------------------------------------------
def worst(D, out):
    fig, axes = plt.subplots(len(D), 1, figsize=(10, 3.5 * len(D)), squeeze=False)
    for a, m in zip(axes[:, 0], D):
        w = D[m].nsmallest(5, "dice")
        cells = [[r.filename, f"{r.dice:.3f}", f"{r.hc_abs_err_mm:.1f}", f"{r.hd95_mm:.1f}"] for r in w.itertuples()]
        a.axis("off")
        t = a.table(cellText=cells, colLabels=["Image", "Dice", "HC error (mm)", "HD95 (mm)"], loc="center", cellLoc="center")
        t.auto_set_font_size(False); t.set_fontsize(14); t.scale(1, 2.0); style_header(t, 4)
        a.set_title(f"{nm(m)}: 5 hardest test images", fontsize=15)
    save(fig, out, "8_worst_cases.png")
 
 
def run_all(D, out):
    Path(out).mkdir(parents=True, exist_ok=True)
    for f in (scorecard, overlap_bars, error_bars, bands, hc_scatter, paired, by_size, worst):
        f(D, out)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="slides_figures")
    ap.add_argument("--models", nargs="+", default=["unet", "attunet", "resnet_attunet", "trans_resnet_attunet"])
    ap.add_argument("--mode", choices=["separate", "combined", "both"], default="separate",
                    help="separate: one folder of pictures per model (default); combined: both models in the same pictures; both: all of them")
    a = ap.parse_args()
    D = {m: pd.read_csv(Path(a.results) / f"per_image_{m}.csv") for m in a.models}
    if a.mode in ("separate", "both"):
        for m, d in D.items():  # each model on its own: <out>/<model>/1_scorecard.png ...
            print(f"--- {nm(m)} -> {Path(a.out) / m}")
            run_all({m: d}, Path(a.out) / m)
    if a.mode in ("combined", "both"):
        print(f"--- both models together -> {Path(a.out) / 'combined'}")
        run_all(D, Path(a.out) / "combined")
 
 
if __name__ == "__main__":
    main()