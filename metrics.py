"""Phase 5 - segmentation + clinical metrics (all computed at ORIGINAL image resolution)."""
import cv2
import numpy as np
from scipy import ndimage as ndi


def dice_score(p, g, eps=1e-7):
    return float((2 * (p & g).sum() + eps) / (p.sum() + g.sum() + eps))


def iou_score(p, g, eps=1e-7):
    return float(((p & g).sum() + eps) / ((p | g).sum() + eps))


def _surface(m):
    return m & ~ndi.binary_erosion(m)


def hd95(pred, gt, spacing=1.0):
    """Symmetric 95th-percentile Hausdorff distance between boundaries, in mm if spacing=mm/px."""
    if not pred.any() or not gt.any():
        return float("nan")
    sp, sg = _surface(pred), _surface(gt)
    d_p_to_g = ndi.distance_transform_edt(~sg)[sp]
    d_g_to_p = ndi.distance_transform_edt(~sp)[sg]
    return float(np.percentile(np.concatenate([d_p_to_g, d_g_to_p]), 95)) * spacing


def keep_largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    return lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def postprocess(mask):
    """Largest connected component + hole filling (removes spurious speckle blobs)."""
    return ndi.binary_fill_holes(keep_largest_component(mask)) if mask.any() else mask.astype(bool)


def fit_ellipse(mask):
    """Least-squares ellipse fit (cv2.fitEllipse) to the largest external contour.
    Returns semi-axes a >= b (pixels) or None."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return None
    (_, _), (d1, d2), _ = cv2.fitEllipse(c)
    return max(d1, d2) / 2.0, min(d1, d2) / 2.0


def ellipse_circumference(a, b):
    """Ramanujan's second approximation (error ~1e-9 relative for head-like eccentricities)."""
    h = ((a - b) / (a + b)) ** 2
    return float(np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))


def compute_all(pred, gt, pixel_size, hc_gt_csv):
    """pred, gt: bool (H,W) at original resolution. pixel_size: mm/px. hc_gt_csv: clinical HC in mm.
    BPD is approximated by the ellipse MINOR axis (outer-to-outer), since HC18 provides no BPD labels;
    its 'ground truth' is the minor axis of the ellipse fitted to the GT mask."""
    nan = float("nan")
    ep, eg = fit_ellipse(pred), fit_ellipse(gt)
    hc_p = ellipse_circumference(*ep) * pixel_size if ep else nan
    hc_g_fit = ellipse_circumference(*eg) * pixel_size if eg else nan
    bpd_p = 2 * ep[1] * pixel_size if ep else nan
    bpd_g = 2 * eg[1] * pixel_size if eg else nan
    return dict(
        dice=dice_score(pred, gt), iou=iou_score(pred, gt), hd95_mm=hd95(pred, gt, pixel_size),
        hc_pred_mm=hc_p, hc_gt_mm=hc_gt_csv, hc_gt_fit_mm=hc_g_fit,
        hc_abs_err_mm=abs(hc_p - hc_gt_csv), hc_pct_err=100 * abs(hc_p - hc_gt_csv) / hc_gt_csv,
        bpd_pred_mm=bpd_p, bpd_gt_mm=bpd_g, bpd_abs_err_mm=abs(bpd_p - bpd_g),
    )
