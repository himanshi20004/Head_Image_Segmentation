"""
Phase 4 - Training loop (AdamW + CosineAnnealingLR + grad clipping + AMP + early stopping + best ckpt).
 
    python train.py --root data/HC18 --models unet attunet --epochs 60 --out runs
"""
import argparse
import json
import time
from pathlib import Path
 
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
 
from data import HC18Dataset, get_eval_transforms, get_train_transforms, load_splits, worker_init_fn
try:  # the extra losses exist only in the newer losses.py; unet / attunet / resnet models do not need them
    from losses import AdvancedLoss, BCEDiceLoss, HybridLoss
except ImportError:
    from losses import BCEDiceLoss
    AdvancedLoss = HybridLoss = None
from models2 import build_model, count_parameters
from utils import get_device, seed_everything
 
 
def batch_dice_sum(logits, masks, thr=0.5, eps=1e-6):
    pred = (torch.sigmoid(logits.float()) > thr).float()
    inter = (pred * masks).sum((1, 2, 3))
    denom = pred.sum((1, 2, 3)) + masks.sum((1, 2, 3))
    return ((2 * inter + eps) / (denom + eps)).sum().item()
 
 
def run_epoch(model, loader, criterion, device, use_amp, optimizer=None, scaler=None, clip=1.0, desc="",
              adv_criterion=None):
    train = optimizer is not None
    model.train(train)
    loss_sum = dice_sum = n = 0
    with torch.set_grad_enabled(train):
        for b in tqdm(loader, desc=desc, leave=False):
            x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            logits = out["seg"] if isinstance(out, dict) else out
            primary = criterion(logits, y)  # BCE+Dice on the main output: identical for ALL models -> comparable curves
            loss = adv_criterion(out, y) if (train and isinstance(out, dict) and adv_criterion) else primary
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)  # so clipping sees true gradient magnitudes
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
            bs = x.size(0)
            loss_sum += primary.item() * bs
            dice_sum += batch_dice_sum(logits.detach(), y)
            n += bs
    return loss_sum / n, dice_sum / n
 
 
def train_one(name, args, splits, device):
    seed_everything(args.seed)
    kw = dict(in_channels=args.in_channels, n_classes=1, base_filters=args.base_filters)
    model = build_model(name, **kw).to(device)
    print(f"\n=== {name}: {count_parameters(model) / 1e6:.2f}M parameters ===")
 
    mk = lambda split, tf: HC18Dataset(args.root, splits[split], tf, in_channels=args.in_channels)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(mk("train", get_train_transforms()), args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.workers, pin_memory=(device.type == "cuda"), worker_init_fn=worker_init_fn, generator=g)
    val_dl = DataLoader(mk("val", get_eval_transforms()), args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"))
 
    criterion = BCEDiceLoss(args.w_bce, args.w_dice)
    adv_criterion = None  # extra training loss, used only by models that return a dict (advunet, hatunet)
    if AdvancedLoss is not None:
        adv_criterion = (HybridLoss(args.w_shape) if name.startswith("hatunet")
                         else AdvancedLoss(args.w_aux, args.w_edge, args.w_ell))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    eta_min = args.lr * 1e-2  # the scheduler is created below, after the optional resume step
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
 
    out = Path(args.out) / (args.tag or name)
    out.mkdir(parents=True, exist_ok=True)
    history, best, bad, start = [], -1.0, 0, 1
    if args.resume:  # continue from <out>/<name>/best.pt + history.json with a WARM RESTART of the lr
        history = json.load(open(out / "history.json"))
        b = max(range(len(history)), key=lambda i: history[i]["val_dice"])
        history, best, start = history[:b + 1], history[b]["val_dice"], b + 2
        model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["state_dict"])
        for g in opt.param_groups:
            g["lr"] = args.resume_lr  # optimizer moments are not stored in best.pt, so they restart from zero
        print(f"[{name}] resuming after epoch {b + 1} (val Dice {best:.4f}); cosine restart from lr {args.resume_lr:g}")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs - start + 1, 1), eta_min=eta_min)
    for ep in range(start, args.epochs + 1):
        t0 = time.time()
        tl, td = run_epoch(model, train_dl, criterion, device, use_amp, opt, scaler, args.clip, f"{name} train {ep}", adv_criterion)
        vl, vd = run_epoch(model, val_dl, criterion, device, use_amp, desc=f"{name} val {ep}")
        lr = opt.param_groups[0]["lr"]
        sched.step()
        history.append(dict(epoch=ep, train_loss=tl, train_dice=td, val_loss=vl, val_dice=vd, lr=lr))
        print(f"[{name}] ep {ep:3d}/{args.epochs} | train loss {tl:.4f} dice {td:.4f} | "
              f"val loss {vl:.4f} dice {vd:.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
        json.dump(history, open(out / "history.json", "w"), indent=1)
 
        if vd > best + args.min_delta:
            best, bad = vd, 0
            torch.save(dict(model_name=name, model_kwargs=kw, state_dict=model.state_dict(),
                            epoch=ep, val_dice=vd, args=vars(args)), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{name}] early stopping at epoch {ep} (best val Dice {best:.4f})")
                break
    print(f"[{name}] done. best val Dice = {best:.4f}")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--models", nargs="+", default=["unet", "attunet"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--w-bce", type=float, default=0.5)
    ap.add_argument("--w-dice", type=float, default=0.5)
    ap.add_argument("--w-aux", type=float, default=0.3, help="deep-supervision weight (advunet)")
    ap.add_argument("--w-edge", type=float, default=0.3, help="boundary-head weight (advunet)")
    ap.add_argument("--w-ell", type=float, default=0.1, help="ellipse-moment loss weight (advunet)")
    ap.add_argument("--w-shape", type=float, default=0.1, help="ellipse-regression weight (hatunet)")
    ap.add_argument("--resume", action="store_true", help="continue an existing run in --out/<model> up to --epochs")
    ap.add_argument("--resume-lr", type=float, default=1e-4, help="starting lr of the warm restart when resuming")
    ap.add_argument("--tag", default=None, help="output folder name (single model only), for ablations")
    ap.add_argument("--in-channels", type=int, default=1, choices=[1, 3])
    ap.add_argument("--base-filters", type=int, default=64)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()
 
    assert not (args.tag and len(args.models) > 1), "--tag needs exactly one model"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    splits = load_splits(args.root)
    for name in args.models:
        train_one(name, args, splits, device)
 
 
if __name__ == "__main__":
    main()
