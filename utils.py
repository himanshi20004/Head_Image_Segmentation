import random
 
import numpy as np
import torch
import torch.nn.functional as F
 
from models2 import build_model
 
 
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
 
 
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
 
def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["model_name"], **ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck
 
 
@torch.no_grad()
def predict_full_res(model, image, orig_hw, device, thr=0.5, tta_flip=False):
    """image: (1,C,h,w) normalized tensor. Logits are bilinearly upsampled to the ORIGINAL
    resolution (so metrics/ellipse fits use true pixel_size) and thresholded -> bool (H,W)."""
    model.eval()
    image = image.to(device)
    logits = model(image)
    if tta_flip:
        logits = 0.5 * (logits + torch.flip(model(torch.flip(image, [3])), [3]))
    logits = F.interpolate(logits, size=tuple(orig_hw), mode="bilinear", align_corners=False)
    return (torch.sigmoid(logits) > thr)[0, 0].cpu().numpy()
 