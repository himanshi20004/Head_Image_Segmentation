"""
Phase 2 + 3 - Baseline U-Net and Attention U-Net (optionally residual -> Attention ResUNet).
All models output raw LOGITS (use BCEWithLogits / sigmoid outside).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2, with optional residual shortcut (ResUNet-style)."""

    def __init__(self, in_ch, out_ch, residual=False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
                         if residual else None)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.block(x)
        if self.shortcut is not None:
            y = y + self.shortcut(x)
        return self.act(y)


class Down(nn.Sequential):
    def __init__(self, in_ch, out_ch, residual=False):
        super().__init__(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch, residual))


def _upsampler(in_ch, bilinear):
    """Halves channels, doubles resolution."""
    if bilinear:
        return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                             nn.Conv2d(in_ch, in_ch // 2, 1))
    return nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)


def _pad_to(x, ref):
    dh, dw = ref.size(2) - x.size(2), ref.size(3) - x.size(3)
    return F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2]) if (dh or dw) else x


class Up(nn.Module):
    """Upsample -> concat skip -> DoubleConv. (standard U-Net decoder block)"""

    def __init__(self, in_ch, out_ch, bilinear=False, residual=False):
        super().__init__()
        self.up = _upsampler(in_ch, bilinear)
        self.conv = DoubleConv(in_ch, out_ch, residual)  # (in_ch/2 skip) + (in_ch/2 up)

    def forward(self, x, skip):
        x = _pad_to(self.up(x), skip)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """Standard 2D U-Net (Ronneberger et al. 2015) with BatchNorm."""

    def __init__(self, in_channels=1, n_classes=1, base_filters=64, depth=4, bilinear=False):
        super().__init__()
        f = [base_filters * 2 ** i for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, f[0])
        self.downs = nn.ModuleList(Down(f[i], f[i + 1]) for i in range(depth))
        self.ups = nn.ModuleList(Up(f[i + 1], f[i], bilinear) for i in reversed(range(depth)))
        self.outc = nn.Conv2d(f[0], n_classes, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        x = skips.pop()
        for up in self.ups:
            x = up(x, skips.pop())
        return self.outc(x)


# ----------------------------------------------------------------------------- Attention U-Net
class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018).
    psi = sigmoid( conv1x1( ReLU( W_g g + W_x x ) ) ) in [0,1]^(HxW);  out = x * psi
    g: gating signal from the decoder (coarser, semantically rich)
    x: encoder skip features (fine, spatially precise, but contain speckle/shadow clutter)
    Here g is the already-upsampled decoder feature so both share resolution (common simplification)."""

    def __init__(self, f_g, f_x, f_int):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.wx = nn.Sequential(nn.Conv2d(f_x, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        a = self.psi(self.relu(self.wg(g) + self.wx(x)))
        return x * a, a


class AttUp(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=False, residual=False):
        super().__init__()
        self.up = _upsampler(in_ch, bilinear)
        self.gate = AttentionGate(in_ch // 2, in_ch // 2, max(in_ch // 4, 1))
        self.conv = DoubleConv(in_ch, out_ch, residual)

    def forward(self, x, skip):
        g = _pad_to(self.up(x), skip)
        skip, att = self.gate(g, skip)
        return self.conv(torch.cat([skip, g], dim=1)), att


class AttentionUNet(nn.Module):
    """Attention U-Net. residual=True gives an Attention-ResUNet (residual DoubleConv blocks)."""

    def __init__(self, in_channels=1, n_classes=1, base_filters=64, depth=4, bilinear=False, residual=False):
        super().__init__()
        f = [base_filters * 2 ** i for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, f[0], residual)
        self.downs = nn.ModuleList(Down(f[i], f[i + 1], residual) for i in range(depth))
        self.ups = nn.ModuleList(AttUp(f[i + 1], f[i], bilinear, residual) for i in reversed(range(depth)))
        self.outc = nn.Conv2d(f[0], n_classes, 1)

    def forward(self, x, return_attention=False):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        x, atts = skips.pop(), []
        for up in self.ups:
            x, a = up(x, skips.pop())
            atts.append(a)
        out = self.outc(x)
        return (out, atts) if return_attention else out


# ----------------------------------------------------------------------------- factory
MODEL_REGISTRY = {
    "unet": lambda **kw: UNet(**kw),
    "attunet": lambda **kw: AttentionUNet(**kw),
    "attresunet": lambda **kw: AttentionUNet(residual=True, **kw),
}


def build_model(name, **kwargs):
    return MODEL_REGISTRY[name](**kwargs)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(2, 1, 256, 384)
    for n in MODEL_REGISTRY:
        m = build_model(n, in_channels=1, n_classes=1, base_filters=64)
        print(n, tuple(m(x).shape), f"{count_parameters(m) / 1e6:.2f}M params")
