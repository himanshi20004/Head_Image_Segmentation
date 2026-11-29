"""
models2.py - two stronger segmentation models that plug into the existing pipeline.

    resnet_attunet        ResNet-34 encoder (ImageNet-pretrained) + attention-gated decoder
    trans_resnet_attunet  the same + a Transformer bottleneck (global shape context)

Both return plain logits (B, 1, H, W) in train and eval mode, so train.py / evaluate.py / visualize.py work unchanged.
They need torchvision (pip install torchvision) and an input size divisible by 32 (256 x 384 is).

Wiring (two one-line edits): in train.py and utils.py use
        from models2 import build_model          # instead of: from models import build_model
models2.build_model knows the new names and falls back to models.py for 'unet', 'attunet', ...

Sanity check (no download needed):   python models2.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import AttentionGate, DoubleConv, _pad_to, count_parameters  # noqa: F401  (re-exported)
from models import build_model as _build_base


# ----------------------------------------------------------------------------- transformer bottleneck
def sincos_2d(h, w, dim, device, dtype):
    """Fixed 2D sine/cosine positional encoding, shape (h*w, dim)."""
    assert dim % 4 == 0
    d = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(d, device=device, dtype=torch.float32) / d))
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    oy, ox = ys.flatten()[:, None] * omega[None], xs.flatten()[:, None] * omega[None]
    return torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], dim=1).to(dtype)


class TransformerBottleneck(nn.Module):
    """Self-attention over the bottleneck tokens (8 x 12 = 96 tokens for a 256 x 384 input).
    Residual connection with a ZERO-initialised output projection: training starts exactly like the
    CNN-only model and the transformer contributes only what proves useful (limits overfitting)."""

    def __init__(self, ch, dim=256, depth=2, heads=8, dropout=0.1):
        super().__init__()
        self.proj_in, self.proj_out = nn.Conv2d(ch, dim, 1), nn.Conv2d(dim, ch, 1)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.proj_in(x).flatten(2).transpose(1, 2)                      # (B, H*W, dim)
        t = t + sincos_2d(H, W, t.size(-1), t.device, t.dtype)
        t = self.norm(self.encoder(t))
        return x + self.proj_out(t.transpose(1, 2).reshape(B, -1, H, W))


# ----------------------------------------------------------------------------- ResNet-34 encoder
class ResNet34Encoder(nn.Module):
    """Returns 5 feature maps for an input of size H x W:
       s1 64 @ H/2,  f1 64 @ H/4,  f2 128 @ H/8,  f3 256 @ H/16,  f4 512 @ H/32."""

    def __init__(self, in_channels=1, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34
        try:
            net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception as e:  # e.g. offline: continue with random weights instead of crashing
            print(f"[models2] could not load ImageNet weights ({e}); using random initialisation")
            net = resnet34(weights=None)
        if in_channels != 3:  # adapt the first conv: sum the RGB filters for a grayscale input
            w = net.conv1.weight.data.sum(1, keepdim=True)
            net.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
            net.conv1.weight.data.copy_(w.repeat(1, in_channels, 1, 1) / in_channels)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.l1, self.l2, self.l3, self.l4 = net.layer1, net.layer2, net.layer3, net.layer4

    def forward(self, x):
        s1 = self.stem(x)
        f1 = self.l1(self.pool(s1))
        f2 = self.l2(f1)
        f3 = self.l3(f2)
        f4 = self.l4(f3)
        return s1, f1, f2, f3, f4


# ----------------------------------------------------------------------------- attention-gated decoder
class AttDecoderBlock(nn.Module):
    """ConvTranspose up-sampling -> attention gate on the skip -> concat -> DoubleConv."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, skip_ch, kernel_size=2, stride=2)
        self.gate = AttentionGate(skip_ch, skip_ch, max(skip_ch // 2, 16))
        self.conv = DoubleConv(2 * skip_ch, out_ch)

    def forward(self, x, skip):
        g = _pad_to(self.up(x), skip)
        skip, att = self.gate(g, skip)
        return self.conv(torch.cat([skip, g], dim=1)), att


class ResAttUNet(nn.Module):
    """ResNet-34 encoder + 5-stage attention-gated decoder (+ optional Transformer bottleneck).
    An extra full-resolution DoubleConv stem gives the decoder a sharp 256 x 384 skip for precise boundaries."""

    def __init__(self, in_channels=1, n_classes=1, base_filters=64, pretrained=True,
                 transformer=False, tf_dim=256, tf_depth=2, tf_heads=8):  # base_filters kept only for API compatibility
        super().__init__()
        self.enc = ResNet34Encoder(in_channels, pretrained)
        self.stem0 = DoubleConv(in_channels, 32)                                   # full-resolution skip
        self.bottleneck = TransformerBottleneck(512, tf_dim, tf_depth, tf_heads) if transformer else None
        self.d4 = AttDecoderBlock(512, 256, 256)   # 8x12   -> 16x24  (skip f3)
        self.d3 = AttDecoderBlock(256, 128, 128)   #        -> 32x48  (skip f2)
        self.d2 = AttDecoderBlock(128, 64, 64)     #        -> 64x96  (skip f1)
        self.d1 = AttDecoderBlock(64, 64, 32)      #        -> 128x192 (skip s1)
        self.d0 = AttDecoderBlock(32, 32, 32)      #        -> 256x384 (skip stem0)
        self.outc = nn.Conv2d(32, n_classes, 1)

    def forward(self, x, return_attention=False):
        s0 = self.stem0(x)
        s1, f1, f2, f3, f4 = self.enc(x)
        if self.bottleneck is not None:
            f4 = self.bottleneck(f4)
        x4, a4 = self.d4(f4, f3)
        x3, a3 = self.d3(x4, f2)
        x2, a2 = self.d2(x3, f1)
        x1, a1 = self.d1(x2, s1)
        x0, a0 = self.d0(x1, s0)
        out = self.outc(x0)
        return (out, [a4, a3, a2, a1, a0]) if return_attention else out


# ----------------------------------------------------------------------------- factory
MODEL2_REGISTRY = {
    "resnet_attunet": lambda **kw: ResAttUNet(**kw),
    "trans_resnet_attunet": lambda **kw: ResAttUNet(**{**dict(transformer=True), **kw}),
}


def build_model(name, **kwargs):
    """Builds the new models, or any model from models.py (unet, attunet, ...)."""
    return MODEL2_REGISTRY[name](**kwargs) if name in MODEL2_REGISTRY else _build_base(name, **kwargs)


if __name__ == "__main__":
    x = torch.randn(2, 1, 256, 384)
    for n in MODEL2_REGISTRY:
        m = build_model(n, in_channels=1, n_classes=1, pretrained=False).eval()  # pretrained=False: no download for the check
        print(n, tuple(m(x).shape), f"{count_parameters(m) / 1e6:.2f}M params")
