"""
Fetal Head Extractor (two pages):
  Page 1  Home      process overview picture + short explanation + "Start analysis" button
  Page 2  Analyze   upload an ultrasound image -> extracted fetal head, outline, processing steps, head circumference

Supports:
  - ONNX mode: lightweight inference via onnxruntime + model.onnx (fits Render 512 MB free tier)
  - PyTorch mode: when best.pt (or CKPT env var) is present alongside torch/torchvision
  - Demo mode: lightweight OpenCV preview when no model file is present
"""
import base64
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))

import cv2
import gradio as gr
import numpy as np

from metrics import ellipse_circumference, postprocess

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    ort = None
    HAS_ORT = False

try:
    import torch
    import torch.nn.functional as F
    from models2 import build_model
    HAS_TORCH = True
except ImportError:
    torch = None
    F = None
    build_model = None
    HAS_TORCH = False


def find_onnx():
    cands = [os.environ.get("ONNX_MODEL"), os.path.join(HERE, "model.onnx")]
    for c in cands:
        if c and os.path.exists(c):
            print("Using ONNX model:", c)
            return c
    return None


def find_ckpt():
    """CKPT variable, else best.pt next to app.py, else the best checkpoint found in the project folder."""
    cands = [os.environ.get("CKPT"), os.path.join(HERE, "best.pt")] + [
        os.path.join(os.path.dirname(HERE), "runs", m, "best.pt")
        for m in ("trans_resnet_attunet", "resnet_attunet", "attunet", "unet")
    ]
    for c in cands:
        if c and os.path.exists(c):
            print("Using checkpoint:", c)
            return c
    return None


ONNX_PATH = find_onnx()
CKPT = find_ckpt()
H, W = 256, 384                            # input size used for training
DEV = torch.device("cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu") if HAS_TORCH else None


def load_backend():
    if ONNX_PATH and HAS_ORT:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        sess = ort.InferenceSession(ONNX_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
        return ("onnx", sess, "trans_resnet_attunet")
    if CKPT and HAS_TORCH:
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        kw = dict(ck["model_kwargs"])
        if ck["model_name"] in ("resnet_attunet", "trans_resnet_attunet"):
            kw["pretrained"] = False  # the weights come from the checkpoint, no ImageNet download needed
        model = build_model(ck["model_name"], **kw)
        model.load_state_dict(ck["state_dict"])
        return ("torch", model.to(DEV).eval(), ck["model_name"])
    return ("demo", None, "demo")


BACKEND, MODEL, MODEL_NAME = load_backend()
IS_DEMO = BACKEND == "demo"
PRETTY = {
    "unet": "U-Net",
    "attunet": "Attention U-Net",
    "resnet_attunet": "ResNet-34 Attention U-Net",
    "trans_resnet_attunet": "ResNet-34 Attention U-Net with Transformer",
    "demo": "UI Demo Mode (no checkpoint loaded)",
}.get(MODEL_NAME, MODEL_NAME)


def predict_mask(gray):
    """gray uint8 (h0, w0) -> boolean head mask at the original resolution."""
    h0, w0 = gray.shape
    if BACKEND == "onnx":
        x = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = ((x / 255.0 - 0.5) / 0.5)[None, None, :, :]
        logits = MODEL.run(None, {"input": x})[0][0, 0]
        logits = cv2.resize(logits, (w0, h0), interpolation=cv2.INTER_LINEAR)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return postprocess(prob > 0.5)

    if BACKEND == "torch":
        x = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = torch.from_numpy((x / 255.0 - 0.5) / 0.5)[None, None].to(DEV)
        with torch.no_grad():
            logits = F.interpolate(MODEL(x), size=(h0, w0), mode="bilinear", align_corners=False)
            return postprocess((torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy())

    # Lightweight OpenCV fallback for UI-only hosting without a model file
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = postprocess(th > 0)
    if mask.sum() < 0.02 * h0 * w0:
        yy, xx = np.ogrid[:h0, :w0]
        mask = ((xx - w0 / 2) / (0.28 * w0)) ** 2 + ((yy - h0 / 2) / (0.24 * h0)) ** 2 <= 1.0
    return mask


# ----------------------------------------------------------------------------- results
PLACEHOLDER = '<div class="hint">Upload an image and press <b>Extract fetal head</b>. The measurements appear here.</div>'


def cards(items, note=""):
    html = '<div class="cards">' + "".join(
        f'<div class="card{" main" if i == 0 else ""}"><div class="v">{v}</div><div class="l">{l}</div></div>' for i, (l, v) in enumerate(items)) + "</div>"
    return html + (f'<div class="hint">{note}</div>' if note else "")


def steps_strip(gray, mask, extracted):
    """One picture with the processing stages: original | model input | predicted mask | extracted head."""
    h = 300
    small = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR)
    panels = [("1 Original", gray), ("2 Model input (256x384)", small), ("3 Predicted mask", (mask * 255).astype(np.uint8)), ("4 Extracted head", extracted)]
    out = []
    for title, im in panels:
        p = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        p = cv2.resize(p, (max(1, int(p.shape[1] * h / p.shape[0])), h))
        canvas = np.full((h + 44, p.shape[1] + 12, 3), 255, np.uint8)
        canvas[36:36 + h, 6:6 + p.shape[1]] = p
        cv2.putText(canvas, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (21, 53, 95), 2, cv2.LINE_AA)
        out.append(canvas)
    return np.hstack(out)


def process(img, pixel_size):
    if img is None:
        raise gr.Error("Please upload an ultrasound image first.")
    img = np.asarray(img)
    gray = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    gray = gray.astype(np.uint8)
    scale = 1600 / max(gray.shape)
    if scale < 1:  # protect the server from huge uploads
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    mask = predict_mask(gray)
    if not mask.any():
        raise gr.Error("No fetal head was found. Please use a 2D ultrasound image of the fetal head (standard measurement plane).")

    extracted = np.full_like(gray, 255)          # white background ...
    extracted[mask] = gray[mask]                 # ... real ultrasound pixels inside the head only
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(overlay, [c], -1, (0, 200, 0), 2)

    demo_note = " <b>(UI Demo Mode: add model.onnx or best.pt for real AI predictions.)</b>" if IS_DEMO else ""
    result = cards([("Measurements", "n/a")], "The head outline was too small for an ellipse fit." + demo_note)
    if len(c) >= 5:
        ell = cv2.fitEllipse(c)
        cv2.ellipse(overlay, ell, (255, 0, 0), 2)
        a, b = max(ell[1]) / 2, min(ell[1]) / 2
        hc_px = ellipse_circumference(a, b)
        if pixel_size and pixel_size > 0:
            k = pixel_size / scale if scale < 1 else pixel_size  # mm per pixel of the processed image
            result = cards([("Head circumference", f"{hc_px * k:.1f} mm"), ("Length (major axis)", f"{2 * a * k:.1f} mm"),
                            ("Width (minor axis, ≈ BPD)", f"{2 * b * k:.1f} mm")], demo_note)
        else:
            result = cards([("Circumference", f"{hc_px:.0f} px"), ("Length (major axis)", f"{2 * a:.0f} px"), ("Width (minor axis)", f"{2 * b:.0f} px")],
                           "Enter the pixel size (mm per pixel) of your image to get the head circumference in millimetres." + demo_note)
    return cv2.cvtColor(extracted, cv2.COLOR_GRAY2RGB), overlay, steps_strip(gray, mask, extracted), result


# ----------------------------------------------------------------------------- look and feel (light theme)
THEME = gr.themes.Soft(primary_hue=gr.themes.colors.blue, secondary_hue=gr.themes.colors.sky, neutral_hue=gr.themes.colors.slate,
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])
CSS = """
.gradio-container {background:#f4f8fd !important; max-width:1240px !important; margin:auto !important;}
#hero {background:linear-gradient(135deg,#e6f0ff 0%,#f2f9ff 100%); border:1px solid #d3e3f8; border-radius:18px; padding:30px 36px; margin-bottom:6px;}
#hero h1 {color:#15355f; font-size:2.1rem; font-weight:700; margin:0 0 6px 0;}
#hero p {color:#47617f; font-size:1.02rem; margin:0;}
.overview {background:#f4f8fd; border:1px solid #dbe6f3; border-radius:16px; padding:10px; margin:8px 0;}
.overview img {width:100%; display:block; border-radius:12px;}
.feats {display:flex; gap:14px; flex-wrap:wrap; margin:8px 0 4px 0;}
.feat {flex:1; min-width:220px; background:#ffffff; border:1px solid #dbe6f3; border-radius:14px; padding:16px 20px;}
.feat h3 {color:#15355f; font-size:1.05rem; margin:0 0 6px 0;}
.feat p {color:#5b6b82; font-size:.92rem; margin:0; line-height:1.5;}
.panel {background:#ffffff !important; border:1px solid #dbe6f3 !important; border-radius:16px !important; padding:14px !important;}
.cards {display:flex; gap:14px; flex-wrap:wrap; margin-top:6px;}
.card {flex:1; min-width:150px; background:#ffffff; border:1px solid #dbe6f3; border-radius:14px; padding:16px 18px; text-align:center;}
.card.main {background:#eaf2ff; border-color:#bcd4f7;}
.card .v {color:#1d4ed8; font-size:1.55rem; font-weight:700;}
.card .l {color:#5b6b82; font-size:.85rem; margin-top:2px;}
.hint {color:#5b6b82; font-size:.92rem; padding:10px 4px;}
.pagehead {display:flex; align-items:center; gap:14px; color:#15355f; font-size:1.35rem; font-weight:700; padding:6px 4px;}
#foot {color:#6a7b91; font-size:.85rem; text-align:center; padding:14px 8px 6px 8px; border-top:1px solid #dbe6f3; margin-top:10px;}
footer {display:none !important;}
"""
FORCE_LIGHT = """() => {
  document.body.classList.remove('dark'); document.documentElement.classList.remove('dark');
  const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); }
}"""


def overview_html():
    p = next((q for q in (os.path.join(HERE, "assets", "overview.png"), os.path.join(HERE, "overview.png")) if os.path.exists(q)), "")
    if not p:
        return '<div class="hint">Overview picture missing.</div>'
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    return f'<div class="overview"><img src="data:image/png;base64,{b64}" alt="Process overview from ultrasound image to head circumference"></div>'


HERO = ('<div id="hero"><h1>Fetal Head Extractor</h1>'
        '<p>AI-based segmentation of the fetal head in 2D ultrasound images, with an automatic head-circumference estimate.</p></div>')
FEATS = ('<div class="feats">'
         '<div class="feat"><h3>Input</h3><p>A 2D ultrasound image of the fetal head in the standard measurement plane (PNG or JPG).</p></div>'
         f'<div class="feat"><h3>AI model</h3><p>{PRETTY}, trained on the public HC18 dataset to outline the skull.</p></div>'
         '<div class="feat"><h3>Output</h3><p>The extracted fetal head on a white background, the outline with a fitted ellipse, and the head circumference.</p></div></div>')
FOOT = (f'<div id="foot">Model: {PRETTY}, trained on the public HC18 fetal head dataset. Research prototype, <b>not a medical device</b>; '
        'results can be wrong. Please do not upload images that identify a patient.</div>')

# theme / css are Blocks arguments in most Gradio versions; newer versions take them in launch()
_params = inspect.signature(gr.Blocks.__init__).parameters
block_kw = dict(title="Fetal Head Extractor")
launch_kw = dict(
    share="--share" in sys.argv,
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
)
if "css" in _params:
    block_kw.update(theme=THEME, css=CSS)
    if "js" in _params:
        block_kw["js"] = FORCE_LIGHT
else:
    launch_kw.update(theme=THEME, css=CSS)


def show_analyze():
    return gr.update(visible=False), gr.update(visible=True)


def show_home():
    return gr.update(visible=True), gr.update(visible=False)


with gr.Blocks(**block_kw) as demo:
    # ------------------------------------------------------------- page 1: home / overview
    with gr.Column(visible=True) as home:
        gr.HTML(HERO)
        gr.HTML(overview_html())
        gr.HTML(FEATS)
        start = gr.Button("Start analysis  →", variant="primary", size="lg")

    # ------------------------------------------------------------- page 2: upload and processing
    with gr.Column(visible=False) as analyze:
        with gr.Row():
            back = gr.Button("←  Back to overview", scale=1)
            gr.HTML('<div class="pagehead">Analyze an ultrasound image</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="panel"):
                inp = gr.Image(type="numpy", label="Ultrasound image (2D fetal head)", height=380)
                px = gr.Number(label="Pixel size in mm per pixel (optional)", value=None,
                               info="Needed only for millimetre values. Leave empty to get pixel values.")
                with gr.Row():
                    run = gr.Button("Extract fetal head", variant="primary", scale=3)
                    clear = gr.Button("Clear", scale=1)
            with gr.Column(scale=6, elem_classes="panel"):
                with gr.Tabs():
                    with gr.Tab("Extracted fetal head"):
                        out1 = gr.Image(label="Fetal head on white background", format="png", height=380)
                    with gr.Tab("Outline and ellipse"):
                        out2 = gr.Image(label="Outline (green) and fitted ellipse (red)", format="png", height=380)
                    with gr.Tab("Processing steps"):
                        out3 = gr.Image(label="From the uploaded image to the extracted head", format="png", height=380)
                metrics = gr.HTML(PLACEHOLDER)
    gr.HTML(FOOT)

    start.click(show_analyze, outputs=[home, analyze])
    back.click(show_home, outputs=[home, analyze])
    run.click(process, inputs=[inp, px], outputs=[out1, out2, out3, metrics])
    clear.click(lambda: (None, None, None, None, None, PLACEHOLDER), outputs=[inp, px, out1, out2, out3, metrics])

if __name__ == "__main__":
    demo.launch(**launch_kw)
