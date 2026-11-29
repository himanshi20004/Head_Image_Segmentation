"""
Fetal Head Extractor - Lightweight FastAPI web app for Render Free Tier (512 MB RAM).
Supports:
  - ONNX mode: model.onnx via onnxruntime (lazy-loaded so port binds in <1s)
  - Demo mode: lightweight OpenCV fallback when no model file is present
"""
import base64
import os
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    ort = None
    HAS_ORT = False

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = 256, 384
ONNX_PATH = next(
    (p for p in (os.environ.get("ONNX_MODEL"), os.path.join(HERE, "model.onnx")) if p and os.path.exists(p)),
    None,
)
HAS_MODEL = bool(ONNX_PATH and HAS_ORT)
PRETTY = (
    "ResNet-34 Attention U-Net with Transformer (ONNX)"
    if HAS_MODEL
    else "UI Demo Mode (no model.onnx loaded)"
)

_SESSION = None


def get_session():
    global _SESSION
    if _SESSION is None and HAS_MODEL:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        _SESSION = ort.InferenceSession(ONNX_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSION


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    return lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Pure OpenCV equivalent of scipy.ndimage.binary_fill_holes."""
    m = (mask.astype(np.uint8)) * 255
    h, w = m.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = m
    cv2.floodFill(padded, None, (0, 0), 255)
    holes = cv2.bitwise_not(padded[1:-1, 1:-1])
    return (m | holes) > 0


def postprocess(mask: np.ndarray) -> np.ndarray:
    return fill_holes(keep_largest_component(mask)) if mask.any() else mask.astype(bool)


def ellipse_circumference(a: float, b: float) -> float:
    h = ((a - b) / (a + b)) ** 2
    return float(np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))


def predict_mask(gray: np.ndarray) -> np.ndarray:
    h0, w0 = gray.shape
    sess = get_session()
    if sess is not None:
        x = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = ((x / 255.0 - 0.5) / 0.5)[None, None, :, :]
        logits = sess.run(None, {"input": x})[0][0, 0]
        logits = cv2.resize(logits, (w0, h0), interpolation=cv2.INTER_LINEAR)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return postprocess(prob > 0.5)

    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = postprocess(th > 0)
    if mask.sum() < 0.02 * h0 * w0:
        yy, xx = np.ogrid[:h0, :w0]
        mask = ((xx - w0 / 2) / (0.28 * w0)) ** 2 + ((yy - h0 / 2) / (0.24 * h0)) ** 2 <= 1.0
    return mask


def steps_strip(gray: np.ndarray, mask: np.ndarray, extracted: np.ndarray) -> np.ndarray:
    h = 300
    small = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR)
    panels = [
        ("1 Original", gray),
        ("2 Model input (256x384)", small),
        ("3 Predicted mask", (mask * 255).astype(np.uint8)),
        ("4 Extracted head", extracted),
    ]
    out = []
    for title, im in panels:
        p = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        p = cv2.resize(p, (max(1, int(p.shape[1] * h / p.shape[0])), h))
        canvas = np.full((h + 44, p.shape[1] + 12, 3), 255, np.uint8)
        canvas[36:36 + h, 6:6 + p.shape[1]] = p
        cv2.putText(canvas, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (21, 53, 95), 2, cv2.LINE_AA)
        out.append(canvas)
    return np.hstack(out)


def to_data_url(rgb_or_bgr: np.ndarray, is_rgb: bool = True) -> str:
    bgr = cv2.cvtColor(rgb_or_bgr, cv2.COLOR_RGB2BGR) if is_rgb else rgb_or_bgr
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def overview_data_url() -> str:
    for p in (os.path.join(HERE, "assets", "overview.png"), os.path.join(HERE, "overview.png")):
        if os.path.exists(p):
            with open(p, "rb") as f:
                return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
    return ""


app = FastAPI(title="Fetal Head Extractor")


@app.get("/health")
def health():
    return {"status": "ok", "model": PRETTY}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), pixel_size: Optional[str] = Form(None)):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image. Please upload a valid PNG or JPG.")

    if img.ndim == 3:
        gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = gray.astype(np.uint8)

    scale = 1600 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    mask = predict_mask(gray)
    if not mask.any():
        raise HTTPException(
            status_code=422,
            detail="No fetal head was found. Please use a 2D ultrasound image of the fetal head.",
        )

    extracted = np.full_like(gray, 255)
    extracted[mask] = gray[mask]

    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(overlay, [c], -1, (0, 200, 0), 2)

    px_val = None
    if pixel_size is not None and pixel_size.strip() != "":
        try:
            v = float(pixel_size)
            if v > 0:
                px_val = v
        except ValueError:
            pass

    cards = [{"label": "Measurements", "value": "n/a", "main": True}]
    note = "The head outline was too small for an ellipse fit."
    if len(c) >= 5:
        ell = cv2.fitEllipse(c)
        cv2.ellipse(overlay, ell, (255, 0, 0), 2)
        a, b = max(ell[1]) / 2, min(ell[1]) / 2
        hc_px = ellipse_circumference(a, b)
        if px_val:
            k = px_val / scale if scale < 1 else px_val
            cards = [
                {"label": "Head circumference", "value": f"{hc_px * k:.1f} mm", "main": True},
                {"label": "Length (major axis)", "value": f"{2 * a * k:.1f} mm", "main": False},
                {"label": "Width (minor axis, ≈ BPD)", "value": f"{2 * b * k:.1f} mm", "main": False},
            ]
            note = ""
        else:
            cards = [
                {"label": "Circumference", "value": f"{hc_px:.0f} px", "main": True},
                {"label": "Length (major axis)", "value": f"{2 * a:.0f} px", "main": False},
                {"label": "Width (minor axis)", "value": f"{2 * b:.0f} px", "main": False},
            ]
            note = "Enter the pixel size (mm per pixel) of your image to get the head circumference in millimetres."

    if not HAS_MODEL:
        note = (note + " (UI Demo Mode: add model.onnx for real AI predictions.)").strip()

    return JSONResponse({
        "extracted": to_data_url(cv2.cvtColor(extracted, cv2.COLOR_GRAY2RGB), is_rgb=True),
        "overlay": to_data_url(overlay, is_rgb=True),
        "steps": to_data_url(steps_strip(gray, mask, extracted), is_rgb=True),
        "cards": cards,
        "note": note,
    })


@app.get("/", response_class=HTMLResponse)
def index():
    ov = overview_data_url()
    ov_html = (
        f'<div class="overview"><img src="{ov}" alt="Process overview from ultrasound image to head circumference"></div>'
        if ov
        else '<div class="hint">Overview picture missing.</div>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fetal Head Extractor</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #f4f8fd; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #1e293b; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 20px 18px 32px; }}
  #hero {{ background: linear-gradient(135deg, #e6f0ff 0%, #f2f9ff 100%); border: 1px solid #d3e3f8; border-radius: 18px; padding: 28px 34px; margin-bottom: 14px; }}
  #hero h1 {{ color: #15355f; font-size: 2rem; font-weight: 700; margin: 0 0 6px; }}
  #hero p {{ color: #47617f; font-size: 1rem; margin: 0; }}
  .overview {{ background: #f4f8fd; border: 1px solid #dbe6f3; border-radius: 16px; padding: 10px; margin: 12px 0; }}
  .overview img {{ width: 100%; display: block; border-radius: 12px; }}
  .feats {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 12px 0 16px; }}
  .feat {{ flex: 1; min-width: 220px; background: #fff; border: 1px solid #dbe6f3; border-radius: 14px; padding: 16px 20px; }}
  .feat h3 {{ color: #15355f; font-size: 1.05rem; margin: 0 0 6px; }}
  .feat p {{ color: #5b6b82; font-size: .92rem; margin: 0; line-height: 1.5; }}
  .btn {{ border: none; border-radius: 10px; padding: 12px 20px; font-size: .98rem; font-weight: 600; cursor: pointer; transition: .15s; }}
  .btn-primary {{ background: #2563eb; color: #fff; }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .btn-primary:disabled {{ background: #93c5fd; cursor: wait; }}
  .btn-secondary {{ background: #e2e8f0; color: #1e293b; }}
  .btn-secondary:hover {{ background: #cbd5e1; }}
  .btn-full {{ width: 100%; padding: 14px; font-size: 1.05rem; }}
  .hidden {{ display: none !important; }}
  .toprow {{ display: flex; align-items: center; gap: 16px; margin-bottom: 14px; }}
  .pagehead {{ color: #15355f; font-size: 1.35rem; font-weight: 700; }}
  .grid {{ display: grid; grid-template-columns: 5fr 6fr; gap: 16px; align-items: start; }}
  @media (max-width: 860px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .panel {{ background: #fff; border: 1px solid #dbe6f3; border-radius: 16px; padding: 16px; }}
  .drop {{ border: 2px dashed #bcd4f7; border-radius: 12px; background: #f8fbff; min-height: 280px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 16px; cursor: pointer; position: relative; overflow: hidden; }}
  .drop img {{ max-width: 100%; max-height: 320px; border-radius: 8px; object-fit: contain; }}
  .drop-text {{ color: #5b6b82; font-size: .95rem; }}
  .field {{ margin-top: 12px; }}
  .field label {{ display: block; font-size: .88rem; font-weight: 600; color: #334155; margin-bottom: 4px; }}
  .field input {{ width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: .95rem; }}
  .field small {{ color: #64748b; font-size: .8rem; }}
  .actions {{ display: flex; gap: 10px; margin-top: 14px; }}
  .tabs {{ display: flex; gap: 8px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
  .tab {{ background: transparent; border: none; padding: 8px 14px; border-radius: 8px; font-weight: 600; color: #475569; cursor: pointer; }}
  .tab.active {{ background: #eaf2ff; color: #1d4ed8; }}
  .imgbox {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; min-height: 320px; display: flex; align-items: center; justify-content: center; padding: 10px; }}
  .imgbox img {{ max-width: 100%; max-height: 360px; border-radius: 8px; object-fit: contain; }}
  .cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin-top: 12px; }}
  .card {{ flex: 1; min-width: 140px; background: #fff; border: 1px solid #dbe6f3; border-radius: 14px; padding: 14px; text-align: center; }}
  .card.main {{ background: #eaf2ff; border-color: #bcd4f7; }}
  .card .v {{ color: #1d4ed8; font-size: 1.45rem; font-weight: 700; }}
  .card .l {{ color: #5b6b82; font-size: .85rem; margin-top: 3px; }}
  .hint {{ color: #5b6b82; font-size: .92rem; padding: 10px 4px; }}
  .err {{ color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; border-radius: 10px; padding: 10px 12px; margin-top: 10px; font-size: .9rem; }}
  #foot {{ color: #6a7b91; font-size: .85rem; text-align: center; padding: 16px 8px 6px; border-top: 1px solid #dbe6f3; margin-top: 20px; }}
</style>
</head>
<body>
<div class="wrap">
  <div id="home">
    <div id="hero">
      <h1>Fetal Head Extractor</h1>
      <p>AI-based segmentation of the fetal head in 2D ultrasound images, with an automatic head-circumference estimate.</p>
    </div>
    {ov_html}
    <div class="feats">
      <div class="feat"><h3>Input</h3><p>A 2D ultrasound image of the fetal head in the standard measurement plane (PNG or JPG).</p></div>
      <div class="feat"><h3>AI model</h3><p>{PRETTY}, trained on the public HC18 dataset to outline the skull.</p></div>
      <div class="feat"><h3>Output</h3><p>The extracted fetal head on a white background, the outline with a fitted ellipse, and the head circumference.</p></div>
    </div>
    <button class="btn btn-primary btn-full" onclick="go('analyze')">Start analysis &nbsp;&rarr;</button>
  </div>

  <div id="analyze" class="hidden">
    <div class="toprow">
      <button class="btn btn-secondary" onclick="go('home')">&larr; Back to overview</button>
      <div class="pagehead">Analyze an ultrasound image</div>
    </div>
    <div class="grid">
      <div class="panel">
        <div class="drop" id="dropzone" onclick="document.getElementById('fileinp').click()">
          <input id="fileinp" type="file" accept="image/*" class="hidden" onchange="onFile(this.files[0])">
          <div id="preview-wrap" class="drop-text">Click or drop a 2D ultrasound image (PNG / JPG)</div>
        </div>
        <div class="field">
          <label for="px">Pixel size in mm per pixel (optional)</label>
          <input id="px" type="number" step="any" placeholder="e.g. 0.25">
          <small>Needed only for millimetre values. Leave empty to get pixel values.</small>
        </div>
        <div id="errbox" class="err hidden"></div>
        <div class="actions">
          <button id="runbtn" class="btn btn-primary" style="flex:3" onclick="runAnalysis()">Extract fetal head</button>
          <button class="btn btn-secondary" style="flex:1" onclick="clearAll()">Clear</button>
        </div>
      </div>

      <div class="panel">
        <div class="tabs">
          <button class="tab active" onclick="showTab(0, this)">Extracted fetal head</button>
          <button class="tab" onclick="showTab(1, this)">Outline and ellipse</button>
          <button class="tab" onclick="showTab(2, this)">Processing steps</button>
        </div>
        <div class="imgbox" id="outbox"><span class="hint">Output image will appear here.</span></div>
        <div id="metrics"><div class="hint">Upload an image and press <b>Extract fetal head</b>. The measurements appear here.</div></div>
      </div>
    </div>
  </div>

  <div id="foot">Model: {PRETTY}, trained on the public HC18 fetal head dataset. Research prototype, <b>not a medical device</b>; results can be wrong. Please do not upload images that identify a patient.</div>
</div>

<script>
let currentFile = null;
let outImages = [null, null, null];
let activeTab = 0;

function go(page) {{
  document.getElementById('home').classList.toggle('hidden', page !== 'home');
  document.getElementById('analyze').classList.toggle('hidden', page !== 'analyze');
}}

function onFile(file) {{
  if (!file) return;
  currentFile = file;
  const reader = new FileReader();
  reader.onload = e => {{
    document.getElementById('preview-wrap').innerHTML = `<img src="${{e.target.result}}" alt="Uploaded ultrasound">`;
  }};
  reader.readAsDataURL(file);
  document.getElementById('errbox').classList.add('hidden');
}}

const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => {{ e.preventDefault(); dz.style.borderColor = '#2563eb'; }});
dz.addEventListener('dragleave', () => {{ dz.style.borderColor = '#bcd4f7'; }});
dz.addEventListener('drop', e => {{
  e.preventDefault(); dz.style.borderColor = '#bcd4f7';
  if (e.dataTransfer.files.length) onFile(e.dataTransfer.files[0]);
}});

function showTab(idx, btn) {{
  activeTab = idx;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderOut();
}}

function renderOut() {{
  const box = document.getElementById('outbox');
  if (outImages[activeTab]) {{
    box.innerHTML = `<img src="${{outImages[activeTab]}}" alt="Output">`;
  }} else {{
    box.innerHTML = '<span class="hint">Output image will appear here.</span>';
  }}
}}

async function runAnalysis() {{
  const err = document.getElementById('errbox');
  err.classList.add('hidden');
  if (!currentFile) {{
    err.textContent = 'Please upload an ultrasound image first.';
    err.classList.remove('hidden');
    return;
  }}
  const btn = document.getElementById('runbtn');
  btn.disabled = true;
  btn.textContent = 'Processing...';
  try {{
    const fd = new FormData();
    fd.append('file', currentFile);
    const px = document.getElementById('px').value;
    if (px) fd.append('pixel_size', px);
    const res = await fetch('/analyze', {{ method: 'POST', body: fd }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Processing failed');
    outImages = [data.extracted, data.overlay, data.steps];
    renderOut();
    const cardsHtml = '<div class="cards">' + data.cards.map(c =>
      `<div class="card ${{c.main ? 'main' : ''}}"><div class="v">${{c.value}}</div><div class="l">${{c.label}}</div></div>`
    ).join('') + '</div>' + (data.note ? `<div class="hint">${{data.note}}</div>` : '');
    document.getElementById('metrics').innerHTML = cardsHtml;
  }} catch (e) {{
    err.textContent = e.message;
    err.classList.remove('hidden');
  }} finally {{
    btn.disabled = false;
    btn.textContent = 'Extract fetal head';
  }}
}}

function clearAll() {{
  currentFile = null;
  outImages = [null, null, null];
  document.getElementById('fileinp').value = '';
  document.getElementById('px').value = '';
  document.getElementById('preview-wrap').innerHTML = 'Click or drop a 2D ultrasound image (PNG / JPG)';
  document.getElementById('errbox').classList.add('hidden');
  document.getElementById('metrics').innerHTML = '<div class="hint">Upload an image and press <b>Extract fetal head</b>. The measurements appear here.</div>';
  renderOut();
}}
</script>
</body>
</html>"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
