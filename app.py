import json
import csv
import io
import hashlib
import time
import zipfile
from datetime import datetime, timezone
from html import escape
import logging
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image, UnidentifiedImageError
from threading import Lock
import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parent
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800
FLIPS = ((), (-1,), (-2,), (-2, -1))
GRAY_MEAN = np.mean([0.485, 0.456, 0.406])
GRAY_STD = np.mean([0.229, 0.224, 0.225])
COLORS = [(255, 113, 113), (255, 208, 80), (80, 220, 200), (160, 150, 255)]
torch.set_num_threads(2)
cv2.setNumThreads(1)


@st.cache_resource
def load_pipeline():
    settings = json.loads((ROOT / "calibration.json").read_text())
    expected = {
        "classes": CLASSES,
        "shape": [HEIGHT, WIDTH],
        "members": [["mit_b4_focus", "tta"]],
        "weights": [1.0],
        "tta_flips": [list(dims) for dims in FLIPS],
    }
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError("Calibration does not match the selected MiT-B4 pipeline.")
    settings.setdefault("means", [0.0] * len(CLASSES))
    if any(len(settings[key]) != len(CLASSES) for key in ("thresholds", "areas", "peaks", "means")):
        raise ValueError("Calibration needs four values per setting.")

    model = smp.Unet(
        encoder_name="mit_b4",
        encoder_weights=None,
        in_channels=1,
        classes=4,
        decoder_channels=(256, 128, 64, 32, 16),
    )
    checkpoint = torch.load(ROOT / "mit_b4_focus.pt", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True, assign=True)
    return model.eval(), settings, Lock()


def postprocess(prob,tau,area,peak=0.,mean=0.):
    prob=np.asarray(prob,dtype=np.float32)
    mask=np.ascontiguousarray(prob>=tau,dtype=np.uint8)
    if not mask.any(): return mask.astype(bool)
    if area<=1 and peak<=tau and mean<=tau: return mask.astype(bool)
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    keep=stats[:,cv2.CC_STAT_AREA]>=area; keep[0]=False
    if peak>tau:
        maxima=np.zeros(n,np.float32); np.maximum.at(maxima,lab[mask.astype(bool)],prob[mask.astype(bool)]); keep &= maxima>=peak
    if mean>tau:
        fg=mask.astype(bool); sums=np.bincount(lab[fg],weights=prob[fg],minlength=n)
        keep &= sums/np.maximum(1,stats[:,cv2.CC_STAT_AREA])>=mean
    return keep[lab]


@torch.inference_mode()
def segment(model, grayscale, settings):
    normalized = (grayscale.astype(np.float32) / 255.0 - GRAY_MEAN) / GRAY_STD
    tensor = torch.from_numpy(normalized.astype(np.float32))[None, None]
    views = []
    for dims in FLIPS:
        view = torch.flip(tensor, dims) if dims else tensor
        probability = model(view).float().sigmoid()
        views.append(torch.flip(probability, dims) if dims else probability)
    # Kaggle stored averaged probability maps in float16 before filtering.
    probabilities = ((views[0] + 3 * ((views[1] + views[2] + views[3]) / 3)) / 4)
    probabilities = probabilities[0].numpy().astype(np.float16)
    return [
        postprocess(probability, threshold, area, peak, mean)
        for probability, threshold, area, peak, mean in zip(
            probabilities, settings["thresholds"], settings["areas"],
            settings["peaks"], settings["means"], strict=True,
        )
    ]


def inspect(image):
    if image is None:
        raise ValueError("Upload a PNG or JPEG image first.")
    if image.size != (WIDTH, HEIGHT):
        raise ValueError("Upload an 800 × 128 pixel strip (width × height).")
    try:
        model, settings, lock = load_pipeline()
        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        with lock:
            masks = segment(model, gray, settings)
    except FileNotFoundError:
        raise ValueError("The deployment is missing its model or calibration file.") from None
    except Exception:
        logging.exception("SurfaceGuard inference failed")
        raise ValueError("Inspection failed. Check the app runtime logs and try again.") from None

    overlay = rgb.copy()
    gallery = []
    rows = []
    for label, mask, color in zip(CLASSES, masks, COLORS, strict=True):
        overlay[mask] = 0.45 * overlay[mask] + 0.55 * np.asarray(color)
        gallery.append(((mask * 255).astype(np.uint8), label))
        count = int(mask.sum())
        rows.append([label, "Detected" if count else "None detected", count])
    return overlay, gallery, rows



st.set_page_config(page_title="SurfaceGuard AI | Inspection", page_icon="◈", layout="wide")
st.markdown("""
<style>
.stApp {background:#595f66;color:#f4f5fa;}
[data-testid="stHeader"]{background:#595f66;}
.block-container{max-width:1240px;padding-top:2.8rem;padding-bottom:3rem;}
h1,h2,h3,.hero-title,.kpi-value{font-family:"Century Gothic","Avenir Next", "Trebuchet MS",sans-serif!important;letter-spacing:-.045em;}
.sg-nav{display:flex;justify-content:space-between;align-items:center;gap:1rem;border-bottom:1px solid #777d83;padding:0 0 16px;margin-bottom:24px;}
.sg-brand{font-size:17px;font-weight:700;letter-spacing:.04em;}
.sg-mark{color:#dbff00;font-size:24px;margin-right:8px;}
.sg-tag{color:#e9ebec;font-size:11px;letter-spacing:.13em;text-transform:uppercase;}
.hero{background:linear-gradient(125deg,#454b51 0%,#454b51 66%,#33363a 66%);border-radius:14px;padding:32px 36px;position:relative;overflow:hidden;border:1px solid #747a80;margin-bottom:10px;}
.hero-title{color:#f5f6fc;font-weight:400;font-size:clamp(36px,6vw,76px);line-height:.99;margin:10px 0 18px;}
.hero-title span{color:#dbff00;}
.hero p{max-width:620px;color:#e3e5e8;font-size:16px;line-height:1.65;margin:0;}
.eyebrow{font-size:11px;letter-spacing:.16em;font-weight:700;color:#dbff00;text-transform:uppercase;}
.sg-mini{font-size:12px;color:#dce0e3;line-height:1.45;}
.sg-panel{background:#454b51;border:1px solid #747a80;border-radius:12px;padding:20px;margin:5px 0 10px;}
.sg-panel h3{margin:8px 0 12px;color:#f4f5fa;}
.kpi{background:#454b51;border:1px solid #747a80;border-radius:12px;padding:18px;min-height:125px;}
.kpi-label{font-size:11px;color:#e0e3e7;text-transform:uppercase;letter-spacing:.09em;font-weight:600;}
.kpi-value{font-size:clamp(24px,3vw,38px);line-height:1.15;color:#f8f9fc;margin:9px 0 5px;}
.sg-status{border-radius:12px;background:#35393e;border-left:4px solid #dbff00;padding:18px 20px;margin:10px 0;}
.defect{background:#454b51;border:1px solid #747a80;border-radius:10px;padding:14px;margin-bottom:6px;}
.defect-title{display:flex;justify-content:space-between;align-items:center;gap:6px;font-weight:600;font-size:15px;}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;}
.track{height:6px;background:#303338;border-radius:9px;margin:12px 0 8px;overflow:hidden;}
.track div{height:100%;border-radius:9px;}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #92989e;border-radius:12px;}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:12px;}
.stButton button[kind="primary"]{background:#dbff00;color:#272b2e;border:1px solid #dbff00;font-weight:750;}
.stButton button[kind="primary"]:hover{background:#e8ff67;color:#272b2e;}
[data-testid="stImage"] img{border-radius:8px;}
@media(max-width:600px){.hero{padding:22px;}.sg-nav{align-items:flex-start;}.sg-tag{font-size:9px;}.kpi{min-height:90px;}}
</style>
<div class="sg-nav"><div class="sg-brand"><span class="sg-mark">◈</span>SURFACEGUARD / AI</div><div class="sg-tag">Surface inspection · 01</div></div>
<div class="hero"><div class="eyebrow">Machine vision / Quality control</div><div class="hero-title">Precision<br>surface <span>inspection.</span></div><p>Identify and visualize four types of industrial surface defects with pixel-level segmentation. Upload a strip to begin an AI-powered inspection.</p></div>
""", unsafe_allow_html=True)

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

def kpi(label, value, detail):
    html(f'<div class="kpi"><div class="kpi-label">{escape(label)}</div><div class="kpi-value">{escape(str(value))}</div><div class="sg-mini">{escape(detail)}</div></div>')

def png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()

def make_csv(rows, filename, timestamp):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["file", "inspected_at_utc", "defect", "prediction", "pixels", "strip_coverage_percent"])
    # Prevent spreadsheet formula injection from uploaded filenames.
    safe_name = "'" + filename if filename.lstrip().startswith(("=", "+", "-", "@")) else filename
    for label, status, pixels in rows:
        writer.writerow([safe_name, timestamp, label, status, pixels, round(100*pixels/(WIDTH*HEIGHT), 6)])
    return out.getvalue().encode("utf-8-sig")

def render_overlay(rgb, gallery, selected, opacity):
    overlay = rgb.copy()
    for (mask, label), color in zip(gallery, COLORS, strict=True):
        if label in selected:
            idx = mask > 0
            overlay[idx] = (1-opacity)*overlay[idx] + opacity*np.array(color)
    return overlay

left, right = st.columns([1.6, 1], gap="large")
with left:
    html('<div class="eyebrow">01 / Input</div>')
    st.subheader("Upload a surface strip")
    uploaded = st.file_uploader("PNG or JPEG · 800 × 128 px · max 8 MB",
                                type=["png", "jpg", "jpeg"], key="surface_upload")
with right:
    html('<div class="sg-panel"><div class="eyebrow">Inspection engine</div><h3>MiT-B4 U-Net</h3><div class="sg-mini">4 defect classes · 4-view test-time augmentation<br>Calibrated segmentation · CPU inference</div></div>')

if uploaded is None:
    st.session_state.pop("inspection", None)
    html('<div class="sg-status"><div class="eyebrow">Ready for inspection</div><div style="margin-top:8px">Add an industrial strip to reveal the defect map, coverage and class-level inspection report.</div></div>')
    st.stop()

try:
    data = uploaded.getvalue()
    if len(data) > 8*1024*1024:
        raise ValueError("Please upload an image under 8 MB.")
    image = Image.open(io.BytesIO(data))
    if image.size != (WIDTH, HEIGHT):
        raise ValueError(f"Expected 800 × 128 px. Your image is {image.width} × {image.height} px.")
    image = image.convert("RGB")
except (ValueError, OSError, UnidentifiedImageError) as exc:
    st.session_state.pop("inspection", None)
    st.error(str(exc))
    st.stop()

digest = hashlib.sha256(data).hexdigest()
previous = st.session_state.get("inspection")
if previous is not None and (previous["digest"] != digest or previous["filename"] != uploaded.name):
    st.session_state.pop("inspection", None)
with st.container(border=True):
    st.caption("INPUT PREVIEW · 800 × 128 PX")
    st.image(image, width="stretch")
    st.caption(uploaded.name)
    run = st.button("Run inspection", type="primary", width="stretch")

if run:
    st.session_state.pop("inspection", None)
    try:
        start = time.perf_counter()
        with st.spinner("Inspecting surface — running four model views…"):
            overlay, gallery, rows = inspect(image)
        st.session_state["inspection"] = dict(
            digest=digest, filename=uploaded.name, gallery=gallery, rows=rows,
            elapsed=time.perf_counter()-start, timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    except Exception as exc:
        st.error(str(exc))

result = st.session_state.get("inspection")
if result is None:
    st.stop()

gallery, rows = result["gallery"], result["rows"]
rgb = np.array(image)
union = np.logical_or.reduce([mask > 0 for mask, _ in gallery])
coverage = 100*int(union.sum())/(WIDTH*HEIGHT)
count = sum(row[2] > 0 for row in rows)
html('<div class="eyebrow" style="margin-top:25px">02 / Inspection results</div>')
st.subheader("Surface overview")
status = "Defects detected" if count else "No defects detected"
html(f'<div class="sg-status"><div class="eyebrow">Inspection complete</div><div style="font-size:25px;margin:7px 0">{status}</div><div class="sg-mini">Model prediction · {escape(result["timestamp"])}</div></div>')
cols = st.columns(4)
for col, args in zip(cols, [
    ("Defect classes", f"{count}/4", "Classes detected"),
    ("Affected area", f"{coverage:.2f}%", "Unique predicted pixels"),
    ("Affected pixels", f"{int(union.sum()):,}", f"Out of {WIDTH*HEIGHT:,}"),
    ("Processing time", f'{result["elapsed"]:.1f}s', "Includes initial model loading"),
]):
    with col:
        kpi(*args)

st.subheader("Defect map")
with st.container(border=True):
    a, b = st.columns([2,1])
    with a:
        selected = st.multiselect("Visible defect classes", CLASSES, default=CLASSES,
                                  format_func=lambda x: x.replace("_"," ").title(), key=f"classes_{digest}")
    with b:
        opacity = st.slider("Overlay opacity", 0, 100, 55, key=f"opacity_{digest}") / 100
    overlay = render_overlay(rgb, gallery, selected, opacity)
    tab_overlay, tab_original, tab_union = st.tabs(["Predicted overlay","Original strip","Combined mask"])
    with tab_overlay:
        st.image(overlay, width="stretch")
    with tab_original:
        st.image(rgb, width="stretch")
    with tab_union:
        st.image((union*255).astype(np.uint8), width="stretch", clamp=True)
    legend = " &nbsp; ".join(f'<span><i class="dot" style="background:rgb{color}"></i>{label.replace("_"," ").title()}</span>' for label, color in zip(CLASSES,COLORS))
    html(f'<div class="sg-mini" style="margin:12px 0">{legend}</div>')

html('<div class="eyebrow" style="margin-top:22px">03 / Breakdown</div>')
st.subheader("Defect-by-defect analysis")
st.caption("Coverage is the percentage of the full strip predicted for each class. Classes may overlap.")
for first in range(0,4,2):
    cols = st.columns(2)
    for col, ((mask,label), (_,status,pixels), color) in zip(cols, zip(gallery[first:first+2], rows[first:first+2], COLORS[first:first+2])):
        pct = 100*pixels/(WIDTH*HEIGHT)
        with col:
            html(f'<div class="defect"><div class="defect-title"><span><i class="dot" style="background:rgb{color}"></i>{label.replace("_"," ").title()}</span><span class="sg-mini">{status}</span></div><div style="font-size:27px;margin-top:8px">{pct:.2f}%</div><div class="track"><div style="width:{pct:.4f}%;background:rgb{color}"></div></div><div class="sg-mini">{pixels:,} predicted pixels</div></div>')
            st.image(mask, caption=f"{label.replace('_',' ').title()} · segmentation mask", width="stretch", clamp=True)

html('<div class="eyebrow" style="margin-top:22px">04 / Export</div>')
st.subheader("Inspection report")
csv_data = make_csv(rows, result["filename"], result["timestamp"])
archive = io.BytesIO()
full_overlay = render_overlay(rgb, gallery, CLASSES, .55)
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("inspection.csv", csv_data)
    z.writestr("original.png", png_bytes(rgb))
    z.writestr("overlay.png", png_bytes(full_overlay))
    z.writestr("combined_mask.png", png_bytes((union*255).astype(np.uint8)))
    for mask,label in gallery:
        z.writestr(f"{label}_mask.png", png_bytes(mask))
a,b,c = st.columns(3)
a.download_button("Download CSV", csv_data, "inspection.csv", "text/csv", width="stretch")
b.download_button("Download overlay", png_bytes(overlay), "overlay.png", "image/png", width="stretch")
c.download_button("Download full report ZIP", archive.getvalue(), "surfaceguard_report.zip", "application/zip", width="stretch")
