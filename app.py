import json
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



st.set_page_config(page_title="SurfaceGuard AI", page_icon="🏭", layout="wide")
st.title("SurfaceGuard AI")
st.caption("Industrial surface defect segmentation • MiT-B4 U-Net • Four-view TTA")
st.write("Upload an 800 × 128 pixel PNG or JPEG industrial strip for inspection.")
uploaded = st.file_uploader("Surface strip", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Choose an image to begin.")
else:
    try:
        if uploaded.size > 8 * 1024 * 1024:
            raise ValueError("Please upload an image under 8 MB.")
        image = Image.open(uploaded)
        if image.size != (WIDTH, HEIGHT):
            raise ValueError("Expected 800 × 128 pixels (width × height).")
        image = image.convert("RGB")
    except (ValueError, OSError, UnidentifiedImageError) as exc:
        st.error(str(exc))
    else:
        st.image(image, caption="Original strip")
        if st.button("Inspect image", type="primary"):
            try:
                with st.spinner("Running four-view model inference on CPU…"):
                    overlay, gallery, rows = inspect(image)
                count = sum(row[2] > 0 for row in rows)
                st.subheader("Inspection results")
                st.metric("Defect types detected", f"{count}/4")
                st.image(overlay, caption="Predicted defect overlay")
                st.table([dict(Defect=label, Prediction=status, Pixels=pixels)
                          for label, status, pixels in rows])
                st.subheader("Individual defect masks")
                cols = st.columns(2)
                for i, (mask, label) in enumerate(gallery):
                    cols[i % 2].image(mask, caption=label, clamp=True)
            except Exception as exc:
                st.error(str(exc))
st.caption("Academic prototype — predictions are not a substitute for professional quality inspection.")
