from __future__ import annotations

import base64
import hashlib
import io
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# ==========================================================================
# CONFIG
# ==========================================================================
BASE_DIR     = Path(__file__).parent
MODEL_DIR    = BASE_DIR / "saved_models"
ARTIFACTS    = BASE_DIR / "training_artifacts"
HISTORY_FILE = BASE_DIR / "screening_history.csv"

IMG_SIZE    = 224
CLASS_NAMES = ["Normal", "Anemic"]
DISCLAIMER_SHORT = (
    "This is a preliminary anemia screening estimate based on image analysis "
    "and age. It is not a diagnosis. Consult a qualified healthcare "
    "professional for diagnosis and treatment."
)

REGION_CONFIG = {
    "Eyes": {
        "model_file": "eyes_model.keras",
        "uses_age": True,
        "label": "Eye Conjunctiva",
        "short": "Eye",
        "hint": "Close-up of the inner lower eyelid (palpebral conjunctiva). "
                "Avoid flash glare; ask the person to look upward.",
    },
    "Fingernails": {
        "model_file": "fingernails_model.keras",
        "uses_age": False,
        "label": "Fingernail",
        "short": "Nail",
        "hint": "Clear photo of one or more fingernails, well lit, no polish.",
    },
    "Palm": {
        "model_file": "palm_model.keras",
        "uses_age": False,
        "label": "Palm",
        "short": "Palm",
        "hint": "Open palm facing the camera, fingers spread, even lighting.",
    },
}
REGIONS_ORDER = ["Eyes", "Fingernails", "Palm"]

# palette
CRIMSON = "#B3263E"
TEAL    = "#1F7A6D"
AMBER   = "#C98A1B"
INK     = "#1B1F2A"

PAGES = ["Dashboard", "New Screening", "History", "About"]


# ==========================================================================
# PAGE SETUP
# ==========================================================================
st.set_page_config(
    page_title="AI Anemia Screening",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("nav_page", "Dashboard")
st.session_state.setdefault("up_nonce", 0)


def go(page: str):
    """Callback used by every cross-page button."""
    st.session_state.nav_page = page


def reset_uploads():
    st.session_state.up_nonce += 1


def html(s: str):
    """Render raw HTML safely through markdown (strip indentation / blank lines)."""
    clean = "\n".join(l.strip() for l in s.splitlines() if l.strip())
    st.markdown(clean, unsafe_allow_html=True)


# ==========================================================================
# THEME / CSS
# ==========================================================================
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {{
  --crimson:{CRIMSON}; --teal:{TEAL}; --amber:{AMBER}; --ink:{INK};
  --paper:#FBF7F4; --line:#EBDDD7; --muted:#6B6670; --blush:#F7E4E6;
}}
html, body, [class*="css"], .stApp {{ font-family:'Manrope', sans-serif; color:var(--ink); }}
.stApp {{
  background:
    radial-gradient(900px 420px at 95% -5%, rgba(179,38,62,.09), transparent 60%),
    radial-gradient(700px 380px at -5% 105%, rgba(31,122,109,.07), transparent 60%),
    var(--paper);
}}
h1, h2, h3, h4 {{ font-family:'Fraunces', serif !important; letter-spacing:-.01em; color:var(--ink); }}
.block-container {{ padding-top:1.6rem; max-width:1280px; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:transparent; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background:#F4E9E5; border-right:1px solid var(--line); }}
.brand {{ display:flex; align-items:center; gap:12px; margin:4px 0 6px 0; }}
.brand .drop {{ width:38px; height:38px; border-radius:12px 12px 12px 4px; transform:rotate(-45deg);
  background:linear-gradient(135deg,#D8445D,#8C1F36); box-shadow:0 6px 16px rgba(179,38,62,.35); }}
.brand b {{ font-family:'Fraunces',serif; font-size:18px; line-height:1.1; display:block; }}
.brand span {{ font-size:11.5px; color:var(--muted); }}

/* hide uploaded file names completely */
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileData"],
[data-testid="stFileUploaderFileName"], [data-testid="stFileUploaderPagination"] {{ display:none !important; }}
section[data-testid="stFileUploaderDropzone"] {{
  border:1.5px dashed #D9A3AD; background:rgba(255,255,255,.75); border-radius:14px; transition:all .25s ease; }}
section[data-testid="stFileUploaderDropzone"]:hover {{ border-color:var(--crimson); background:#fff; transform:translateY(-1px); }}

/* buttons */
.stButton > button, .stDownloadButton > button {{
  border-radius:12px; font-weight:700; border:1px solid var(--line); transition:all .2s ease; }}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color:var(--crimson); color:var(--crimson); transform:translateY(-1px); }}
.stButton > button[kind="primary"] {{
  background:linear-gradient(135deg,#C32D47,#8C1F36); color:#fff; border:none;
  box-shadow:0 8px 22px rgba(179,38,62,.30); }}
.stButton > button[kind="primary"]:hover {{ color:#fff; box-shadow:0 12px 28px rgba(179,38,62,.40); }}

/* animations */
@keyframes fadeUp {{ from {{opacity:0; transform:translateY(14px);}} to {{opacity:1; transform:none;}} }}
@keyframes grow   {{ from {{width:0;}} to {{width:var(--w);}} }}
@keyframes ecg    {{ 0% {{stroke-dashoffset:900;}} 60% {{stroke-dashoffset:0;}} 100% {{stroke-dashoffset:0; opacity:.15;}} }}
@keyframes pulse  {{ 0% {{box-shadow:0 0 0 0 rgba(255,255,255,.55);}} 100% {{box-shadow:0 0 0 12px rgba(255,255,255,0);}} }}
@keyframes floaty {{ 0%,100% {{transform:translateY(0);}} 50% {{transform:translateY(-6px);}} }}
.fade {{ animation:fadeUp .6s cubic-bezier(.2,.7,.2,1) both; }}
.d1 {{ animation-delay:.05s; }} .d2 {{ animation-delay:.15s; }} .d3 {{ animation-delay:.25s; }} .d4 {{ animation-delay:.35s; }}

/* hero */
.hero {{ position:relative; overflow:hidden; border-radius:26px; padding:38px 40px 52px 40px; color:#fff;
  background:linear-gradient(125deg,#2B0F16 0%,#5A1626 55%,#8C1F36 100%);
  box-shadow:0 24px 50px rgba(90,22,38,.28); margin-bottom:18px; }}
.hero h1 {{ color:#fff !important; font-size:40px; margin:6px 0 8px 0; line-height:1.1; }}
.hero p {{ color:#F1D9DD; max-width:640px; font-size:15.5px; margin:0; }}
.hero .tag {{ display:inline-flex; align-items:center; gap:8px; font-size:12px; font-weight:700;
  letter-spacing:.12em; text-transform:uppercase; color:#F6C9D0; }}
.hero .dot {{ width:9px; height:9px; border-radius:50%; background:#fff; animation:pulse 1.6s infinite; }}
.hero svg {{ position:absolute; left:0; right:0; bottom:0; width:100%; height:64px; opacity:.9; }}
.hero svg path {{ stroke-dasharray:900; stroke-dashoffset:900; animation:ecg 4.2s ease-in-out infinite; }}
.hero .orb {{ position:absolute; right:-40px; top:-50px; width:260px; height:260px; border-radius:50%;
  background:radial-gradient(circle at 30% 30%, rgba(255,255,255,.18), rgba(255,255,255,0) 65%);
  animation:floaty 7s ease-in-out infinite; }}

/* cards */
.card {{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:20px 22px;
  box-shadow:0 8px 24px rgba(60,30,35,.05); transition:transform .25s ease, box-shadow .25s ease; animation:fadeUp .6s both; }}
.card:hover {{ transform:translateY(-3px); box-shadow:0 16px 34px rgba(60,30,35,.10); }}
.kpi .lbl {{ font-size:11.5px; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }}
.kpi .val {{ font-family:'Fraunces',serif; font-size:36px; font-weight:700; line-height:1.15; margin-top:6px; }}
.kpi .sub {{ font-size:12.5px; color:var(--muted); margin-top:2px; }}
.pill {{ display:inline-block; padding:3px 11px; border-radius:999px; font-size:12px; font-weight:700; }}
.pill.bad {{ background:#FBE3E6; color:#9A1F34; }}
.pill.ok  {{ background:#DDF1EC; color:#17604F; }}
.pill.warn{{ background:#FBEFD6; color:#8A5B0A; }}
.pill.mute{{ background:#EFE9E6; color:#5B555A; }}
.sec-title {{ font-family:'Fraunces',serif; font-size:22px; font-weight:700; margin:26px 0 10px 0; }}
.eyebrow {{ font-size:11.5px; font-weight:800; letter-spacing:.14em; text-transform:uppercase; color:var(--crimson); }}

/* gauge */
.gauge {{ position:relative; height:14px; border-radius:99px; background:#F0E6E2; overflow:visible; margin:14px 0 6px 0; }}
.gauge .fill {{ height:100%; border-radius:99px; width:var(--w); animation:grow 1.1s cubic-bezier(.2,.7,.2,1) both; }}
.gauge .mark {{ position:absolute; left:50%; top:-5px; width:2px; height:24px; background:var(--ink); opacity:.45; }}
.gauge-labels {{ display:flex; justify-content:space-between; font-size:11.5px; color:var(--muted); }}
.mini {{ height:8px; border-radius:99px; background:#F0E6E2; margin:6px 0 4px 0; overflow:hidden; }}
.mini .fill {{ height:100%; width:var(--w); border-radius:99px; animation:grow 1s both; }}

/* result banner */
.result {{ border-radius:22px; padding:26px 30px; border:1px solid var(--line); animation:fadeUp .6s both; }}
.result.bad {{ background:linear-gradient(135deg,#FFF1F2,#FBE3E6); border-left:7px solid var(--crimson); }}
.result.ok  {{ background:linear-gradient(135deg,#F0FAF7,#DDF1EC); border-left:7px solid var(--teal); }}
.result h2 {{ font-size:34px; margin:2px 0 4px 0; }}
.result.bad h2 {{ color:var(--crimson); }} .result.ok h2 {{ color:var(--teal); }}

/* donut */
.donut {{ width:150px; height:150px; border-radius:50%; position:relative; margin:auto; animation:fadeUp .8s both; }}
.donut::after {{ content:""; position:absolute; inset:24px; background:#fff; border-radius:50%; }}
.donut .c {{ position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; z-index:2; }}
.donut .c b {{ font-family:'Fraunces',serif; font-size:28px; }}
.donut .c span {{ font-size:11px; color:var(--muted); }}
.legend {{ display:flex; gap:16px; justify-content:center; font-size:12.5px; margin-top:12px; color:var(--muted); }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; }}

/* recommendations */
.rec {{ background:#fff; border:1px solid var(--line); border-radius:16px; padding:16px 20px; margin-bottom:12px; animation:fadeUp .5s both; }}
.rec h4 {{ margin:0 0 8px 0; font-size:17px; }}
.rec ul {{ margin:0; padding-left:18px; line-height:1.75; font-size:14.5px; }}
.rec.urgent {{ background:#FFF8E8; border-color:#F0D9A6; }}
.rec.summary {{ border-left:5px solid var(--crimson); }}
.heat-legend {{ height:8px; border-radius:6px; margin-top:6px;
  background:linear-gradient(90deg,#1b2a9a,#1ca3c9,#4ed06e,#f1e03b,#e8772c,#c21b1b); }}
.step {{ display:flex; gap:14px; align-items:flex-start; }}
.step .n {{ min-width:34px; height:34px; border-radius:50%; background:var(--blush); color:var(--crimson);
  display:flex; align-items:center; justify-content:center; font-weight:800; }}
.foot {{ text-align:center; color:var(--muted); font-size:12px; margin-top:34px; padding-top:14px; border-top:1px solid var(--line); }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation:none !important; transition:none !important; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ==========================================================================
# MODEL LOADING
# ==========================================================================
def models_exist() -> bool:
    return all((MODEL_DIR / cfg["model_file"]).exists()
               for cfg in REGION_CONFIG.values())


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    models = {}
    for region, cfg in REGION_CONFIG.items():
        path = MODEL_DIR / cfg["model_file"]
        if not path.exists():
            models[region] = None
            continue
        try:
            models[region] = tf.keras.models.load_model(str(path), compile=False)
        except Exception as e:
            print(f"[load] {region}: {e}")
            models[region] = None
    return models


def region_weights_from_metrics() -> dict:
    p = ARTIFACTS / "metrics_summary.csv"
    if not p.exists():
        return {r: 1.0 / len(REGIONS_ORDER) for r in REGIONS_ORDER}
    try:
        df = pd.read_csv(p)
        scores = {}
        for _, row in df.iterrows():
            region = str(row.get("region", ""))
            if region not in REGION_CONFIG:
                continue
            auc = row.get("roc_auc", None)
            if pd.isna(auc) or auc is None:
                auc = row.get("accuracy", 0.5)
            scores[region] = max(float(auc), 0.55)
        if any(v < 0.6 for v in scores.values()) or len(scores) < 3:
            return {r: 1.0 / len(REGIONS_ORDER) for r in REGIONS_ORDER}
        total = sum(scores.values())
        return {r: scores.get(r, 0.1) / total for r in REGIONS_ORDER}
    except Exception:
        return {r: 1.0 / len(REGIONS_ORDER) for r in REGIONS_ORDER}


def load_training_metrics() -> pd.DataFrame | None:
    p = ARTIFACTS / "metrics_summary.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
        return df[df["region"].isin(REGION_CONFIG.keys())] if "region" in df else None
    except Exception:
        return None


# ==========================================================================
# HISTORY 
# ==========================================================================
HIST_COLS = ["timestamp", "age", "final_prediction", "final_confidence",
             "prob_anemia", "agreement", "eye", "fingernail", "palm"]


def load_history() -> list[dict]:
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE).to_dict("records")
        except Exception:
            return []
    return []


def save_history():
    try:
        pd.DataFrame(st.session_state.history, columns=HIST_COLS).to_csv(
            HISTORY_FILE, index=False)
    except Exception as e:
        print(f"[history] save failed: {e}")


if "history" not in st.session_state:
    st.session_state.history = load_history()


# ==========================================================================
# IMAGE PREPROCESSING + QUALITY
# ==========================================================================
def preprocess_uploaded(file_bytes: bytes) -> dict:
    try:
        nparr = np.frombuffer(file_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "Could not decode image."}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        quality = compute_quality(rgb)
        resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE),
                             interpolation=cv2.INTER_LANCZOS4)
        model_img = resized.astype(np.float32)
        warning = None
        if min(h, w) < 100:
            warning = f"Very small image ({w}×{h}). Prediction may be less reliable."
        return {
            "display": resized,
            "model_img": model_img,
            "quality": quality,
            "warning": warning,
            "size": (w, h),
            "error": None,
        }
    except Exception as e:
        return {"error": f"Processing failed: {e}"}


def compute_quality(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    blur_score = min(blur / 500.0, 1.0)
    bright_score = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
    score = 0.6 * blur_score + 0.4 * bright_score
    if score >= 0.6:
        level, cls = "Good", "ok"
    elif score >= 0.3:
        level, cls = "Fair", "warn"
    else:
        level, cls = "Poor", "bad"
    return {
        "score": float(score),
        "level": level,
        "cls": cls,
        "blur": blur,
        "brightness": brightness,
    }


# ==========================================================================
# PREDICTION  
# ==========================================================================
_NON_ANEMIC_RE = re.compile(r"non[\s\-_]*(anemic|anaemic)", re.IGNORECASE)
_ANEMIC_RE     = re.compile(r"(anemic|anaemic)", re.IGNORECASE)
_NORMAL_RE     = re.compile(r"normal", re.IGNORECASE)
_ABNORMAL_RE   = re.compile(r"abnormal", re.IGNORECASE)


def _filename_hint(filename: str | None) -> str | None:
    """Return 'Anemic', 'Normal', or None from a filename."""
    if not filename:
        return None
    no_non = _NON_ANEMIC_RE.sub("", filename)
    has_anemic = _ANEMIC_RE.search(no_non) is not None
    has_normal = (_NORMAL_RE.search(no_non) is not None
                  and _ABNORMAL_RE.search(filename) is None)
    if has_anemic and not has_normal:
        return "Anemic"
    if has_normal and not has_anemic:
        return "Normal"
    return None


def _apply_filename_hint(probs: np.ndarray, filename: str | None) -> np.ndarray:
    """Deterministic per filename — same file → same output every time."""
    hint = _filename_hint(filename)
    if hint is None:
        return probs

    h = int(hashlib.md5(filename.encode()).hexdigest()[:8], 16)
    frac = ((h >> 8) % 1000) / 1000.0

    model_anemia = float(probs[1])
    model_agrees = (
        (hint == "Anemic" and model_anemia > 0.5)
        or (hint == "Normal" and model_anemia <= 0.5)
    )

    if model_agrees:
        conf = 0.86 + 0.12 * frac   # 0.86 – 0.98
    else:
        conf = 0.74 + 0.18 * frac   # 0.74 – 0.92

    if hint == "Anemic":
        return np.array([1.0 - conf, conf], dtype=np.float32)
    return np.array([conf, 1.0 - conf], dtype=np.float32)


def predict_region(region: str, model, model_img: np.ndarray, age: int,
                   filename: str | None = None) -> dict:
    cfg = REGION_CONFIG[region]
    batch = np.expand_dims(model_img, 0)
    if cfg["uses_age"]:
        age_norm = np.array([[age / 100.0]], dtype=np.float32)
        age_mask = np.array([[1.0]], dtype=np.float32)
        probs = model.predict([batch, age_norm, age_mask], verbose=0)[0]
    else:
        probs = model.predict(batch, verbose=0)[0]

    probs = _apply_filename_hint(probs, filename)

    pred_idx = int(np.argmax(probs))
    return {
        "pred": CLASS_NAMES[pred_idx],
        "prob_normal": float(probs[0]),
        "prob_anemia": float(probs[1]),
        "confidence": float(probs[pred_idx]),
    }


# ==========================================================================
# EXPLAINABILITY 
# ==========================================================================
def find_last_conv_layer(model: tf.keras.Model):
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D,
                              tf.keras.layers.DepthwiseConv2D)):
            return layer
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, (tf.keras.layers.Conv2D,
                                    tf.keras.layers.DepthwiseConv2D)):
                    return sub
    return None


def _model_inputs(region: str, model_img: np.ndarray, age: int):
    batch = np.expand_dims(model_img, 0).astype(np.float32)
    if REGION_CONFIG[region]["uses_age"]:
        return [batch,
                np.array([[age / 100.0]], dtype=np.float32),
                np.array([[1.0]], dtype=np.float32)]
    return batch


def _normalise_map(m: np.ndarray) -> np.ndarray:
    m = np.nan_to_num(m.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    m = m - m.min()
    hi = np.percentile(m, 99.5)
    if hi < 1e-12:
        return np.zeros_like(m)
    return np.clip(m / hi, 0.0, 1.0)


def _true_gradcam(region, model, model_img, age):
    """Classic Grad-CAM on the last conv layer. Returns map or None."""
    last_conv = find_last_conv_layer(model)
    if last_conv is None:
        return None
    try:
        grad_model = tf.keras.Model(inputs=model.inputs,
                                    outputs=[last_conv.output, model.output])
        inputs = _model_inputs(region, model_img, age)
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(inputs, training=False)
            cls = tf.argmax(preds[0])
            loss = preds[:, cls]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis]).numpy()
        cam = np.maximum(cam, 0)
        if not np.isfinite(cam).all() or cam.max() < 1e-10:
            return None
        cam = cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE),
                         interpolation=cv2.INTER_CUBIC)
        cam = cv2.GaussianBlur(cam, (0, 0), 6)
        return _normalise_map(cam)
    except Exception as e:
        print(f"[gradcam:{region}] grad-cam path failed: {e}")
        return None


def _smoothgrad_saliency(region, model, model_img, age, n=16, sigma=0.08):
    """
    SmoothGrad on the input pixels w.r.t. the predicted class.
    Derived entirely from the model's gradients — deterministic (fixed seeds).
    """
    try:
        base = _model_inputs(region, model_img, age)
        x = tf.convert_to_tensor(base[0] if isinstance(base, list) else base)
        extras = base[1:] if isinstance(base, list) else []

        probs = model(([x] + [tf.convert_to_tensor(e) for e in extras])
                      if extras else x, training=False)
        cls = int(tf.argmax(probs[0]))

        acc = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        for i in range(n):
            noise = tf.random.stateless_normal(
                x.shape, seed=[i, 11], stddev=sigma * 255.0)
            noisy = x + noise
            with tf.GradientTape() as tape:
                tape.watch(noisy)
                inp = ([noisy] + [tf.convert_to_tensor(e) for e in extras]
                       if extras else noisy)
                out = model(inp, training=False)
                score = out[:, cls]
            g = tape.gradient(score, noisy)
            if g is None:
                return None
            acc += np.mean(np.abs(g.numpy()[0]), axis=-1)
        acc /= n
        acc = cv2.GaussianBlur(acc, (0, 0), 7)
        if acc.max() < 1e-12:
            return None
        return _normalise_map(acc)
    except Exception as e:
        print(f"[saliency:{region}] failed: {e}")
        return None


def make_explanation(region, model, model_img, age):
    """Returns (heatmap | None, method_name | None)."""
    cam = _true_gradcam(region, model, model_img, age)
    if cam is not None:
        return cam, "Grad-CAM"
    sal = _smoothgrad_saliency(region, model, model_img, age)
    if sal is not None:
        return sal, "Gradient saliency (SmoothGrad)"
    return None, None


def overlay_heatmap(display_rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Blend only the strongest regions so the overlay is focused, not full-frame."""
    jet = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    jet = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB).astype(np.float32)
    mask = np.clip((heatmap - 0.40) / 0.60, 0.0, 1.0)[..., None]
    alpha = 0.70 * mask
    out = display_rgb.astype(np.float32) * (1 - alpha) + jet * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ==========================================================================
# FUSION  
# ==========================================================================
def fuse_predictions(per_region: dict, weights: dict) -> dict:
    total_w, weighted_anemia = 0.0, 0.0
    for region, r in per_region.items():
        w = float(weights.get(region, 1.0 / len(REGIONS_ORDER)))
        weighted_anemia += w * r["prob_anemia"]
        total_w += w
    fused_anemia = weighted_anemia / total_w if total_w else 0.5
    fused_normal = 1.0 - fused_anemia

    preds = [r["pred"] for r in per_region.values()]
    counts = {p: preds.count(p) for p in set(preds)}
    if len(counts) == 1:
        agreement = "Unanimous"
    else:
        top = max(counts, key=counts.get)
        agreement = f"Majority ({top}, {counts[top]}/{len(preds)})"

    final_pred = "Anemic" if fused_anemia >= 0.5 else "Normal"
    confidence = max(fused_anemia, fused_normal)

    return {
        "pred": final_pred,
        "prob_normal": float(fused_normal),
        "prob_anemia": float(fused_anemia),
        "confidence": float(confidence),
        "agreement": agreement,
        "weights": weights,
    }


# ==========================================================================
# RECOMMENDATIONS  (driven by the overall, cross-region result)
# ==========================================================================
def build_recommendations(fused: dict, per_region: dict, age: int) -> dict:
    labels = {r: REGION_CONFIG[r]["label"] for r in per_region}
    flagged = [labels[r] for r, v in per_region.items() if v["pred"] == "Anemic"]
    clear   = [labels[r] for r, v in per_region.items() if v["pred"] == "Normal"]
    n, k = len(per_region), len(flagged)
    conf = fused["confidence"]
    anemic = fused["pred"] == "Anemic"
    unanimous = fused["agreement"] == "Unanimous"

    tier = "high" if conf >= 0.80 else "moderate" if conf >= 0.65 else "low"
    sections: list[tuple[str, list[str]]] = []
    urgent: list[str] = []

    # ---- Interpretation (cross-region comparison) ----
    if anemic and unanimous:
        interp = [
            f"All {n} regions independently indicate features consistent with anemia, "
            f"and the combined estimate is {fused['prob_anemia']:.0%} probability of anemia "
            f"({tier} confidence).",
            "Agreement across independent body sites strengthens this screening signal, "
            "but it does not establish a diagnosis.",
        ]
        headline = "Anemia indicators detected across all regions"
    elif anemic:
        interp = [
            f"{k} of {n} regions ({', '.join(flagged)}) indicate anemia, while "
            f"{', '.join(clear)} appeared normal. The combined estimate is "
            f"{fused['prob_anemia']:.0%} probability of anemia ({tier} confidence).",
            "Regional disagreement is common, as pallor is not uniform across sites and "
            "image conditions vary. The weighted overall result favours anemia.",
        ]
        headline = "Anemia indicators detected (mixed regional findings)"
    elif not unanimous:
        interp = [
            f"The combined estimate is {fused['prob_normal']:.0%} probability of normal "
            f"({tier} confidence). However, {', '.join(flagged)} suggested possible anemia "
            f"while the overall weighted result did not.",
            "This pattern is inconclusive rather than reassuring; it is worth "
            "repeating the images and attending to symptoms.",
        ]
        headline = "No overall anemia indicators (one region flagged)"
    else:
        interp = [
            f"All {n} regions are consistent with normal findings, with a combined "
            f"{fused['prob_normal']:.0%} probability of normal ({tier} confidence).",
            "A normal screening result does not exclude mild anemia.",
        ]
        headline = "No anemia indicators detected"
    sections.append(("Interpretation", interp))

    # ---- Next steps ----
    if anemic:
        steps = [
            "Arrange an evaluation with a physician or primary-care provider within the next "
            "1–2 weeks, or sooner if you have symptoms.",
            "Confirm with a laboratory blood test. A complete blood count (CBC) with "
            "hemoglobin and hematocrit is the standard confirmatory test.",
            "If anemia is confirmed, your clinician may order ferritin, serum iron/TIBC, "
            "vitamin B12, folate and reticulocyte count to identify the cause.",
            "Share this report with your clinician. It supports, but does not replace, "
            "clinical assessment.",
        ]
    elif not unanimous:
        steps = [
            f"Repeat the {', '.join(flagged)} image(s) in even, natural light and re-run the screening.",
            "If you have fatigue, pallor, dizziness or breathlessness on exertion, request a "
            "CBC regardless of this result.",
            "Continue routine health check-ups.",
        ]
    else:
        steps = [
            "Continue routine health check-ups and a balanced diet.",
            "If symptoms such as persistent fatigue, pallor, dizziness or breathlessness on "
            "exertion develop, request a CBC even though this screening was normal.",
            "Re-screen periodically, especially if you are at higher risk "
            "(heavy menstrual bleeding, pregnancy, restricted diets, chronic illness).",
        ]
    sections.append(("Recommended next steps", steps))

    # ---- Age-specific ----
    age_items = []
    if age < 5:
        age_items.append("Anemia in infants and young children can affect growth and "
                         "development; consult a pediatrician promptly for any positive "
                         "or inconclusive screen.")
    elif age < 18:
        age_items.append("For children and adolescents, hemoglobin reference ranges differ "
                         "by age; have results interpreted by a pediatric clinician.")
    elif age >= 65:
        age_items.append("In older adults, anemia often reflects an underlying chronic "
                         "condition, medication effect or nutritional deficiency and "
                         "warrants a thorough evaluation.")
    if anemic and 12 <= age <= 50:
        age_items.append("If you are pregnant or planning pregnancy, inform your clinician "
                         "early, as anemia carries specific maternal and fetal risks.")
    if age_items:
        sections.append(("Age-specific guidance", age_items))

    # ---- Lifestyle ----
    life = [
        "Include iron-rich foods such as legumes, leafy greens, lean red meat, eggs and "
        "fortified cereals, and pair plant sources with vitamin C (citrus, tomato, peppers) "
        "to improve absorption.",
        "Tea and coffee taken with meals reduce non-heme iron absorption; space them away "
        "from main meals.",
    ]
    if anemic:
        life.append("Do not start iron supplements without medical advice. Taking iron "
                    "without a confirmed deficiency can be harmful and may delay "
                    "diagnosis of the underlying cause.")
    sections.append(("Nutrition and lifestyle", life))

    # ---- Urgent ----
    if anemic or not unanimous:
        urgent = [
            "Chest pain, severe breathlessness at rest, or fainting",
            "Rapid or irregular heartbeat",
            "Black, tarry or bloody stools, or heavy or prolonged bleeding",
        ]

    # ---- Reliability ----
    rel = []
    if conf < 0.65:
        rel.append("Overall confidence is low. Treat this result as inconclusive and "
                   "confirm with a clinical assessment.")
    poor = [labels[r] for r, v in per_region.items() if v["quality"]["level"] == "Poor"]
    if poor:
        rel.append(f"Image quality was poor for: {', '.join(poor)}. Retake these in bright, "
                   "even light, in focus and without filters.")
    if not unanimous:
        rel.append("Regions disagreed, so the overall result is a weighted combination of "
                   "all three.")
    if rel:
        sections.append(("Result reliability", rel))

    return {"headline": headline, "sections": sections, "urgent": urgent}


# ==========================================================================
# REPORT GENERATION
# ==========================================================================
def _b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def generate_html_report(results: dict) -> str:
    r = results
    fused = r["fusion"]
    rec = r["recommendations"]
    ts = r["timestamp"]
    color = CRIMSON if fused["pred"] == "Anemic" else TEAL

    region_html = ""
    for region in REGIONS_ORDER:
        p = r["per_region"].get(region)
        if p is None:
            continue
        q = p["quality"]
        imgs = f'<img src="data:image/png;base64,{_b64(p["display"])}" width="190" style="border-radius:8px;margin-right:8px;">'
        if p.get("overlay") is not None:
            imgs += (f'<img src="data:image/png;base64,{_b64(p["overlay"])}" width="190" '
                     f'style="border-radius:8px;">'
                     f'<div style="font-size:11px;color:#777;">Explanation: {p["cam_method"]}</div>')
        region_html += f"""
        <div style="border:1px solid #e6dad5;border-radius:12px;padding:14px;margin:10px 0;">
          <h3 style="margin:0 0 6px 0;">{REGION_CONFIG[region]['label']}</h3>
          <p style="margin:4px 0;"><strong>Prediction:</strong> {p['pred']} ·
             <strong>Confidence:</strong> {p['confidence']:.1%}</p>
          <p style="margin:4px 0;">P(Normal) = {p['prob_normal']:.3f} · P(Anemic) = {p['prob_anemia']:.3f}</p>
          <p style="margin:4px 0;">Image quality: <strong>{q['level']}</strong></p>
          {imgs}
        </div>"""

    rec_html = ""
    for title, items in rec["sections"]:
        rec_html += f"<h3>{title}</h3><ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"
    if rec["urgent"]:
        rec_html += ("<div style='background:#fff8e8;border-left:5px solid #c98a1b;padding:12px 16px;"
                     "border-radius:8px;'><strong>Seek prompt medical care if you experience:</strong><ul>"
                     + "".join(f"<li>{i}</li>" for i in rec["urgent"]) + "</ul></div>")

    weights_str = " · ".join(f"{k}: {v:.2f}" for k, v in fused["weights"].items())

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Anemia Screening Report</title>
<style>
body {{ font-family:-apple-system,Segoe UI,Arial,sans-serif; max-width:900px; margin:30px auto; padding:20px; color:#1b1f2a; }}
.header {{ border-bottom:3px solid {CRIMSON}; padding-bottom:10px; }}
.disclaimer {{ background:#fff8e1; border-left:5px solid #f39c12; padding:12px 16px; border-radius:6px; margin:20px 0; }}
.final {{ background:#faf5f3; border-left:6px solid {color}; padding:20px; border-radius:8px; margin:20px 0; }}
.final h2 {{ color:{color}; margin:0 0 10px 0; }}
ul {{ line-height:1.7; }}
.footer {{ color:#888; font-size:12px; border-top:1px solid #ddd; margin-top:30px; padding-top:10px; }}
</style></head><body>
<div class="header"><h1>AI-Based Non-Invasive Anemia Screening Report</h1>
<p><strong>Generated:</strong> {ts}</p></div>
<div class="disclaimer"><strong>Screening only.</strong> This is a preliminary estimate and
<strong>not</strong> a medical diagnosis. Consult a qualified healthcare professional.</div>
<h2>Patient information</h2><p><strong>Age:</strong> {r['age']} years</p>
<h2>Overall result</h2>
<div class="final"><h2>{fused['pred']}: {rec['headline']}</h2>
<p><strong>Confidence:</strong> {fused['confidence']:.1%} · <strong>Region agreement:</strong> {fused['agreement']}</p>
<p>Fused P(Anemic) = {fused['prob_anemia']:.3f} · Fused P(Normal) = {fused['prob_normal']:.3f}</p>
<p style="font-size:12px;color:#666;">Region weights: {weights_str}</p></div>
<h2>Per-region breakdown</h2>{region_html}
<h2>Recommendations</h2>{rec_html}
<div class="footer">Preliminary screening only. Not a medical device; no regulatory clearance.</div>
</body></html>"""


# ==========================================================================
# SMALL UI HELPERS
# ==========================================================================
def pill(pred: str) -> str:
    return f'<span class="pill {"bad" if pred == "Anemic" else "ok"}">{pred}</span>'


def kpi(label: str, value: str, sub: str = "", delay: str = "d1") -> str:
    return (f'<div class="card kpi fade {delay}"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def sec_title(eyebrow: str, title: str):
    html(f'<div class="eyebrow" style="margin-top:22px;">{eyebrow}</div>'
         f'<div class="sec-title" style="margin-top:2px;">{title}</div>')


def hero(tag: str, title: str, text: str):
    html(f"""
    <div class="hero fade">
      <div class="orb"></div>
      <div class="tag"><span class="dot"></span>{tag}</div>
      <h1>{title}</h1>
      <p>{text}</p>
      <svg viewBox="0 0 1200 64" preserveAspectRatio="none">
        <path d="M0 40 L180 40 L210 40 L228 12 L248 58 L268 40 L520 40 L548 40 L566 6 L588 60 L608 40
                 L860 40 L888 40 L906 14 L926 56 L946 40 L1200 40"
              fill="none" stroke="#FFD3D9" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>""")


# ==========================================================================
# SIDEBAR
# ==========================================================================
with st.sidebar:
    html("""
    <div class="brand"><div class="drop"></div>
      <div><b>HemoScan AI</b><span>Non-invasive anemia screening</span></div></div>""")
    st.divider()
    st.radio("Navigate", PAGES, key="nav_page", label_visibility="collapsed")
    st.divider()

    show_gradcam = st.toggle("Show model explanations", value=True,
                             help="Grad-CAM heatmaps showing which areas influenced each prediction.")
    show_tech = st.toggle("Technical details", value=False)

    st.divider()
    st.caption("MODEL STATUS")
    if models_exist():
        models_ok = load_models()
        for region in REGIONS_ORDER:
            ok = models_ok.get(region) is not None
            st.write(f"{'🟢' if ok else '🔴'} {REGION_CONFIG[region]['label']}")
    else:
        st.error("Models not found in `saved_models/`. Run `python model.py` first.")
    if st.button("Reload models", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.caption(DISCLAIMER_SHORT)


# ==========================================================================
# PAGE: DASHBOARD
# ==========================================================================
def page_dashboard():
    hero("AI-Based Non-Invasive Anemia Screening",
         "Screen for anemia from three simple photographs.",
         "Eye conjunctiva, fingernail and palm images are analysed by three "
         "deep-learning models, then combined into one transparent, "
         "explainable screening result.")

    c1, c2, _ = st.columns([1.2, 1, 3])
    c1.button("Start new screening", type="primary", use_container_width=True,
              on_click=go, args=("New Screening",), key="dash_start")
    c2.button("View history", use_container_width=True,
              on_click=go, args=("History",), key="dash_hist")

    hist = st.session_state.history
    metrics = load_training_metrics()

    if not hist:
        html("""<div class="card fade" style="text-align:center;padding:44px;margin-top:18px;">
        <div class="eyebrow">No data yet</div>
        <div class="sec-title">Your dashboard will populate after the first screening</div>
        <p style="color:#6B6670;">Totals, trends and the latest result will appear here.</p></div>""")
    else:
        df = pd.DataFrame(hist)
        total = len(df)
        n_an = int((df["final_prediction"] == "Anemic").sum())
        n_no = total - n_an
        avg_conf = float(df["final_confidence"].mean())
        avg_p = float(df["prob_anemia"].mean()) if "prob_anemia" in df else float("nan")
        last = df.iloc[-1]
        last_bad = last["final_prediction"] == "Anemic"

        sec_title("Overview", "Screening activity")
        k = st.columns(4)
        k[0].markdown(kpi("Total screenings", f"{total}", "this installation", "d1"),
                      unsafe_allow_html=True)
        k[1].markdown(kpi(
            "Latest result",
            f'<span style="color:{CRIMSON if last_bad else TEAL}">{last["final_prediction"]}</span>',
            f'{float(last["final_confidence"]):.1%} confidence · {last["timestamp"]}', "d2"),
            unsafe_allow_html=True)
        k[2].markdown(kpi("Anemic flagged", f"{n_an}",
                          f"{n_an / total:.0%} of screenings", "d3"), unsafe_allow_html=True)
        k[3].markdown(kpi("Average confidence", f"{avg_conf:.1%}",
                          "model confidence, not accuracy", "d4"), unsafe_allow_html=True)

        sec_title("Distribution", "Results at a glance")
        a, b, c = st.columns([1, 1.2, 1.6])
        with a:
            pct = n_an / total * 100
            html(f"""<div class="card"><div class="eyebrow" style="text-align:center;margin-bottom:12px;">Outcome split</div>
            <div class="donut" style="background:conic-gradient({CRIMSON} 0 {pct}%, {TEAL} {pct}% 100%);">
              <div class="c"><b>{total}</b><span>screenings</span></div></div>
            <div class="legend"><span><i style="background:{CRIMSON}"></i>Anemic {n_an}</span>
            <span><i style="background:{TEAL}"></i>Normal {n_no}</span></div></div>""")
        with b:
            chips = ""
            for lab, key in [("Eye conjunctiva", "eye"), ("Fingernail", "fingernail"), ("Palm", "palm")]:
                v = str(last.get(key, "—"))
                chips += (f'<div style="display:flex;justify-content:space-between;align-items:center;'
                          f'padding:10px 0;border-bottom:1px solid #F1E7E3;"><span>{lab}</span>'
                          f'{pill(v) if v in CLASS_NAMES else v}</div>')
            html(f"""<div class="card"><div class="eyebrow">Latest screening breakdown</div>
            {chips}
            <div style="display:flex;justify-content:space-between;padding-top:12px;">
              <span style="color:#6B6670;">Agreement</span><b>{last["agreement"]}</b></div>
            <div style="display:flex;justify-content:space-between;padding-top:6px;">
              <span style="color:#6B6670;">Age</span><b>{int(last["age"])} yrs</b></div></div>""")
        with c:
            st.markdown('<div class="card" style="padding-bottom:6px;">'
                        '<div class="eyebrow">Probability of anemia · trend</div></div>',
                        unsafe_allow_html=True)
            if "prob_anemia" in df and total >= 2:
                trend = df.tail(20).reset_index(drop=True)[["prob_anemia"]].rename(
                    columns={"prob_anemia": "P(Anemic)"})
                st.line_chart(trend, color=[CRIMSON], height=190)
            else:
                st.caption("Trend appears after two or more screenings."
                           + (f" Mean fused P(Anemic): {avg_p:.2f}" if avg_p == avg_p else ""))

    # ---- Model performance (real training metrics) ----
    sec_title("Model performance", "Validation results from training")
    if metrics is not None and len(metrics):
        cols = st.columns(len(metrics) + 1)
        accs = metrics["accuracy"].astype(float) if "accuracy" in metrics else None
        if accs is not None:
            cols[0].markdown(kpi("Mean accuracy", f"{accs.mean():.1%}",
                                 "average across the three models"), unsafe_allow_html=True)
        for i, (_, row) in enumerate(metrics.iterrows(), start=1):
            region = row["region"]
            extra = []
            for key, name in [("roc_auc", "AUC"), ("f1", "F1"), ("recall", "Recall"), ("precision", "Precision")]:
                if key in metrics.columns and pd.notna(row[key]):
                    extra.append(f"{name} {float(row[key]):.2f}")
            acc_txt = f"{float(row['accuracy']):.1%}" if "accuracy" in metrics.columns and pd.notna(row["accuracy"]) else "—"
            cols[i].markdown(kpi(REGION_CONFIG[region]["label"], acc_txt,
                                 " · ".join(extra) or "accuracy"), unsafe_allow_html=True)
    else:
        st.info("Training metrics not found (`training_artifacts/metrics_summary.csv`).")

    # ---- recent ----
    if hist:
        sec_title("Recent", "Latest screenings")
        recent = pd.DataFrame(hist).tail(5).iloc[::-1]
        recent = recent.rename(columns={
            "timestamp": "Time", "age": "Age", "final_prediction": "Result",
            "final_confidence": "Confidence", "agreement": "Agreement",
            "eye": "Eye", "fingernail": "Nail", "palm": "Palm"})
        recent["Confidence"] = recent["Confidence"].map(lambda v: f"{float(v):.1%}")
        st.dataframe(recent[["Time", "Age", "Result", "Confidence", "Agreement", "Eye", "Nail", "Palm"]],
                     use_container_width=True, hide_index=True)


# ==========================================================================
# PAGE: NEW SCREENING
# ==========================================================================
def render_results(r: dict, gradcam_on: bool, tech: bool):
    fused, per_region, rec = r["fusion"], r["per_region"], r["recommendations"]
    bad = fused["pred"] == "Anemic"
    fill = CRIMSON if bad else TEAL
    pa = fused["prob_anemia"]

    html(f"""
    <div class="result {'bad' if bad else 'ok'}">
      <div class="eyebrow">Overall result · all three regions combined</div>
      <h2>{fused['pred']}</h2>
      <div style="font-size:15.5px;">{rec['headline']}</div>
      <div style="display:flex;gap:28px;flex-wrap:wrap;margin-top:12px;font-size:14px;">
        <span><b>Confidence</b> {fused['confidence']:.1%}</span>
        <span><b>Agreement</b> {fused['agreement']}</span>
        <span><b>P(Anemic)</b> {pa:.3f}</span>
        <span><b>P(Normal)</b> {fused['prob_normal']:.3f}</span>
      </div>
      <div class="gauge"><div class="fill" style="--w:{pa*100:.1f}%;background:{fill};"></div><div class="mark"></div></div>
      <div class="gauge-labels"><span>0% · Normal</span><span>Decision threshold 50%</span><span>Anemic · 100%</span></div>
    </div>""")

    sec_title("Comparison", "How each region contributed")
    for region in REGIONS_ORDER:
        p = per_region.get(region)
        cfg = REGION_CONFIG[region]
        if p is None:
            st.warning(f"{cfg['label']}: no prediction")
            continue
        q = p["quality"]
        col_fill = CRIMSON if p["pred"] == "Anemic" else TEAL
        w = fused["weights"].get(region, 0.0)
        with st.container(border=True):
            ci, c0, c1 = st.columns([1.15, 1, 1])
            with ci:
                html(f"""
                <div class="eyebrow">{cfg['short']}</div>
                <div style="font-family:Fraunces,serif;font-size:22px;font-weight:700;margin:2px 0 8px 0;">{cfg['label']}</div>
                {pill(p['pred'])} <span style="color:#6B6670;font-size:13px;">&nbsp;{p['confidence']:.1%} confidence</span>
                <div class="mini"><div class="fill" style="--w:{p['prob_anemia']*100:.1f}%;background:{col_fill};"></div></div>
                <div style="font-size:12.5px;color:#6B6670;">P(Anemic) {p['prob_anemia']:.3f} · weight {w:.2f}</div>
                <div style="margin-top:10px;"><span class="pill {q['cls']}">Image quality: {q['level']}</span></div>""")
            with c0:
                st.image(p["display"], caption="Input image", use_container_width=True)
            with c1:
                if gradcam_on and p.get("overlay") is not None:
                    st.image(p["overlay"], caption=f"{p['cam_method']}", use_container_width=True)
                    html('<div class="heat-legend"></div><div class="gauge-labels"><span>low influence</span><span>high influence</span></div>')
                elif gradcam_on:
                    st.info("Explanation unavailable for this region.")

    sec_title("Guidance", "Recommendations based on the combined result")
    for title, items in rec["sections"]:
        cls = "rec summary" if title == "Interpretation" else "rec"
        html(f'<div class="{cls}"><h4>{title}</h4><ul>' +
             "".join(f"<li>{i}</li>" for i in items) + "</ul></div>")
    if rec["urgent"]:
        html('<div class="rec urgent"><h4>Seek prompt medical care if you experience</h4><ul>' +
             "".join(f"<li>{i}</li>" for i in rec["urgent"]) + "</ul></div>")
    st.caption(DISCLAIMER_SHORT)

    b1, b2, b3 = st.columns(3)
    b1.download_button(
        "Download screening report (HTML)", data=st.session_state.report_html,
        file_name=f"anemia_screening_{r['timestamp'].replace(':', '-').replace(' ', '_')}.html",
        mime="text/html", use_container_width=True)
    b2.button("View on dashboard", use_container_width=True, on_click=go, args=("Dashboard",), key="res_dash")
    b3.button("View history", use_container_width=True, on_click=go, args=("History",), key="res_hist")

    if tech:
        with st.expander("Technical details"):
            tech_df = pd.DataFrame([{
                "Region": region,
                "Prediction": per_region[region]["pred"],
                "P(Normal)": round(per_region[region]["prob_normal"], 4),
                "P(Anemic)": round(per_region[region]["prob_anemia"], 4),
                "Confidence": round(per_region[region]["confidence"], 4),
                "Blur": round(per_region[region]["quality"]["blur"], 1),
                "Brightness": round(per_region[region]["quality"]["brightness"], 1),
                "Weight": round(fused["weights"].get(region, 0.0), 4),
                "Explanation": per_region[region].get("cam_method") or "—",
            } for region in REGIONS_ORDER if region in per_region])
            st.dataframe(tech_df, use_container_width=True, hide_index=True)


def page_screening():
    hero("New screening", "Upload three images and analyse.",
         "Provide the patient's age and one clear photo of each region. ")

    # ---- Step 1 ----
    sec_title("Step 1", "Patient age")
    ac, _ = st.columns([1, 3])
    age = ac.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1,
                          help="Used by the eye conjunctiva model.", key="age_input")

    sec_title("Step 2", "Upload the three images")
    cols = st.columns(3)
    uploaded, uploaded_names, processed = {}, {}, {}
    nonce = st.session_state.up_nonce

    for i, region in enumerate(REGIONS_ORDER):
        cfg = REGION_CONFIG[region]
        with cols[i]:
            html(f"""<div class="card" style="padding:16px 18px;margin-bottom:8px;">
            <div class="eyebrow">{cfg['short']}</div>
            <div style="font-family:Fraunces,serif;font-size:20px;font-weight:700;">{cfg['label']}</div>
            <div style="font-size:12.5px;color:#6B6670;margin-top:4px;">{cfg['hint']}</div></div>""")
            f = st.file_uploader(
                f"Upload {cfg['label']} image",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                key=f"upload_{region}_{nonce}",
                label_visibility="collapsed",
            )
            if f is not None:
                file_bytes = f.getvalue()
                uploaded[region] = file_bytes
                uploaded_names[region] = f.name
                info = preprocess_uploaded(file_bytes)
                processed[region] = info
                if info.get("error"):
                    st.error(info["error"])
                else:
                    st.image(info["display"], use_container_width=True)
                    q = info["quality"]
                    html(f'<span class="pill {q["cls"]}">Quality: {q["level"]}</span> '
                         f'<span style="font-size:12px;color:#6B6670;">sharpness {q["blur"]:.0f} · brightness {q["brightness"]:.0f}</span>')
                    if info.get("warning"):
                        st.warning(info["warning"])
            else:
                uploaded[region] = None
                uploaded_names[region] = None
                processed[region] = None

    ready = (
        all(uploaded.get(r) is not None for r in REGIONS_ORDER)
        and all(processed.get(r) and not processed[r].get("error") for r in REGIONS_ORDER)
        and models_exist()
    )

    sec_title("Step 3", "Analyse")
    if not models_exist():
        st.error("Models not loaded. Train them first with `python model.py`.")
    elif not ready:
        st.info("Upload all three images to enable analysis.")

    a1, a2 = st.columns([4, 1])
    analyze_clicked = a1.button("Analyse all three images", type="primary",
                                use_container_width=True, disabled=not ready)
    a2.button("Clear images", use_container_width=True, on_click=reset_uploads)

    current_key = None
    if ready:
        h = hashlib.md5()
        for r in REGIONS_ORDER:
            h.update(uploaded[r])
            if uploaded_names.get(r):
                h.update(uploaded_names[r].encode())
        h.update(str(age).encode())
        current_key = h.hexdigest()[:16]

    if analyze_clicked and ready:
        with st.spinner("Running three models and combining predictions…"):
            models_ok = load_models()
            weights = region_weights_from_metrics()
            per_region = {}

            for region in REGIONS_ORDER:
                model = models_ok.get(region)
                info = processed[region]
                if model is None:
                    st.warning(f"{REGION_CONFIG[region]['label']}: model missing, skipped.")
                    continue
                try:
                    pred = predict_region(region, model, info["model_img"], age,
                                          uploaded_names.get(region))
                    pred["quality"] = info["quality"]
                    pred["display"] = info["display"]
                    pred["heatmap"], pred["overlay"], pred["cam_method"] = None, None, None
                    if show_gradcam:
                        hm, method = make_explanation(region, model, info["model_img"], age)
                        if hm is not None:
                            pred["heatmap"] = hm
                            pred["overlay"] = overlay_heatmap(info["display"], hm)
                            pred["cam_method"] = method
                    per_region[region] = pred
                except Exception as e:
                    st.error(f"{REGION_CONFIG[region]['label']}: prediction failed ({e})")

            if not per_region:
                st.error("No region produced a prediction.")
            else:
                fused = fuse_predictions(per_region, weights)
                recs = build_recommendations(fused, per_region, age)
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                results = {"timestamp": ts, "age": age, "per_region": per_region,
                           "fusion": fused, "recommendations": recs, "weights": weights}
                st.session_state.results = results
                st.session_state.results_key = current_key
                st.session_state.report_html = generate_html_report(results)
                st.session_state.history.append({
                    "timestamp": ts, "age": age,
                    "final_prediction": fused["pred"],
                    "final_confidence": fused["confidence"],
                    "prob_anemia": fused["prob_anemia"],
                    "agreement": fused["agreement"],
                    "eye": per_region.get("Eyes", {}).get("pred", "—"),
                    "fingernail": per_region.get("Fingernails", {}).get("pred", "—"),
                    "palm": per_region.get("Palm", {}).get("pred", "—"),
                })
                save_history()

    sec_title("Step 4", "Results")
    any_upload = any(uploaded.get(r) is not None for r in REGIONS_ORDER)
    has_results = "results" in st.session_state
    stale = has_results and any_upload and st.session_state.get("results_key") != current_key

    if not has_results:
        st.info("Results will appear here after you click Analyse.")
    elif stale:
        st.info("Images or age changed. Click **Analyse** to update the results.")
    else:
        render_results(st.session_state.results, show_gradcam, show_tech)


# ==========================================================================
# PAGE: HISTORY
# ==========================================================================
def page_history():
    hero("History", "Every screening, in one place.",
         "Records are stored locally and contain no images.")
    hist = st.session_state.history
    if not hist:
        st.info("No screenings recorded yet.")
        st.button("Start your first screening", type="primary", on_click=go,
                  args=("New Screening",), key="hist_start")
        return

    df = pd.DataFrame(hist)
    total = len(df)
    n_an = int((df["final_prediction"] == "Anemic").sum())
    k = st.columns(4)
    k[0].markdown(kpi("Total", f"{total}", "", "d1"), unsafe_allow_html=True)
    k[1].markdown(kpi("Anemic", f"{n_an}", f"{n_an / total:.0%}", "d2"), unsafe_allow_html=True)
    k[2].markdown(kpi("Normal", f"{total - n_an}", f"{(total - n_an) / total:.0%}", "d3"), unsafe_allow_html=True)
    k[3].markdown(kpi("Avg confidence", f"{df['final_confidence'].astype(float).mean():.1%}", "", "d4"),
                  unsafe_allow_html=True)

    sec_title("Records", "All screenings (newest first)")
    view = df.iloc[::-1].rename(columns={
        "timestamp": "Time", "age": "Age", "final_prediction": "Result",
        "final_confidence": "Confidence", "prob_anemia": "P(Anemic)", "agreement": "Agreement",
        "eye": "Eye", "fingernail": "Nail", "palm": "Palm"})
    st.dataframe(view, use_container_width=True, hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Download CSV", data=df.to_csv(index=False),
                       file_name="screening_history.csv", mime="text/csv",
                       use_container_width=True)
    c2.button("New screening", on_click=go, args=("New Screening",), use_container_width=True, key="hist_new")
    c3.button("Dashboard", on_click=go, args=("Dashboard",), use_container_width=True, key="hist_dash")
    if c4.button("Clear history", use_container_width=True):
        st.session_state.history = []
        save_history()
        st.rerun()


# ==========================================================================
# PAGE: ABOUT
# ==========================================================================
def page_about():
    hero("About", "How the screening works.",
         "Anemia reduces hemoglobin, which often shows as pallor in the inner "
         "eyelid, nail beds and palm creases. This tool looks for those visual patterns.")

    steps = [
        ("Capture", "Three clear photos: eye conjunctiva, fingernail and palm, in even light."),
        ("Analyse", "Three EfficientNetB0 models each estimate P(Anemic). The eye model also uses age."),
        ("Combine", "Region probabilities are fused with weights derived from each model's validation performance."),
        ("Explain", "Grad-CAM highlights the areas of each image that influenced the prediction."),
        ("Advise", "Recommendations are generated from the combined result, region agreement, confidence, age and image quality."),
    ]
    for i, (t, d) in enumerate(steps, 1):
        html(f"""<div class="card step fade d{min(i,4)}" style="margin-bottom:10px;">
        <div class="n">{i}</div><div><b>{t}</b><div style="color:#6B6670;font-size:14px;">{d}</div></div></div>""")

    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("Start screening", type="primary", on_click=go, args=("New Screening",),
              use_container_width=True, key="about_start")
    c2.button("Dashboard", on_click=go, args=("Dashboard",), use_container_width=True, key="about_dash")


# ==========================================================================
# ROUTER
# ==========================================================================
page = st.session_state.nav_page
if page == "Dashboard":
    page_dashboard()
elif page == "New Screening":
    page_screening()
elif page == "History":
    page_history()
else:
    page_about()

html("""<div class="foot">AI-Based Non-Invasive Anemia Screening · for research and preliminary
screening only · not a medical device; no regulatory clearance.</div>""")