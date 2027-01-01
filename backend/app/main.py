import os
import io
import json
import time
import base64
import glob
import re
import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort

APP_VERSION = "3.0.0"

app = FastAPI(
    title="LeukemiaVision AI: ALL Screening & Decision Support",
    description=(
        "AI-assisted screening and clinical decision-support prototype using "
        "ONNX Runtime inference and closed-form Grad-CAM explainability on "
        "peripheral blood-smear images. Not a medical diagnosis."
    ),
    version=APP_VERSION,
)

raw_origins = os.environ.get("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=(allowed_origins != ["*"]),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Resolve paths relative to repository root or backend directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "production.onnx")
MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    alt_path = os.path.join(os.path.dirname(__file__), "..", "models", "production.onnx")
    if os.path.exists(alt_path):
        MODEL_PATH = alt_path

MODEL_DIR = os.path.dirname(os.path.abspath(MODEL_PATH))
CLASSIFIER_WEIGHTS_PATH = os.path.join(MODEL_DIR, "classifier_weights.npy")
METADATA_PATH = os.path.join(MODEL_DIR, "production_metadata.json")

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
ALLOWED_MIME_PREFIXES = ("image/",)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MEDICAL_DISCLAIMER = (
    "AI-assisted decision support only — not a diagnosis. Results must be reviewed "
    "by a qualified healthcare professional and interpreted together with clinical "
    "history, laboratory findings, morphology, and other appropriate diagnostic investigations."
)
COMPLIANCE_TEXT = "Research & Screening Prototype • Subject-Disjoint C-NMC 2019 Evaluation • Dept of AI & ML"

# Load ONNX model, classifier weights, and verified metadata ONCE at startup
session = None
input_name = None
if os.path.exists(MODEL_PATH):
    try:
        session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        print(f"[STARTUP] Loaded ONNX model: {MODEL_PATH} (input={input_name})")
    except Exception as e:
        print(f"[STARTUP] Failed to load ONNX model: {e}")

classifier_weights = None
if os.path.exists(CLASSIFIER_WEIGHTS_PATH):
    try:
        classifier_weights = np.load(CLASSIFIER_WEIGHTS_PATH).astype(np.float32)
        print(f"[STARTUP] Loaded classifier weights: {CLASSIFIER_WEIGHTS_PATH} shape={classifier_weights.shape}")
    except Exception as e:
        print(f"[STARTUP] Failed to load classifier weights: {e}")

model_metadata = {}
if os.path.exists(METADATA_PATH):
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            model_metadata = json.load(f)
        print(f"[STARTUP] Loaded metadata: {METADATA_PATH} (version={model_metadata.get('model_version')})")
    except Exception as e:
        print(f"[STARTUP] Failed to load metadata: {e}")

# Optional 4-class B-ALL subtype model (Benign, Early Pre-B, Pre-B, Pro-B)
SUBTYPES_MODEL_PATH = os.path.join(MODEL_DIR, "subtypes.onnx")
SUBTYPES_META_PATH = os.path.join(MODEL_DIR, "subtypes_metadata.json")
subtypes_session = None
subtypes_input_name = None
subtypes_metadata = {}
if os.path.exists(SUBTYPES_MODEL_PATH):
    try:
        subtypes_session = ort.InferenceSession(SUBTYPES_MODEL_PATH, providers=["CPUExecutionProvider"])
        subtypes_input_name = subtypes_session.get_inputs()[0].name
        print(f"[STARTUP] Loaded 4-class subtype model: {SUBTYPES_MODEL_PATH}")
    except Exception as e:
        print(f"[STARTUP] Failed to load 4-class subtype model: {e}")
if os.path.exists(SUBTYPES_META_PATH):
    try:
        with open(SUBTYPES_META_PATH, "r", encoding="utf-8") as f:
            subtypes_metadata = json.load(f)
    except Exception:
        pass


def get_temperature() -> float:
    t = model_metadata.get("temperature", 1.0)
    try:
        t = float(t)
        return t if (np.isfinite(t) and t > 0.05) else 1.0
    except Exception:
        return 1.0


def get_uncertainty_band():
    band = model_metadata.get("uncertainty_band", [0.35, 0.65])
    if isinstance(band, list) and len(band) == 2:
        return float(band[0]), float(band[1])
    return 0.35, 0.65


def sanitize_filename(name: str) -> str:
    base = os.path.basename(name or "cell.png")
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:100]


def validate_upload_bytes(contents: bytes, filename: str, content_type: str = None) -> Image.Image:
    if not contents or len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Payload too large. Maximum file size is 10 MB.")

    ext = os.path.splitext(filename or "")[1].lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Supported: BMP, PNG, JPEG, TIFF, WEBP.",
        )
    if content_type and content_type != "application/octet-stream":
        if not any(content_type.lower().startswith(p) for p in ALLOWED_MIME_PREFIXES):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported MIME type '{content_type}'. Upload a valid image file.",
            )

    try:
        probe = Image.open(io.BytesIO(contents))
        probe.verify()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Supported formats: BMP, PNG, JPEG, TIFF, WEBP.",
        )

    w, h = pil_img.size
    if w < 32 or h < 32:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions too small ({w}x{h}). Minimum required is 32x32 pixels.",
        )
    return pil_img


def aspect_safe_pad_to_square(pil_img: Image.Image, pad_color=(0, 0, 0)) -> Image.Image:
    w, h = pil_img.size
    if w == h:
        return pil_img
    max_dim = max(w, h)
    new_img = Image.new("RGB", (max_dim, max_dim), pad_color)
    new_img.paste(pil_img, ((max_dim - w) // 2, (max_dim - h) // 2))
    return new_img


def preprocess_image(pil_img: Image.Image, target_size=(224, 224)) -> np.ndarray:
    """Shared authoritative preprocessing matching training/preprocess.py."""
    squared = aspect_safe_pad_to_square(pil_img)
    resized = squared.resize(target_size, Image.Resampling.BICUBIC)
    img_np = np.array(resized, dtype=np.float32) / 255.0
    norm_np = (img_np - IMAGENET_MEAN) / IMAGENET_STD
    chw_np = np.transpose(norm_np, (2, 0, 1))
    return np.expand_dims(chw_np, axis=0).astype(np.float32)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def apply_jet_colormap(gray_01: np.ndarray) -> np.ndarray:
    """Lightweight pure-NumPy Jet colormap (no matplotlib runtime dependency)."""
    v = np.clip(gray_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def generate_neural_gradcam(
    pil_img: Image.Image,
    feat_map: np.ndarray,
    weights: np.ndarray,
    class_idx: int = 1,
    alpha: float = 0.45,
):
    """
    Computes TRUE closed-form Grad-CAM for a Global Average Pooling CNN:
        CAM_c(i, j) = ReLU( sum_k w_{c, k} * A_k(i, j) )
    Strictly derived from the ONNX model's actual convolutional feature map
    and linear classifier weights. No heuristic Gaussian fallback.
    """
    if feat_map is None or feat_map.ndim != 4:
        return None

    feat = feat_map[0]  # (C, H, W)
    C = feat.shape[0]
    if weights is not None and weights.ndim == 2 and weights.shape[1] == C and 0 <= class_idx < weights.shape[0]:
        w = weights[class_idx]
        cam = np.tensordot(w, feat, axes=(0, 0))
        method_label = "Closed-form Grad-CAM (GAP linear weights × last conv feature map)"
    else:
        cam = np.mean(feat, axis=0)
        method_label = "Mean channel activation map (last conv feature map)"

    cam = np.maximum(cam, 0.0)
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
    c_min, c_max = float(np.min(cam)), float(np.max(cam))
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros_like(cam)

    # Note: image was padded to square before resizing, so un-pad CAM to match original aspect ratio
    w_orig, h_orig = pil_img.size
    max_dim = max(w_orig, h_orig)
    cam_sq = Image.fromarray((cam * 255.0).astype(np.uint8), mode="L").resize(
        (max_dim, max_dim), Image.Resampling.BILINEAR
    )
    if w_orig != h_orig:
        x0 = (max_dim - w_orig) // 2
        y0 = (max_dim - h_orig) // 2
        cam_pil = cam_sq.crop((x0, y0, x0 + w_orig, y0 + h_orig))
    else:
        cam_pil = cam_sq

    cam_norm = np.array(cam_pil, dtype=np.float32) / 255.0
    hm_rgb = apply_jet_colormap(cam_norm)
    heatmap_img = Image.fromarray(hm_rgb, mode="RGB")
    overlay = Image.blend(pil_img.convert("RGB"), heatmap_img, alpha=alpha)

    def to_b64(img):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    target_layer = "EfficientNet-B0 features[-1] (1280×7×7)" if C == 1280 else f"Last Conv Layer ({C}×{feat.shape[1]}×{feat.shape[2]})"
    return {
        "method": method_label,
        "layer": target_layer,
        "target_class": "ALL" if class_idx == 1 else "HEM",
        "opacity": alpha,
        "heatmap_b64": to_b64(heatmap_img),
        "overlay_b64": to_b64(overlay),
        "focus_summary": (
            "Explanatory visualization showing spatial regions of the last convolutional "
            "feature map weighted by the classifier for the predicted class. Does not prove "
            "clinical correctness or perform pixel-level segmentation."
        ),
    }


def extract_morphology_metrics(pil_img: Image.Image) -> dict:
    """
    Approximate heuristic cytomorphological pixel descriptors (for exploratory UI context only;
    NOT used to override the neural model's prediction).
    """
    img_np = np.array(pil_img.convert("RGB"), dtype=np.float32)
    h, w, _ = img_np.shape
    r, g, b = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
    purple_intensity = (r - g) + (b - g)

    is_light_bg = float(np.mean(img_np[:8, :8])) > 100.0
    if is_light_bg:
        nuc_mask = purple_intensity > 38.0
        cyto_mask = (purple_intensity > 14.0) & (~nuc_mask)
    else:
        fg_mask = (r + g + b) > 35.0
        nuc_mask = fg_mask & (purple_intensity > 30.0)
        cyto_mask = fg_mask & (~nuc_mask)

    n_nuc = int(np.sum(nuc_mask))
    n_cyto = int(np.sum(cyto_mask))
    total_cell = max(1, n_nuc + n_cyto)
    nc_ratio = round(float(np.clip(n_nuc / total_cell, 0.0, 1.0)), 3)

    gray = np.mean(img_np, axis=2)
    if n_nuc > 10:
        nuc_gray = gray[nuc_mask]
        chromatin_mean = round(float(255.0 - np.mean(nuc_gray)), 1)
        chromatin_dispersion = round(float(np.std(nuc_gray)), 1)
    else:
        chromatin_mean = 0.0
        chromatin_dispersion = 0.0

    diam_est = round(float(10.0 + (np.sqrt(total_cell) * 0.12)), 1)
    cell_diameter_um = round(float(np.clip(diam_est, 5.0, 30.0)), 1)

    return {
        "nc_ratio": nc_ratio,
        "chromatin_density": chromatin_mean,
        "chromatin_dispersion": chromatin_dispersion,
        "total_cell_pixels": total_cell,
        "cell_area_pct": round(float((total_cell / max(1, h * w)) * 100.0), 1),
        "cell_diameter_um": cell_diameter_um,
        "note": "Approximate pixel-level descriptors (not clinically calibrated microscopy measurements).",
    }


def determine_fab_context(all_prob: float, morphology: dict) -> dict:
    """
    Exploratory morphological context note only.
    NOTE: C-NMC 2019 provides binary labels (ALL vs HEM), NOT FAB L1/L2/L3 labels,
    so any subtype comment is heuristic/educational context and NOT a trained subtype prediction.
    """
    if all_prob < 0.50:
        return {
            "stage": "HEM / Normal pattern (binary model)",
            "subclassification": "No malignant blast pattern above threshold",
            "clinical_significance": "Heuristic context only — C-NMC 2019 model is binary (ALL vs HEM).",
            "risk_tier": "Lower screening probability",
            "stage_probabilities": {
                "HEM_Benign": round(1.0 - all_prob, 4),
                "ALL_Pattern": round(all_prob, 4),
            },
        }
    return {
        "stage": "ALL pattern (binary model; FAB subtype not trained)",
        "subclassification": "Binary C-NMC 2019 classifier distinguishes ALL vs HEM only",
        "clinical_significance": (
            "Heuristic morphology context only. Definitive FAB/WHO classification requires "
            "hematopathologist review, immunophenotyping, and cytogenetics."
        ),
        "risk_tier": "Elevated screening probability — review recommended",
        "stage_probabilities": {
            "ALL_Pattern": round(all_prob, 4),
            "HEM_Benign": round(1.0 - all_prob, 4),
        },
    }


def _format_pct(val):
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.1f}%"


@app.get("/health")
def health_check():
    test_m = model_metadata.get("test_metrics_t050", {})
    val_m = model_metadata.get("val_metrics_t050", {})
    return {
        "status": "healthy" if session is not None else "degraded",
        "model_loaded": session is not None,
        "gradcam_weights_loaded": classifier_weights is not None,
        "service": "LeukemiaVision AI Screening & Decision-Support API",
        "model_name": model_metadata.get("model_name", "EfficientNet-B0 Dual-Head (ONNX)"),
        "model_version": model_metadata.get("model_version", APP_VERSION),
        "onnx_engine": f"ONNX Runtime {ort.__version__} (CPU)",
        "metrics_verified": bool(model_metadata),
        "locked_test_metrics": {
            "accuracy": _format_pct(test_m.get("accuracy")),
            "balanced_accuracy": _format_pct(test_m.get("balanced_accuracy")),
            "sensitivity": _format_pct(test_m.get("all_sensitivity")),
            "specificity": _format_pct(test_m.get("hem_specificity")),
            "roc_auc": test_m.get("roc_auc"),
            "val_accuracy": _format_pct(val_m.get("accuracy")),
        } if model_metadata else None,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


@app.get("/samples")
def get_sample_cells():
    """Returns real sample cells from local C-NMC 2019 dataset (if present locally)."""
    all_files = glob.glob(os.path.join(BASE_DIR, "data", "raw", "images", "ALL", "*", "*.bmp"))
    hem_files = glob.glob(os.path.join(BASE_DIR, "data", "raw", "images", "HEM", "*", "*.bmp"))
    samples = []
    for f, c_type, lbl in [(x, "ALL", "C-NMC ALL Blast (Labeled)") for x in all_files[:4]] + [
        (x, "HEM", "C-NMC HEM Normal (Labeled)") for x in hem_files[:4]
    ]:
        try:
            img = Image.open(f).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
            samples.append({
                "id": os.path.basename(f),
                "type": c_type,
                "label": lbl,
                "subject": os.path.basename(os.path.dirname(f)),
                "preview": b64,
            })
        except Exception:
            continue
    return {"samples": samples}


@app.get("/model-info")
def model_info():
    if not model_metadata:
        return {
            "model_name": "Production ONNX Model (metadata missing)",
            "model_version": APP_VERSION,
            "model_loaded": session is not None,
            "metrics_verified": False,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
    return {
        "model_name": model_metadata.get("model_name"),
        "model_key": model_metadata.get("model_key"),
        "model_version": model_metadata.get("model_version"),
        "best_overall_val_model": model_metadata.get("best_overall_val_model"),
        "dataset": model_metadata.get("dataset"),
        "splits_sha256": model_metadata.get("splits_sha256"),
        "train_images": model_metadata.get("train_images"),
        "val_images": model_metadata.get("val_images"),
        "test_images": model_metadata.get("test_images"),
        "temperature": get_temperature(),
        "default_threshold": model_metadata.get("default_threshold", 0.50),
        "screening_threshold_sens90": model_metadata.get("screening_threshold_sens90"),
        "uncertainty_band": list(get_uncertainty_band()),
        "onnx_info": model_metadata.get("onnx_info"),
        "val_metrics_t050": model_metadata.get("val_metrics_t050"),
        "test_metrics_t050": model_metadata.get("test_metrics_t050"),
        "test_metrics_frozen_threshold": model_metadata.get("test_metrics_frozen_threshold"),
        "calibration": model_metadata.get("calibration"),
        "all_models_summary": model_metadata.get("all_models_summary"),
        "subtypes_available": subtypes_session is not None,
        "subtypes_metadata": subtypes_metadata or None,
        "limitations": [
            "Binary classification only (ALL vs HEM); does not distinguish FAB L1/L2/L3 or AML.",
            "Trained and evaluated exclusively on C-NMC 2019 single-cell crops; external validation NOT performed.",
            "Image-only screening prototype; clinical diagnosis requires CBC, morphology, flow cytometry, and genetics.",
            "Grad-CAM highlights influential regions in the last conv layer and does not prove clinical causality.",
        ],
        "compliance": COMPLIANCE_TEXT,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


def process_single_pil_image(pil_img: Image.Image, filename: str = "cell.png", task: str = "binary") -> dict:
    if task == "subtypes":
        if subtypes_session is None:
            raise HTTPException(
                status_code=503,
                detail="4-class subtype model (models/subtypes.onnx) is not installed yet. Run scripts/train_colab_subtypes.py in Colab.",
            )
        w, h = pil_img.size
        batch_np = preprocess_image(pil_img)
        outputs = subtypes_session.run(None, {subtypes_input_name: batch_np})
        logits = outputs[0]
        feat_map = outputs[1] if len(outputs) > 1 else None
        probs = softmax_np(logits)
        class_names = subtypes_metadata.get("class_names", ["Benign", "Early Pre-B", "Pre-B", "Pro-B"])
        pred_idx = int(np.argmax(probs[0]))
        pred_name = class_names[pred_idx] if pred_idx < len(class_names) else f"Class_{pred_idx}"
        conf = float(probs[0, pred_idx])
        benign_prob = float(probs[0, 0])
        all_prob = float(1.0 - benign_prob)
        is_benign = pred_idx == 0

        morphology = extract_morphology_metrics(pil_img)
        cam_data = generate_neural_gradcam(pil_img, feat_map, None, class_idx=pred_idx, alpha=0.45)

        thumb = pil_img.copy()
        thumb.thumbnail((120, 120))
        thumb_buf = io.BytesIO()
        thumb.save(thumb_buf, format="JPEG", quality=80)
        thumb_b64 = f"data:image/jpeg;base64,{base64.b64encode(thumb_buf.getvalue()).decode('utf-8')}"

        return {
            "task": "subtypes",
            "filename": sanitize_filename(filename),
            "prediction": pred_name,
            "class": pred_name,
            "predicted_class": f"{pred_name} (B-ALL Subtype)" if not is_benign else "Benign (Normal)",
            "predicted_subtype": pred_name,
            "probability": round(conf, 4),
            "raw_probability": round(conf, 4),
            "confidence": round(conf, 4),
            "confidence_level": "High" if conf >= 0.85 else "Moderate" if conf >= 0.60 else "Low",
            "review_state": f"{pred_name} pattern detected",
            "review_required": conf < 0.60,
            "alert_type": "success" if is_benign else ("warning" if conf < 0.60 else "danger"),
            "temperature_applied": 1.0,
            "probabilities": {
                "ALL_malignant": round(all_prob, 4),
                "HEM_benign": round(benign_prob, 4),
            },
            "subtype_probabilities": {
                class_names[i]: round(float(probs[0, i]), 4) for i in range(min(len(class_names), probs.shape[1]))
            },
            "fab_staging": {
                "stage": pred_name,
                "subclassification": f"4-class B-ALL maturation classifier ({subtypes_metadata.get('dataset', 'Taleqani Hospital')})",
                "risk_tier": "Lower screening probability" if is_benign else "Elevated B-ALL subtype probability — review recommended",
            },
            "morphology_metrics": morphology,
            "gradcam_available": cam_data is not None,
            "explainability": cam_data,
            "thumbnail_b64": thumb_b64,
            "image_metadata": {"width": w, "height": h},
            "disclaimer": MEDICAL_DISCLAIMER,
        }

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Inference model is not loaded. Please check server configuration.",
        )

    w, h = pil_img.size
    batch_np = preprocess_image(pil_img)
    outputs = session.run(None, {input_name: batch_np})
    logits = outputs[0]
    feat_map = outputs[1] if len(outputs) > 1 else None

    temperature = get_temperature()
    cal_probs = softmax_np(logits / temperature)
    raw_probs = softmax_np(logits)
    all_prob = float(cal_probs[0, 1])
    hem_prob = float(cal_probs[0, 0])
    predicted_idx = 1 if all_prob >= 0.50 else 0
    confidence = float(max(all_prob, hem_prob))

    low_b, high_b = get_uncertainty_band()
    if all_prob >= high_b:
        prediction_text = "ALL pattern detected"
        review_state = "ALL pattern detected"
        confidence_level = "High" if confidence >= 0.85 else "Moderate"
        alert_type = "danger"
        review_required = False
    elif all_prob <= low_b:
        prediction_text = "HEM/normal pattern detected"
        review_state = "HEM/normal pattern detected"
        confidence_level = "High" if confidence >= 0.85 else "Moderate"
        alert_type = "success"
        review_required = False
    else:
        prediction_text = "Low confidence — manual review required"
        review_state = "Low confidence — manual review required"
        confidence_level = "Low (uncertainty band)"
        alert_type = "warning"
        review_required = True

    morphology = extract_morphology_metrics(pil_img)
    fab_info = determine_fab_context(all_prob, morphology)
    cam_data = generate_neural_gradcam(pil_img, feat_map, classifier_weights, class_idx=predicted_idx, alpha=0.45)

    thumb = pil_img.copy()
    thumb.thumbnail((120, 120))
    thumb_buf = io.BytesIO()
    thumb.save(thumb_buf, format="JPEG", quality=80)
    thumb_b64 = f"data:image/jpeg;base64,{base64.b64encode(thumb_buf.getvalue()).decode('utf-8')}"

    return {
        "filename": sanitize_filename(filename),
        "prediction": prediction_text,
        "class": "ALL" if predicted_idx == 1 else "HEM",
        "predicted_class": "ALL (Malignant Blast Pattern)" if predicted_idx == 1 else "HEM (Normal / Benign Pattern)",
        "probability": round(all_prob, 4),
        "raw_probability": round(float(raw_probs[0, 1]), 4),
        "confidence": round(confidence, 4),
        "confidence_level": confidence_level,
        "review_state": review_state,
        "review_required": review_required,
        "alert_type": alert_type,
        "temperature_applied": round(temperature, 4),
        "probabilities": {
            "ALL_malignant": round(all_prob, 4),
            "HEM_benign": round(hem_prob, 4),
        },
        "fab_staging": fab_info,
        "morphology_metrics": morphology,
        "gradcam_available": cam_data is not None,
        "explainability": cam_data,
        "thumbnail_b64": thumb_b64,
        "image_metadata": {"width": w, "height": h},
        "disclaimer": MEDICAL_DISCLAIMER,
    }


def is_widefield_smear(pil_img: Image.Image) -> bool:
    w, h = pil_img.size
    if w >= 280 and h >= 280:
        arr = np.array(pil_img.convert("RGB"), dtype=np.float32)
        lum = np.mean(arr, axis=2)
        return float(np.median(lum)) > 60.0
    return False


def auto_segment_smear(pil_img: Image.Image):
    w, h = pil_img.size
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    purple = (r - g) + (b - g)
    p_thresh = max(28.0, float(np.percentile(purple, 88)))
    thresh = purple > p_thresh
    closed = ndi.binary_closing(thresh, structure=np.ones((5, 5)), iterations=3)
    labeled, _ = ndi.label(closed)
    slices = ndi.find_objects(labeled)
    cell_crops = []
    margin = 22
    for s in slices:
        if s is None:
            continue
        bh = s[0].stop - s[0].start
        bw = s[1].stop - s[1].start
        area = bh * bw
        if 20 <= bh <= int(h * 0.75) and 20 <= bw <= int(w * 0.75) and area >= 450:
            x1 = max(0, s[1].start - margin)
            y1 = max(0, s[0].start - margin)
            x2 = min(w, s[1].stop + margin)
            y2 = min(h, s[0].stop + margin)
            cell_crops.append({
                "crop": pil_img.crop((x1, y1, x2, y2)),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            })
    return cell_crops


def draw_smear_annotations(pil_img: Image.Image, detections) -> str:
    annotated = pil_img.copy()
    draw = ImageDraw.Draw(annotated)
    for det in detections:
        box = det["bbox"]
        is_mal = det["is_malignant"]
        prob = det["prob"]
        color = "#ef4444" if is_mal else "#10b981"
        draw.rectangle(box, outline=color, width=3)
        p_pct = int(prob * 100) if is_mal else int((1.0 - prob) * 100)
        label = f"{'ALL' if is_mal else 'HEM'} {p_pct}%"
        draw.rectangle([box[0], max(0, box[1] - 16), box[0] + 68, box[1]], fill=color)
        draw.text((box[0] + 3, max(0, box[1] - 15)), label, fill="#ffffff")
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=85)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


MAX_BATCH_FILES = 500
MAX_WIDEFIELD_CELLS = 100
MAX_WIDEFIELD_BATCH_CELLS = 40


def _count_tier(c_res: dict) -> str:
    """Returns mutually-exclusive tier ('blast', 'normal', 'indeterminate') matching [low_b, high_b]."""
    p_all = c_res["probabilities"]["ALL_malignant"]
    low_b, high_b = get_uncertainty_band()
    if p_all >= high_b:
        return "blast"
    if p_all <= low_b:
        return "normal"
    return "indeterminate"


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    mode: str = Query("auto", description="auto | single_cell | widefield"),
    task: str = Query("binary", description="binary | subtypes"),
):
    start_time = time.time()
    safe_name = sanitize_filename(file.filename or "cell.png")
    contents = await file.read()
    pil_img = validate_upload_bytes(contents, safe_name, file.content_type)

    should_segment = (mode == "widefield") or (mode == "auto" and is_widefield_smear(pil_img))
    if should_segment:
        segmented_cells = auto_segment_smear(pil_img)
        if len(segmented_cells) >= 2:
            detections, cell_results = [], []
            blasts_count, normal_count, indet_count = 0, 0, 0
            truncated_cells = max(0, len(segmented_cells) - MAX_WIDEFIELD_CELLS)
            for idx, item in enumerate(segmented_cells[:MAX_WIDEFIELD_CELLS]):
                c_res = process_single_pil_image(item["crop"], filename=f"smear_cell_{idx+1}.png", task=task)
                p_all = c_res["probabilities"]["ALL_malignant"]
                tier = _count_tier(c_res)
                if tier == "blast":
                    blasts_count += 1
                elif tier == "normal":
                    normal_count += 1
                else:
                    indet_count += 1
                detections.append({"bbox": item["bbox"], "is_malignant": tier == "blast", "prob": p_all})
                c_res["cell_index"] = idx + 1
                c_res["bbox"] = item["bbox"]
                cell_results.append(c_res)

            total_detected = len(cell_results)
            blast_index_pct = round((blasts_count / total_detected) * 100.0, 1)
            annotated_smear_b64 = draw_smear_annotations(pil_img, detections)

            if blast_index_pct >= 20.0:
                slide_verdict = "Elevated ALL-like cell fraction (>= 20%)"
                slide_alert = "danger"
                rec = "Exploratory screening flag: elevated fraction of ALL-pattern cells. Requires professional hematopathologist review."
            elif blast_index_pct >= 10.0:
                slide_verdict = "Borderline fraction (10–19%) — manual review recommended"
                slide_alert = "warning"
                rec = "Borderline cell fraction detected. Professional blood-smear review advised."
            else:
                slide_verdict = "Predominantly HEM/normal-pattern cells (< 10%)"
                slide_alert = "success"
                rec = "Low fraction of ALL-pattern cells on this exploratory wide-field crop."

            elapsed_ms = round((time.time() - start_time) * 1000, 1)
            low_b, high_b = get_uncertainty_band()
            return {
                "is_widefield_smear": True,
                "filename": safe_name,
                "batch_metadata": {
                    "batch_date": time.strftime("%Y-%m-%d"),
                    "patient_id": "Smear-FOV-01",
                    "total_cells_analyzed": total_detected,
                    "blasts_detected": blasts_count,
                    "normal_cells_detected": normal_count,
                    "indeterminate_cells": indet_count,
                    "blast_index_pct": blast_index_pct,
                    "uncertainty_band": [low_b, high_b],
                    "truncated_count": truncated_cells,
                    "skipped_files": [],
                },
                "total_cells_detected": total_detected,
                "blasts_detected": blasts_count,
                "normal_cells_detected": normal_count,
                "indeterminate_cells": indet_count,
                "blast_index_pct": blast_index_pct,
                "slide_verdict": slide_verdict,
                "slide_alert": slide_alert,
                "clinical_recommendation": rec,
                "annotated_smear_b64": annotated_smear_b64,
                "cells": cell_results,
                "inference_time_ms": elapsed_ms,
                "total_inference_latency_ms": elapsed_ms,
                "model_name": model_metadata.get("model_name", "EfficientNet-B0 Dual-Head (ONNX)"),
                "model_version": model_metadata.get("model_version", APP_VERSION),
                "compliance": COMPLIANCE_TEXT,
                "disclaimer": MEDICAL_DISCLAIMER,
            }

    res = process_single_pil_image(pil_img, filename=safe_name, task=task)
    elapsed_ms = round((time.time() - start_time) * 1000, 1)
    res["is_widefield_smear"] = False
    res["inference_time_ms"] = elapsed_ms
    res["inference_latency_ms"] = elapsed_ms
    res["model_name"] = model_metadata.get("model_name", "EfficientNet-B0 Dual-Head (ONNX)")
    res["model_version"] = model_metadata.get("model_version", APP_VERSION)
    res["threshold"] = model_metadata.get("default_threshold", 0.50)
    res["uncertainty_band"] = list(get_uncertainty_band())
    res["clinical_disclaimer"] = MEDICAL_DISCLAIMER
    res["clinical_compliance"] = COMPLIANCE_TEXT
    return res


@app.post("/predict-batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    batch_date: str = Query(None),
    patient_id: str = Query("Batch-01"),
    mode: str = Query("auto", description="auto | single_cell | widefield"),
    task: str = Query("binary", description="binary | subtypes"),
):
    start_time = time.time()
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    cell_results = []
    skipped_files = []
    blasts_count, normal_count, indet_count = 0, 0, 0
    truncated_count = max(0, len(files) - MAX_BATCH_FILES)

    for f in files[:MAX_BATCH_FILES]:
        safe_name = sanitize_filename(f.filename or "cell.png")
        contents = await f.read()
        try:
            pil_img = validate_upload_bytes(contents, safe_name, f.content_type)
            should_segment = (mode == "widefield") or (mode == "auto" and is_widefield_smear(pil_img))
            if should_segment:
                crops = auto_segment_smear(pil_img)
                if len(crops) >= 2:
                    for idx, sc in enumerate(crops[:MAX_WIDEFIELD_BATCH_CELLS]):
                        c_res = process_single_pil_image(sc["crop"], filename=f"{safe_name}_cell_{idx+1}.png", task=task)
                        c_res["bbox"] = sc["bbox"]
                        cell_results.append(c_res)
                        tier = _count_tier(c_res)
                        if tier == "blast":
                            blasts_count += 1
                        elif tier == "normal":
                            normal_count += 1
                        else:
                            indet_count += 1
                    continue
            c_res = process_single_pil_image(pil_img, filename=safe_name, task=task)
            cell_results.append(c_res)
            tier = _count_tier(c_res)
            if tier == "blast":
                blasts_count += 1
            elif tier == "normal":
                normal_count += 1
            else:
                indet_count += 1
        except HTTPException as exc:
            skipped_files.append({"filename": safe_name, "reason": str(exc.detail)})
            continue

    total_analyzed = len(cell_results)
    if total_analyzed == 0:
        raise HTTPException(status_code=400, detail="No valid blood smear images could be parsed.")

    blast_index_pct = round((blasts_count / total_analyzed) * 100.0, 1)
    if blast_index_pct >= 20.0:
        slide_verdict = "Elevated ALL-like cell fraction (>= 20%)"
        slide_alert = "danger"
        recommendation = "Exploratory screening flag: elevated fraction of ALL-pattern cells. Requires professional review."
    elif blast_index_pct >= 10.0:
        slide_verdict = "Borderline fraction (10–19%) — manual review recommended"
        slide_alert = "warning"
        recommendation = "Borderline cell fraction detected. Repeat peripheral smear and professional review advised."
    else:
        slide_verdict = "Predominantly HEM/normal-pattern cells (< 10%)"
        slide_alert = "success"
        recommendation = "Low fraction of ALL-pattern cells. Results must still be interpreted by a qualified professional."

    elapsed_ms = round((time.time() - start_time) * 1000, 1)
    low_b, high_b = get_uncertainty_band()
    return {
        "batch_metadata": {
            "batch_date": batch_date or time.strftime("%Y-%m-%d"),
            "patient_id": sanitize_filename(patient_id),
            "total_uploaded": len(files),
            "total_cells_analyzed": total_analyzed,
            "blasts_detected": blasts_count,
            "normal_cells_detected": normal_count,
            "indeterminate_cells": indet_count,
            "blast_index_pct": blast_index_pct,
            "uncertainty_band": [low_b, high_b],
            "truncated_count": truncated_count,
            "skipped_files": skipped_files,
        },
        "slide_verdict": slide_verdict,
        "slide_alert": slide_alert,
        "clinical_recommendation": recommendation,
        "total_inference_latency_ms": elapsed_ms,
        "cells": cell_results,
        "clinical_compliance": COMPLIANCE_TEXT,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


# Register /api prefix aliases for Vercel & reverse-proxy compatibility
app.add_api_route("/api/health", health_check, methods=["GET"])
app.add_api_route("/api/samples", get_sample_cells, methods=["GET"])
app.add_api_route("/api/model-info", model_info, methods=["GET"])
app.add_api_route("/api/predict", predict, methods=["POST"])
app.add_api_route("/api/predict-batch", predict_batch, methods=["POST"])
