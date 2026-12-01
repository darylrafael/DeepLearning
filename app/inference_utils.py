import json
import os
import time
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
import torchvision.transforms as transforms

from src.models.autoencoder import ConvAutoencoder
from src.models.ocsvm import ResNetOCSVM
from src.models.padim import PaDiM
from src.models.patchcore import PatchCore

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT_DIR = os.path.join(PROJECT_ROOT, "data", "checkpoints")
THRESHOLDS_PATH = os.path.join(PROJECT_ROOT, "reports", "results", "thresholds.json")

SAMPLE_DIRS = {
    "bottle": os.path.join(PROJECT_ROOT, "data", "test_samples"),
    "tile": os.path.join(PROJECT_ROOT, "data", "test_samples_tile"),
    "screw": os.path.join(PROJECT_ROOT, "data", "test_samples_screw"),
}

MODEL_KEYS = {
    "PatchCore (Proposed)": "patchcore",
    "PaDiM (Proposed)": "padim",
    "Convolutional Autoencoder (Baseline)": "cae",
    "One-Class SVM (Classical Baseline)": "ocsvm",
}


def load_calibrated_thresholds(path: str = THRESHOLDS_PATH) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def safe_load_pil_image(source) -> tuple:
    """
    Safely open a file path or UploadedFile object, convert any color mode to RGB,
    and return (pil_rgb, original_mode, original_size, warning_msg).
    """
    try:
        img = Image.open(source)
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    orig_mode = img.mode
    orig_size = img.size
    warnings = []

    if min(orig_size) < 32:
        warnings.append(f"Very small image resolution {orig_size[0]}x{orig_size[1]}; upscaling to 224x224 may blur details.")

    if orig_mode != "RGB":
        img = img.convert("RGB")
        warnings.append(f"Converted color mode {orig_mode} to RGB.")

    return img, orig_mode, orig_size, " ".join(warnings)


def load_category_models(category: str, device_str: str = "cpu", ckpt_dir: str = CKPT_DIR) -> tuple:
    """Load all available production models for a category without crashing on missing files."""
    device = torch.device(device_str)
    models_ready = {}
    notices = []

    # 1. PatchCore
    pc_path = os.path.join(ckpt_dir, f"patchcore_{category}_memory.pt")
    if os.path.exists(pc_path):
        try:
            pc = PatchCore(coreset_ratio=0.10, pool_size=3, device=device_str)
            pc.load_checkpoint(pc_path)
            models_ready["PatchCore (Proposed)"] = pc
        except Exception as exc:
            notices.append(f"PatchCore ({category}) load error: {exc}")

    # 2. PaDiM
    padim_path = os.path.join(ckpt_dir, f"padim_{category}.pt")
    if os.path.exists(padim_path):
        try:
            padim = PaDiM(d_reduced=100, epsilon=1e-2, device=device_str)
            padim.load_checkpoint(padim_path)
            models_ready["PaDiM (Proposed)"] = padim
        except Exception as exc:
            notices.append(f"PaDiM ({category}) load error: {exc}")

    # 3. CAE
    cae_path = os.path.join(ckpt_dir, f"cae_{category}.pth")
    if os.path.exists(cae_path):
        try:
            cae = ConvAutoencoder(latent_dim=64).to(device)
            cae.load_state_dict(torch.load(cae_path, map_location=device, weights_only=True))
            cae.eval()
            models_ready["Convolutional Autoencoder (Baseline)"] = cae
        except Exception as exc:
            notices.append(f"CAE ({category}) load error: {exc}")

    # 4. OC-SVM
    svm_path = os.path.join(ckpt_dir, f"ocsvm_{category}.joblib")
    if os.path.exists(svm_path):
        try:
            svm = ResNetOCSVM(nu=0.05, device=device_str)
            svm.load_checkpoint(svm_path)
            models_ready["One-Class SVM (Classical Baseline)"] = svm
        except Exception as exc:
            notices.append(f"OC-SVM ({category}) load error: {exc}")

    return models_ready, notices


def preprocess_for_model(pil_img: Image.Image, model_key: str, img_size: int = 224) -> torch.Tensor:
    """Apply zero-one [0, 1] normalization for CAE and ImageNet normalization for ResNet-18 models."""
    steps = [
        transforms.Resize((img_size, img_size), Image.BILINEAR),
        transforms.ToTensor(),
    ]
    if model_key != "cae":
        steps.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return transforms.Compose(steps)(pil_img).unsqueeze(0)


def run_single_inference(model, model_key: str, pil_img: Image.Image, device_str: str = "cpu") -> dict:
    """Run timed inference on one image and return anomaly_score, latency_ms, and optional anomaly_map."""
    tensor = preprocess_for_model(pil_img, model_key).to(device_str)
    t0 = time.perf_counter()
    with torch.no_grad():
        if model_key in ("patchcore", "padim"):
            amap_tensor, score_tensor = model.compute_anomaly_map(tensor)
            amap_np = amap_tensor.squeeze().cpu().numpy()
            score = float(score_tensor.item())
        elif model_key == "cae":
            amap_tensor, score_tensor, _ = model.compute_anomaly_map(tensor)
            amap_np = amap_tensor.squeeze().cpu().numpy()
            score = float(score_tensor.item())
        elif model_key == "ocsvm":
            scores_np = model.predict_scores_from_tensor(tensor)
            amap_np = None
            score = float(scores_np[0])
        else:
            raise ValueError(f"Unsupported model_key: {model_key}")
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {"score": score, "latency_ms": latency_ms, "anomaly_map": amap_np}


def generate_visualizations(pil_img: Image.Image, anomaly_map: np.ndarray, threshold: float, img_size: int = 224):
    """Build JET thermal heatmap and binary-contour defect boundary image."""
    orig_resized = pil_img.resize((img_size, img_size)).convert("RGB")
    orig_np = np.array(orig_resized)

    a_min, a_max = float(anomaly_map.min()), float(anomaly_map.max())
    amap_norm = (anomaly_map - a_min) / (a_max - a_min + 1e-8)
    amap_uint8 = np.clip(amap_norm * 255.0, 0, 255).astype(np.uint8)

    heatmap = cv2.applyColorMap(amap_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    binary_mask = (anomaly_map > threshold).astype(np.uint8) * 255
    annotated = orig_np.copy()
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0 and float(anomaly_map.max()) > threshold:
        cv2.drawContours(annotated, contours, -1, (255, 0, 0), 2)

    return heatmap, annotated


def get_slider_config(model_key: str, calibrated_tau: float) -> tuple:
    """Return (min_val, max_val, step) tailored to each model's score scale."""
    if model_key == "cae":
        return 0.001, float(max(0.25, round(calibrated_tau * 4.0, 3))), 0.001
    if model_key == "padim":
        return 1.0, float(max(35.0, round(calibrated_tau * 2.5, 1))), 0.25
    if model_key == "ocsvm":
        lo = float(round(min(-1.0, calibrated_tau - 1.5), 2))
        hi = float(round(max(2.0, calibrated_tau + 1.5), 2))
        return lo, hi, 0.02
    return 0.10, float(max(6.0, round(calibrated_tau * 2.5, 1))), 0.05
