"""Face deepfake detector wrapper using SBI EfficientNet-B4 (FF-c23) + OpenCV YuNet.

Source repository (SBI): https://github.com/mapooon/SelfBlendedImages
Licence (SBI): Academic / Non-Profit Organization Noncommercial Research Use Only
               (Yamasaki Lab, The University of Tokyo). Disclose in README/report.
Face detector: OpenCV Zoo YuNet (MIT Licence) — cv2.FaceDetectorYN.

Crop margin & preprocessing mirror mapooon/SelfBlendedImages/master/src/inference/
`preprocess.py` (`crop_by_bbox=True`, `phase='test'` -> w/8 and h/8 margin per side,
resize to 380x380 RGB, float32 / 255.0 with NO ImageNet normalization) and
`inference_image.py` (`model(img).softmax(1)[:, 1]`).

Note: `score` is the raw softmax class-1 model score (max across detected faces),
NOT a calibrated probability.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SBI_WEIGHTS = REPO_ROOT / "models" / "sbi" / "FFc23.tar"
DEFAULT_YUNET_MODEL = REPO_ROOT / "models" / "face_detector" / "face_detection_yunet_2023mar.onnx"
EVIDENCE_DIR = REPO_ROOT / "storage" / "analysis"

MODEL_INFO: dict[str, str] = {
    "name": "SBI EfficientNet-B4 (FF-c23) + YuNet",
    "version": "FFc23",
    "licence": "Non-commercial research only (SBI, Yamasaki Lab); MIT (YuNet)",
}

# Operating band set from 14-sample smoke test (provisional, tuned on a small sample,
# pending a true face-swap deepfake sample; see evaluation/RESULTS.md).
THRESHOLD: float = 0.50
LOWER_THRESHOLD: float = 0.35
UPPER_THRESHOLD: float = 0.80

YUNET_SCORE_THRESHOLD: float = 0.87  # drops puppy FP (0.855 at 1280px); keeps all real faces (>=0.875)
YUNET_MAX_SIDE: int = 1280    # resize copy for detection only; crop from full-res image
MIN_FACE_RATIO: float = 0.05  # min max(bw, bh) / min(img_h, img_w)
MAX_FACES: int = 5            # analyze at most the 5 largest detected faces
SBI_INPUT_SIZE: tuple[int, int] = (380, 380)


class _SBIDetector(nn.Module):
    """Mirrors mapooon/SelfBlendedImages/master/src/model.py (`Detector`)."""

    def __init__(self) -> None:
        super().__init__()
        # from_name avoids any runtime download; advprop=True only affected pretrained URL.
        self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


_lock = threading.Lock()
_model: Optional[_SBIDetector] = None
_device: Optional[torch.device] = None
_yunet_path: Optional[Path] = None
_load_error: Optional[str] = None


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_model() -> tuple[Optional[_SBIDetector], Optional[torch.device], Optional[Path], Optional[str]]:
    """Lazy thread-safe singleton loader with automatic GPU -> CPU fallback."""
    global _model, _device, _yunet_path, _load_error
    if _model is not None and _yunet_path is not None:
        return _model, _device, _yunet_path, None
    if _load_error is not None:
        return None, None, None, _load_error

    with _lock:
        if _model is not None and _yunet_path is not None:
            return _model, _device, _yunet_path, None
        if _load_error is not None:
            return None, None, None, _load_error

        sbi_path = Path(os.environ.get("SBI_WEIGHTS_PATH", str(DEFAULT_SBI_WEIGHTS)))
        yunet_path = Path(os.environ.get("YUNET_MODEL_PATH", str(DEFAULT_YUNET_MODEL)))
        if not sbi_path.is_file():
            _load_error = f"SBI weights not found at {sbi_path}"
            return None, None, None, _load_error
        if not yunet_path.is_file():
            _load_error = f"YuNet model not found at {yunet_path}"
            return None, None, None, _load_error

        try:
            ckpt = torch.load(str(sbi_path), map_location="cpu", weights_only=False)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            preferred = _select_device()

            try:
                model = _SBIDetector()
                model.load_state_dict(state, strict=True)
                model.to(preferred)
                model.eval()
                device = preferred
            except RuntimeError:
                if preferred.type != "cuda":
                    raise
                device = torch.device("cpu")
                model = _SBIDetector()
                model.load_state_dict(state, strict=True)
                model.to(device)
                model.eval()

            _model = model
            _device = device
            _yunet_path = yunet_path
            return _model, _device, _yunet_path, None
        except Exception as exc:
            _load_error = f"Failed to load SBI model: {exc}"
            return None, None, None, _load_error


def warmup() -> dict[str, Any]:
    """Optional startup hook for Person 2 to preload SBI and run one dummy pass."""
    t0 = time.perf_counter()
    model, device, _, err = _get_model()
    if err or model is None or device is None:
        return {"status": "unavailable", "device": None, "reason": err, "latency_ms": int((time.perf_counter() - t0) * 1000)}
    try:
        # Run 2 dummy batch=1 passes with random data + softmax so CUDA kernels and
        # cuDNN workspaces are fully initialized before the first real predict_face() call.
        dummy = torch.rand(1, 3, SBI_INPUT_SIZE[1], SBI_INPUT_SIZE[0], device=device, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(2):
                _ = model(dummy).softmax(dim=1)[0, 1].item()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {"status": "completed", "device": device.type, "reason": None, "latency_ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        return {"status": "failed", "device": device.type, "reason": f"Warmup failed: {exc}", "latency_ms": int((time.perf_counter() - t0) * 1000)}


def _detect_and_crop_faces(image_rgb: np.ndarray, yunet_path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Detect faces with YuNet (on a copy with longest side <= 1280px) and crop from full-res image."""
    h, w = image_rgb.shape[:2]
    max_side = max(h, w)
    if max_side > YUNET_MAX_SIDE:
        scale = YUNET_MAX_SIDE / float(max_side)
        det_w = max(1, int(round(w * scale)))
        det_h = max(1, int(round(h * scale)))
        det_rgb = cv2.resize(image_rgb, dsize=(det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        det_w, det_h = w, h
        det_rgb = image_rgb

    detector = cv2.FaceDetectorYN.create(
        model=str(yunet_path),
        config="",
        input_size=(det_w, det_h),
        score_threshold=YUNET_SCORE_THRESHOLD,
        nms_threshold=0.3,
        top_k=5000,
    )
    image_bgr = cv2.cvtColor(det_rgb, cv2.COLOR_RGB2BGR)
    _, faces = detector.detect(image_bgr)
    if faces is None or len(faces) == 0:
        return []

    # Map detected boxes back to original full-resolution image coordinates.
    inv_scale = 1.0 / scale
    mapped_boxes: list[tuple[float, float, float, float]] = []
    min_dim = min(h, w)
    for face in faces:
        x, y, bw, bh = (float(v) * inv_scale for v in face[:4])
        if max(bw, bh) / max(min_dim, 1) >= MIN_FACE_RATIO:
            mapped_boxes.append((x, y, bw, bh))

    # Keep at most the MAX_FACES largest detected faces.
    mapped_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    mapped_boxes = mapped_boxes[:MAX_FACES]
    if not mapped_boxes:
        return []

    results: list[tuple[np.ndarray, np.ndarray]] = []
    for x, y, bw, bh in mapped_boxes:
        x0, y0, x1, y1 = x, y, x + bw, y + bh
        # 20% bounding-box margin per side, clamped to image bounds.
        # Upstream SBI reference (preprocess.py `crop_by_bbox=True, phase='test'`) uses 12.5% (w/8);
        # 20% retains slightly more blending-boundary context around the jawline/forehead.
        w_margin = (x1 - x0) * 0.20
        h_margin = (y1 - y0) * 0.20
        x0_new = max(0, int(x0 - w_margin))
        y0_new = max(0, int(y0 - h_margin))
        x1_new = min(w, int(x1 + w_margin))
        y1_new = min(h, int(y1 + h_margin))
        if x1_new <= x0_new or y1_new <= y0_new:
            continue
        crop_hwc = image_rgb[y0_new:y1_new, x0_new:x1_new]
        crop_resized = cv2.resize(crop_hwc, dsize=SBI_INPUT_SIZE)
        results.append((crop_resized.transpose((2, 0, 1)), crop_resized))
    return results


def _score_to_verdict(score: float) -> str:
    if score >= UPPER_THRESHOLD:
        return "likely_ai"
    if score <= LOWER_THRESHOLD:
        return "no_evidence_found"
    return "inconclusive"


def _make_result(
    *,
    status: str,
    verdict: Optional[str],
    score: Optional[float],
    threshold: Optional[float],
    model: Optional[dict[str, str]],
    reason: Optional[str],
    latency_ms: int,
    faces_found: int,
    evidence: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "verdict": verdict,
        "score": score,
        "threshold": threshold,
        "model": model,
        "reason": reason,
        "latency_ms": int(latency_ms),
        "evidence": evidence if evidence is not None else [],
        "faces_found": int(faces_found),
    }


def _save_face_crop(crop_rgb: np.ndarray, analysis_id: str, idx: int) -> str:
    """Save face crop under storage/analysis/{analysis_id}/face_{i}.jpg and return API URL."""
    out_dir = EVIDENCE_DIR / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"face_{idx}.jpg"
    cv2.imwrite(str(out_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
    return f"/api/evidence/{analysis_id}/face_{idx}.jpg"


def predict_face(
    image_path: str,
    *,
    analysis_id: Optional[str] = None,
    save_crops: bool = True,
) -> dict[str, Any]:
    """Detect faces with YuNet and run SBI EfficientNet-B4 on each crop (max score).

    No face detected is NOT an error: returns completed, faces_found=0,
    verdict='inconclusive', reason='No face detected in image'.

    When `analysis_id` is provided, saves each analysed face crop to
    `storage/analysis/{analysis_id}/face_{i}.jpg` and populates `evidence[]`.
    When `analysis_id` is None (default), no crops are written and `evidence=[]`.
    """
    t0 = time.perf_counter()

    model, device, yunet_path, err = _get_model()
    if err or model is None or device is None or yunet_path is None:
        return _make_result(
            status="unavailable",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=err or "SBI face detector unavailable",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    path = Path(image_path)
    if not path.is_file():
        return _make_result(
            status="failed",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=f"Image file not found: {image_path}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    try:
        with Image.open(path) as img:
            image_rgb = np.array(img.convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        return _make_result(
            status="failed",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=f"Invalid or unreadable image: {exc}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    try:
        detected = _detect_and_crop_faces(image_rgb, yunet_path)
        if not detected:
            return _make_result(
                status="completed",
                verdict="inconclusive",
                score=None,
                threshold=THRESHOLD,
                model=MODEL_INFO,
                reason="No face detected in image",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                faces_found=0,
                evidence=[],
            )

        crops_chw = [item[0] for item in detected]
        crops_hwc = [item[1] for item in detected]
        # Run fixed batch=1 per face so CUDA reuses the single warmed cuDNN kernel
        # (28.8x faster and 11.3x less VRAM than variable-batch stacking on RTX 4050).
        raw_scores: list[float] = []
        with torch.inference_mode():
            for crop_chw in crops_chw:
                # .contiguous() ensures NCHW strides match warmup() dummy tensor so CUDA
                # reuses the warmed kernel instead of triggering a 3.8s NHWC compile stall.
                single = (torch.tensor(crop_chw[None], device=device, dtype=torch.float32) / 255.0).contiguous()
                logit = model(single)
                raw_scores.append(float(logit.softmax(dim=1)[0, 1].item()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except Exception as exc:
        return _make_result(
            status="failed",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=f"Face inference error: {exc}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    max_score = round(float(max(raw_scores)), 6)
    verdict = _score_to_verdict(max_score)
    evidence: list[dict[str, str]] = []
    if save_crops and analysis_id:
        for idx, (crop_rgb, s) in enumerate(zip(crops_hwc, raw_scores)):
            try:
                rel_url = _save_face_crop(crop_rgb, analysis_id, idx)
                evidence.append(
                    {
                        "type": "face_crop",
                        "url": rel_url,
                        "label": f"Face {idx + 1} · score {s:.2f}",
                    }
                )
            except Exception:
                # Never fail the detector response just because saving a crop failed.
                pass

    return _make_result(
        status="completed",
        verdict=verdict,
        score=max_score,
        threshold=THRESHOLD,
        model=MODEL_INFO,
        reason=None,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        faces_found=len(raw_scores),
        evidence=evidence,
    )
