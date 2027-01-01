"""AI-generated image detector wrapper using Community Forensics-384 (MIT).

Source repository: https://github.com/JeongsooP/Community-Forensics
Model checkpoint:  https://huggingface.co/OwensLab/commfor-model-384
Preprocessing mirrors JeongsooP/Community-Forensics/main/dataloader.py
(`get_transform`, mode="test", input_size=384):
    Resize(440) -> CenterCrop(384) -> ToTensor([0, 1]) -> Normalize(ImageNet mean/std).

Note: `score` is the raw sigmoid-mapped model output, NOT a calibrated probability.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import timm
from PIL import Image, UnidentifiedImageError
from safetensors.torch import load_file
from torchvision import transforms

# Ensure zero runtime downloads even if Hugging Face / timm env vars are unset.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "models" / "commfor-384" / "model.safetensors"

MODEL_INFO: dict[str, str] = {
    "name": "Community Forensics-384 (ViT-Small/16)",
    "version": "OwensLab/commfor-model-384",
    "licence": "MIT",
}

# Provisional operating band — # calibrated in Task 4
# score >= UPPER_THRESHOLD -> "likely_ai"
# score <= LOWER_THRESHOLD -> "no_evidence_found"
# LOWER_THRESHOLD < score < UPPER_THRESHOLD -> "inconclusive"
THRESHOLD: float = 0.50  # calibrated in Task 4
LOWER_THRESHOLD: float = 0.35  # calibrated in Task 4
UPPER_THRESHOLD: float = 0.65  # calibrated in Task 4


class _CommForViTClassifier(nn.Module):
    """Mirrors JeongsooP/Community-Forensics/main/models.py (`ViTClassifier`)."""

    def __init__(self) -> None:
        super().__init__()
        # pretrained=False guarantees zero network access; local safetensors fills all weights.
        self.vit = timm.create_model(
            "vit_small_patch16_384.augreg_in21k_ft_in1k",
            pretrained=False,
            num_classes=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)


def _build_transform() -> transforms.Compose:
    # Exact test-time transform from JeongsooP/Community-Forensics/main/dataloader.py:276-311:
    #   input_size=384 -> resize_size=440 (default bilinear), crop_size=384,
    #   ToTensor_range(0, 1), ImageNet mean/std, float32.
    return transforms.Compose(
        [
            transforms.Resize(440),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.ConvertImageDtype(torch.float32),
        ]
    )


_lock = threading.Lock()
_model: Optional[_CommForViTClassifier] = None
_transform: Optional[transforms.Compose] = None
_device: Optional[torch.device] = None
_load_error: Optional[str] = None


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_model() -> tuple[Optional[_CommForViTClassifier], Optional[transforms.Compose], Optional[torch.device], Optional[str]]:
    """Lazy thread-safe singleton loader with automatic GPU -> CPU fallback."""
    global _model, _transform, _device, _load_error
    if _model is not None:
        return _model, _transform, _device, None
    if _load_error is not None:
        return None, None, None, _load_error

    with _lock:
        if _model is not None:
            return _model, _transform, _device, None
        if _load_error is not None:
            return None, None, None, _load_error

        weights_path = Path(os.environ.get("COMMFOR_WEIGHTS_PATH", str(DEFAULT_WEIGHTS_PATH)))
        if not weights_path.is_file():
            _load_error = f"Model weights not found at {weights_path}"
            return None, None, None, _load_error

        try:
            state = load_file(str(weights_path), device="cpu")
            transform = _build_transform()
            preferred = _select_device()

            try:
                model = _CommForViTClassifier()
                model.load_state_dict(state, strict=True)
                model.to(preferred)
                model.eval()
                device = preferred
            except RuntimeError:
                if preferred.type != "cuda":
                    raise
                # Automatic fallback to CPU if CUDA fails (e.g., OOM / driver mismatch).
                device = torch.device("cpu")
                model = _CommForViTClassifier()
                model.load_state_dict(state, strict=True)
                model.to(device)
                model.eval()

            _model = model
            _transform = transform
            _device = device
            return _model, _transform, _device, None
        except Exception as exc:
            _load_error = f"Failed to load CommFor-384: {exc}"
            return None, None, None, _load_error


def warmup() -> dict[str, Any]:
    """Optional startup hook for Person 2 to preload the model and run one dummy pass."""
    t0 = time.perf_counter()
    model, _, device, err = _get_model()
    if err or model is None or device is None:
        return {"status": "unavailable", "device": None, "reason": err, "latency_ms": int((time.perf_counter() - t0) * 1000)}
    try:
        dummy = torch.zeros(1, 3, 384, 384, device=device)
        with torch.inference_mode():
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {"status": "completed", "device": device.type, "reason": None, "latency_ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        return {"status": "failed", "device": device.type, "reason": f"Warmup failed: {exc}", "latency_ms": int((time.perf_counter() - t0) * 1000)}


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
    }


def predict_image(image_path: str) -> dict[str, Any]:
    """Run Community Forensics-384 on a single image path.

    Always returns the agreed dict contract and never raises on invalid/corrupt images.
    """
    t0 = time.perf_counter()

    model, transform, device, err = _get_model()
    if err or model is None or transform is None or device is None:
        return _make_result(
            status="unavailable",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=err or "CommFor-384 model unavailable",
            latency_ms=int((time.perf_counter() - t0) * 1000),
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
        )

    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        tensor = transform(rgb).unsqueeze(0).to(device)
        with torch.inference_mode():
            logit = model(tensor)
            raw_score = float(torch.sigmoid(logit).item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except (UnidentifiedImageError, OSError) as exc:
        return _make_result(
            status="failed",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=f"Invalid or unreadable image: {exc}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
    except RuntimeError as exc:
        # Handle transient CUDA OOM by falling back to CPU for this call.
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            try:
                torch.cuda.empty_cache()
                with Image.open(path) as img:
                    rgb = img.convert("RGB")
                tensor_cpu = transform(rgb).unsqueeze(0)
                cpu_model = _CommForViTClassifier()
                cpu_model.load_state_dict(load_file(str(DEFAULT_WEIGHTS_PATH), device="cpu"), strict=True)
                cpu_model.eval()
                with torch.inference_mode():
                    raw_score = float(torch.sigmoid(cpu_model(tensor_cpu)).item())
            except Exception as cpu_exc:
                return _make_result(
                    status="failed",
                    verdict=None,
                    score=None,
                    threshold=THRESHOLD,
                    model=MODEL_INFO,
                    reason=f"Inference failed on GPU and CPU fallback: {cpu_exc}",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
        else:
            return _make_result(
                status="failed",
                verdict=None,
                score=None,
                threshold=THRESHOLD,
                model=MODEL_INFO,
                reason=f"Inference error: {exc}",
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )
    except Exception as exc:
        return _make_result(
            status="failed",
            verdict=None,
            score=None,
            threshold=THRESHOLD,
            model=MODEL_INFO,
            reason=f"Unexpected error: {exc}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    score = round(raw_score, 6)
    verdict = _score_to_verdict(score)
    note = (
        f"Raw CommFor-384 sigmoid score ({score:.4f}) vs band "
        f"[{LOWER_THRESHOLD:.2f}, {UPPER_THRESHOLD:.2f}]; not a calibrated probability."
    )
    return _make_result(
        status="completed",
        verdict=verdict,
        score=score,
        threshold=THRESHOLD,
        model=MODEL_INFO,
        reason=None,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        evidence=[{"type": "note", "url": "", "label": note}],
    )
