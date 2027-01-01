"""Task 1 kill test: load CommFor-384, SBI EfficientNet-B4, and YuNet face detector
completely offline from models/, run on evaluation/samples/, and report scores + latency
on GPU (if available) and CPU.

Usage:
    .venv/Scripts/python.exe evaluation/kill_test.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
from efficientnet_pytorch import EfficientNet
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
SAMPLES_DIR = REPO_ROOT / "evaluation" / "samples"

COMMFOR_WEIGHTS = MODELS_DIR / "commfor-384" / "model.safetensors"
SBI_WEIGHTS = MODELS_DIR / "sbi" / "FFc23.tar"
YUNET_MODEL = MODELS_DIR / "face_detector" / "face_detection_yunet_2023mar.onnx"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Community Forensics-384 (mirrors JeongsooP/Community-Forensics/main/models.py)
# ---------------------------------------------------------------------------
class CommForViTClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vit = timm.create_model(
            "vit_small_patch16_384.augreg_in21k_ft_in1k",
            pretrained=False,
            num_classes=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)


def get_commfor_transform() -> transforms.Compose:
    # Exact test-time transform from JeongsooP/Community-Forensics/main/dataloader.py
    # (input_size=384 -> resize_size=440, crop_size=384, ImageNet mean/std).
    return transforms.Compose(
        [
            transforms.Resize(440),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.ConvertImageDtype(torch.float32),
        ]
    )


def load_commfor(device: torch.device) -> nn.Module:
    model = CommForViTClassifier()
    state = load_file(str(COMMFOR_WEIGHTS), device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# SBI EfficientNet-B4 (mirrors mapooon/SelfBlendedImages/master/src/model.py)
# ---------------------------------------------------------------------------
class SBIDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # from_name avoids any runtime download; advprop=True only changed pretrained URL.
        self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_sbi(device: torch.device) -> nn.Module:
    model = SBIDetector()
    ckpt = torch.load(str(SBI_WEIGHTS), map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# OpenCV Zoo YuNet face detector + SBI crop margin
# (mirrors mapooon/SelfBlendedImages/master/src/inference/preprocess.py)
# ---------------------------------------------------------------------------
def detect_and_crop_faces_yunet(
    image_rgb: np.ndarray,
    score_threshold: float = 0.6,
    image_size: Tuple[int, int] = (380, 380),
) -> List[np.ndarray]:
    h, w = image_rgb.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        model=str(YUNET_MODEL),
        config="",
        input_size=(w, h),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=5000,
    )
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    _, faces = detector.detect(image_bgr)
    if faces is None or len(faces) == 0:
        return []

    crops: List[np.ndarray] = []
    for face in faces:
        x, y, bw, bh = face[:4]
        x0, y0, x1, y1 = float(x), float(y), float(x + bw), float(y + bh)
        # crop_by_bbox=True, phase='test' -> (bw/4)*0.5 = bw/8 on each side
        w_margin = (x1 - x0) / 8.0
        h_margin = (y1 - y0) / 8.0
        x0_new = max(0, int(x0 - w_margin))
        y0_new = max(0, int(y0 - h_margin))
        x1_new = min(w, int(x1 + w_margin) + 1)
        y1_new = min(h, int(y1 + h_margin) + 1)
        if x1_new <= x0_new or y1_new <= y0_new:
            continue
        crop = image_rgb[y0_new:y1_new, x0_new:x1_new]
        crop = cv2.resize(crop, dsize=image_size)
        crops.append(crop.transpose((2, 0, 1)))
    return crops


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_commfor_on_device(
    device: torch.device, samples: List[Path], rows: List[Tuple[str, str, str, float, str]]
) -> Tuple[bool, List[float]]:
    print(f"\n=== CommFor-384 on {device} ===")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model = load_commfor(device)
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"Loaded in {load_ms:.0f} ms")

    transform = get_commfor_transform()

    # Warmup
    dummy = torch.zeros(1, 3, 384, 384, device=device)
    with torch.inference_mode():
        _ = model(dummy)
    _sync_if_cuda(device)

    latencies: List[float] = []
    for path in samples:
        img = Image.open(path).convert("RGB")
        t_start = time.perf_counter()
        x = transform(img).unsqueeze(0).to(device)
        with torch.inference_mode():
            logit = model(x)
            score = torch.sigmoid(logit).item()
        _sync_if_cuda(device)
        dt_ms = (time.perf_counter() - t_start) * 1000
        latencies.append(dt_ms)
        print(f"  {path.name:36s} | raw_logit={logit.item():+8.4f} | sigmoid_score={score:.4f} | {dt_ms:6.1f} ms")
        rows.append((path.name, "commfor-384", f"{score:.4f}", dt_ms, device.type))

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        print(f"Peak CUDA allocated: {peak_mb:.1f} MB")
    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"Avg latency ({device}): {avg_ms:.1f} ms")
    return True, latencies


def run_sbi_on_device(
    device: torch.device, samples: List[Path], rows: List[Tuple[str, str, str, float, str]]
) -> Tuple[bool, List[float], int]:
    print(f"\n=== SBI EfficientNet-B4 (FF-c23) + YuNet on {device} ===")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model = load_sbi(device)
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"Loaded in {load_ms:.0f} ms")

    # Warmup
    dummy = torch.zeros(1, 3, 380, 380, device=device)
    with torch.inference_mode():
        _ = model(dummy)
    _sync_if_cuda(device)

    latencies: List[float] = []
    total_faces = 0
    for path in samples:
        img_rgb = np.array(Image.open(path).convert("RGB"))
        t_start = time.perf_counter()
        crops = detect_and_crop_faces_yunet(img_rgb)
        if not crops:
            _sync_if_cuda(device)
            dt_ms = (time.perf_counter() - t_start) * 1000
            print(f"  {path.name:36s} | faces=0 | no face detected | {dt_ms:6.1f} ms")
            rows.append((path.name, "sbi-effnet-b4-ffc23", "N/A (no face)", dt_ms, device.type))
            continue
        batch = torch.tensor(np.stack(crops), device=device, dtype=torch.float32) / 255.0
        with torch.inference_mode():
            logits = model(batch)
            raw_scores = logits.softmax(dim=1)[:, 1].cpu().tolist()
        _sync_if_cuda(device)
        dt_ms = (time.perf_counter() - t_start) * 1000
        latencies.append(dt_ms)
        total_faces += len(crops)
        max_score = max(raw_scores)
        print(
            f"  {path.name:36s} | faces={len(crops)} | max_raw_score={max_score:.4f} "
            f"| all={[round(s, 4) for s in raw_scores]} | {dt_ms:6.1f} ms"
        )
        rows.append((path.name, "sbi-effnet-b4-ffc23", f"{max_score:.4f} ({len(crops)}f)", dt_ms, device.type))

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        print(f"Peak CUDA allocated: {peak_mb:.1f} MB")
    if latencies:
        avg_ms = sum(latencies) / len(latencies)
        print(f"Avg latency on face-containing images ({device}): {avg_ms:.1f} ms")
    else:
        print(f"No faces detected across {len(samples)} sample(s).")
    return True, latencies, total_faces


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["both", "cpu", "cuda"], default="both")
    args = parser.parse_args()

    # Guarantee zero runtime downloads via HF/torch hub env flags
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    samples = sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not samples:
        print(f"ERROR: No sample images found in {SAMPLES_DIR}")
        return 1
    print(f"Found {len(samples)} sample image(s) in {SAMPLES_DIR}")

    for label, path in [
        ("CommFor-384", COMMFOR_WEIGHTS),
        ("SBI FFc23.tar", SBI_WEIGHTS),
        ("YuNet ONNX", YUNET_MODEL),
    ]:
        if not path.exists():
            print(f"ERROR: Missing weight file for {label}: {path}")
            return 1

    devices: List[torch.device] = []
    if args.device in ("both", "cuda") and torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    if args.device in ("both", "cpu"):
        devices.append(torch.device("cpu"))
    if not devices:
        print("CUDA requested but not available; falling back to CPU.")
        devices.append(torch.device("cpu"))

    summary = {"commfor": {}, "sbi": {}}
    blockers: List[str] = []
    if not torch.cuda.is_available():
        blockers.append("torch.cuda.is_available() == False")

    table_rows: List[Tuple[str, str, str, float, str]] = []
    for dev in devices:
        try:
            ok, lats = run_commfor_on_device(dev, samples, table_rows)
            summary["commfor"][dev.type] = ("PASS" if ok else "FAIL", sum(lats) / len(lats) if lats else 0.0)
        except Exception as exc:
            print(f"CommFor-384 FAILED on {dev}: {exc!r}")
            summary["commfor"][dev.type] = ("FAIL", 0.0)
            blockers.append(f"CommFor-{dev.type}: {exc}")

        try:
            ok, lats, nfaces = run_sbi_on_device(dev, samples, table_rows)
            summary["sbi"][dev.type] = (
                "PASS" if ok else "FAIL",
                sum(lats) / len(lats) if lats else 0.0,
                nfaces,
            )
        except Exception as exc:
            print(f"SBI FAILED on {dev}: {exc!r}")
            summary["sbi"][dev.type] = ("FAIL", 0.0, 0)
            blockers.append(f"SBI-{dev.type}: {exc}")

    print("\n--- RESULTS TABLE ---")
    print("filename | model | score | latency_ms | device")
    print("---|---|---|---|---")
    for fname, mname, sc, lat, dev_str in table_rows:
        print(f"{fname} | {mname} | {sc} | {lat:.1f} | {dev_str}")

    print("\n--- GATE SUMMARY ---")
    cf_parts = [f"{k.upper()} {v[1]:.1f} ms" for k, v in summary["commfor"].items() if v[0] == "PASS"]
    cf_ok = any(v[0] == "PASS" for v in summary["commfor"].values())
    sbi_parts = [f"{k.upper()} {v[1]:.1f} ms ({v[2]} faces)" for k, v in summary["sbi"].items() if v[0] == "PASS"]
    sbi_ok = any(v[0] == "PASS" for v in summary["sbi"].values())
    print(
        f"KILL TEST: CommFor {'PASS' if cf_ok else 'FAIL'} ({', '.join(cf_parts) or 'n/a'}) | "
        f"SBI {'PASS' if sbi_ok else 'FAIL'} ({', '.join(sbi_parts) or 'n/a'}) | "
        f"Face detector: OpenCV Zoo YuNet (MIT) | "
        f"Blockers: {'; '.join(blockers) if blockers else 'none'}"
    )
    return 0 if (cf_ok and sbi_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
