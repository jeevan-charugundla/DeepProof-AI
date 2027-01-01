"""Video face-deepfake detector wrapper reusing YuNet + SBI from face_detector.py.

Samples frames evenly across the video (capped at the first 60 seconds):
  1 frame/sec, minimum 8, maximum 32 — seeking via OpenCV VideoCapture only
  (never decoding every frame).

Aggregates per-frame max-face scores using a trimmed mean (drops highest +
lowest when >= 8 scored frames exist). Note: `score` is a raw model score,
NOT a calibrated probability.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from . import face_detector as fd

MAX_DURATION_SEC: float = 60.0
MIN_SAMPLES: int = 8
MAX_SAMPLES: int = 32


def warmup() -> dict[str, Any]:
    """Delegate startup warmup to face_detector (shares the same YuNet + SBI singleton)."""
    return fd.warmup()


def _trimmed_mean(scores: list[float]) -> float:
    """Drop single highest and lowest score when >= 8 scored frames are present."""
    if len(scores) >= 8:
        trimmed = sorted(scores)[1:-1]
        return float(sum(trimmed) / len(trimmed))
    return float(sum(scores) / len(scores))


def _make_response(
    *,
    status: str,
    verdict: Optional[str],
    score: Optional[float],
    reason: Optional[str],
    latency_ms: int,
    faces_found: int,
    evidence: Optional[list[dict[str, str]]] = None,
    duration_sec: float = 0.0,
    fps: float = 0.0,
    frames_sampled: int = 0,
    timeline: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    return {
        "face_deepfake": {
            "status": status,
            "verdict": verdict,
            "score": score,
            "threshold": fd.THRESHOLD,
            "model": fd.MODEL_INFO,
            "reason": reason,
            "latency_ms": int(latency_ms),
            "evidence": evidence if evidence is not None else [],
            "faces_found": int(faces_found),
        },
        "video": {
            "duration_sec": round(float(duration_sec), 3),
            "fps": round(float(fps), 3),
            "frames_sampled": int(frames_sampled),
            "timeline": timeline if timeline is not None else [],
        },
    }


def predict_video(
    video_path: str,
    *,
    analysis_id: Optional[str] = None,
) -> dict[str, Any]:
    """Run YuNet + SBI face-deepfake inference on evenly sampled video frames.

    Always returns the agreed dict shape and never raises on invalid/corrupt videos.
    When `analysis_id` is provided, saves the face crops from the highest-scoring
    sampled frame under `storage/analysis/{analysis_id}/face_{i}.jpg` and populates
    `face_deepfake.evidence[]`. Default `analysis_id=None` keeps `evidence=[]`.
    """
    t0 = time.perf_counter()

    model, device, yunet_path, err = fd._get_model()
    if err or model is None or device is None or yunet_path is None:
        return _make_response(
            status="unavailable",
            verdict=None,
            score=None,
            reason=err or "SBI face detector unavailable",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    path = Path(video_path)
    if not path.is_file():
        return _make_response(
            status="failed",
            verdict=None,
            score=None,
            reason=f"Video file not found: {video_path}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return _make_response(
            status="failed",
            verdict=None,
            score=None,
            reason=f"Unable to open video file: {video_path}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0.0 or frame_count <= 0:
            return _make_response(
                status="failed",
                verdict=None,
                score=None,
                reason=f"Invalid video metadata (fps={fps}, frame_count={frame_count})",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                faces_found=0,
            )

        duration_sec = frame_count / fps
        truncated = duration_sec > MAX_DURATION_SEC
        analysis_duration = min(duration_sec, MAX_DURATION_SEC)
        analysis_frame_count = min(frame_count, max(1, int(round(analysis_duration * fps))))

        # 1 frame/sec, clamped to [8, 32], never exceeding available frames.
        target_samples = max(MIN_SAMPLES, min(MAX_SAMPLES, int(round(analysis_duration))))
        n_samples = min(target_samples, analysis_frame_count)
        frame_indices = np.unique(
            np.linspace(0, max(0, analysis_frame_count - 1), num=n_samples, dtype=int)
        ).tolist()

        timeline: list[dict[str, Any]] = []
        frame_scores: list[float] = []
        max_faces_in_frame = 0
        best_frame_score: float = -1.0
        best_frame_crops: list[tuple[np.ndarray, float]] = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detected = fd._detect_and_crop_faces(frame_rgb, yunet_path)
            t_sec = round(float(idx) / fps, 2)

            if not detected:
                timeline.append({"t_sec": t_sec, "faces_found": 0, "face_score": None})
                continue

            per_face_scores: list[float] = []
            with torch.inference_mode():
                for crop_chw, _ in detected:
                    # Contiguous NCHW batch=1 tensor reuses the warmed CUDA kernel.
                    single = (
                        torch.tensor(crop_chw[None], device=device, dtype=torch.float32) / 255.0
                    ).contiguous()
                    logit = model(single)
                    per_face_scores.append(float(logit.softmax(dim=1)[0, 1].item()))

            frame_max = round(float(max(per_face_scores)), 6)
            faces_n = len(per_face_scores)
            max_faces_in_frame = max(max_faces_in_frame, faces_n)
            frame_scores.append(frame_max)
            timeline.append({"t_sec": t_sec, "faces_found": faces_n, "face_score": frame_max})
            if analysis_id and frame_max > best_frame_score:
                best_frame_score = frame_max
                best_frame_crops = [
                    (crop_hwc, s) for (_, crop_hwc), s in zip(detected, per_face_scores)
                ]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except Exception as exc:
        return _make_response(
            status="failed",
            verdict=None,
            score=None,
            reason=f"Video inference error: {exc}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
        )
    finally:
        cap.release()

    if not timeline:
        return _make_response(
            status="failed",
            verdict=None,
            score=None,
            reason="Failed to decode any sampled frames from video",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
            duration_sec=duration_sec,
            fps=fps,
            frames_sampled=0,
            timeline=[],
        )

    trunc_note = "Video exceeds 60s; analysed first 60s only" if truncated else None

    if not frame_scores:
        reason = "No face detected in sampled frames"
        if trunc_note:
            reason = f"{reason} ({trunc_note})"
        return _make_response(
            status="completed",
            verdict="inconclusive",
            score=None,
            reason=reason,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            faces_found=0,
            duration_sec=duration_sec,
            fps=fps,
            frames_sampled=len(timeline),
            timeline=timeline,
        )

    evidence: list[dict[str, str]] = []
    if analysis_id and best_frame_crops:
        for idx, (crop_rgb, s) in enumerate(best_frame_crops):
            try:
                url = fd._save_face_crop(crop_rgb, analysis_id, idx)
                evidence.append(
                    {
                        "type": "face_crop",
                        "url": url,
                        "label": f"Face {idx + 1} · score {s:.2f}",
                    }
                )
            except Exception:
                # Never fail the detector response just because saving a crop failed.
                pass

    agg_score = round(_trimmed_mean(frame_scores), 6)
    verdict = fd._score_to_verdict(agg_score)
    return _make_response(
        status="completed",
        verdict=verdict,
        score=agg_score,
        reason=trunc_note,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        faces_found=max_faces_in_frame,
        evidence=evidence,
        duration_sec=duration_sec,
        fps=fps,
        frames_sampled=len(timeline),
        timeline=timeline,
    )
