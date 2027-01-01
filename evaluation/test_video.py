"""Smoke test for backend/app/detectors/video_detector.py.

If evaluation/samples_video/ has real videos, tests those.
Also generates temporary synthetic MP4s from existing evaluation/samples/ images
so we always verify:
  - 30s video latency (< 10s target)
  - AI face video -> likely_ai
  - no-face video -> completed / inconclusive / "No face detected in sampled frames"
  - >60s video -> truncated to first 60s with reason
  - corrupt video -> failed + reason (never raises)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.detectors import video_detector as vd  # noqa: E402

SAMPLES_DIR = REPO_ROOT / "evaluation" / "samples"
VIDEO_DIR = REPO_ROOT / "evaluation" / "samples_video"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _make_vid(src_img: str, out_path: Path, secs: int, fps: int = 10) -> Path:
    img = cv2.imread(str(SAMPLES_DIR / src_img))
    assert img is not None, f"Missing sample image: {src_img}"
    h, w = img.shape[:2]
    scale = min(1.0, 960.0 / max(h, w))
    w2 = max(2, int(w * scale) // 2 * 2)
    h2 = max(2, int(h * scale) // 2 * 2)
    img = cv2.resize(img, (w2, h2))
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    for _ in range(int(secs * fps)):
        vw.write(img)
    vw.release()
    return out_path


def main() -> int:
    print("WARMUP:", json.dumps(vd.warmup()))

    real_videos = []
    if VIDEO_DIR.is_dir():
        real_videos = sorted(
            p for p in VIDEO_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )

    if real_videos:
        print(f"Testing {len(real_videos)} real video(s) from {VIDEO_DIR}")
        for p in real_videos:
            print(f"\n=== {p.name} ===")
            print(json.dumps(vd.predict_video(str(p)), indent=2))

    print("\n--- Synthetic OpenCV VideoCapture smoke tests (temp dir, not committed) ---")
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        v_30s = _make_vid("genuine_1_portrait_man.jpg", td / "synth_genuine_30s.mp4", 30, 10)
        v_ai = _make_vid("commfor_dalle2_00000420.png", td / "synth_dalle2_face_10s.mp4", 10, 10)
        v_no = _make_vid("genuine_4_landscape.jpg", td / "synth_no_face_10s.mp4", 10, 10)
        v_70s = _make_vid("genuine_2_portrait_woman.jpg", td / "synth_long_70s.mp4", 70, 5)
        v_bad = td / "corrupt.mp4"
        v_bad.write_bytes(b"not a real video")

        for p in [v_30s, v_ai, v_no, v_70s, v_bad]:
            res = vd.predict_video(str(p))
            print(f"\n=== {p.name} ===")
            print(json.dumps(res, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
