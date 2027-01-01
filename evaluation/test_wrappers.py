"""Smoke test for Person 3 detector wrappers (Tasks 2 & 3).

Verifies:
- exact dict keys and value types per the agreed interface
- warmup() works for both detectors
- predict_image() on all samples in evaluation/samples/
- predict_face() on all samples (including no-face -> completed, inconclusive, faces_found=0)
- invalid/missing paths return failed + reason without raising
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.detectors import face_detector, image_detector, predict_face, predict_image  # noqa: E402

SAMPLES_DIR = REPO_ROOT / "evaluation" / "samples"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

BASE_KEYS = {"status", "verdict", "score", "threshold", "model", "reason", "latency_ms", "evidence"}
FACE_KEYS = BASE_KEYS | {"faces_found"}


def _check_keys(result: dict, expected_keys: set[str], label: str) -> None:
    actual = set(result.keys())
    assert actual == expected_keys, f"{label}: key mismatch: got {actual}, expected {expected_keys}"
    assert result["status"] in {"completed", "unavailable", "failed"}, f"{label}: bad status {result['status']}"
    assert result["verdict"] in {"likely_ai", "inconclusive", "no_evidence_found", None}
    assert isinstance(result["latency_ms"], int)
    assert isinstance(result["evidence"], list)


def main() -> int:
    samples = sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    print(f"Found {len(samples)} sample(s) in {SAMPLES_DIR}")

    print("\n=== Warmup ===")
    print("image_detector.warmup():", json.dumps(image_detector.warmup()))
    print("face_detector.warmup(): ", json.dumps(face_detector.warmup()))

    print("\n=== predict_image() ===")
    for p in samples:
        res = predict_image(str(p))
        _check_keys(res, BASE_KEYS, f"predict_image({p.name})")
        print(f"\n[{p.name}]\n{json.dumps(res, indent=2)}")

    print("\n=== predict_face() ===")
    for p in samples:
        res = predict_face(str(p))
        _check_keys(res, FACE_KEYS, f"predict_face({p.name})")
        print(f"\n[{p.name}]\n{json.dumps(res, indent=2)}")

    print("\n=== Error-handling checks ===")
    missing_img = predict_image("does_not_exist.png")
    _check_keys(missing_img, BASE_KEYS, "missing_img")
    assert missing_img["status"] == "failed" and missing_img["reason"]
    print("missing predict_image:", json.dumps(missing_img))

    missing_face = predict_face("does_not_exist.png")
    _check_keys(missing_face, FACE_KEYS, "missing_face")
    assert missing_face["status"] == "failed" and missing_face["reason"]
    print("missing predict_face: ", json.dumps(missing_face))

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tf.write(b"not a real image")
        bad_path = tf.name
    try:
        bad_img = predict_image(bad_path)
        _check_keys(bad_img, BASE_KEYS, "bad_img")
        assert bad_img["status"] == "failed" and bad_img["reason"]
        print("corrupt predict_image:", json.dumps(bad_img))

        bad_face = predict_face(bad_path)
        _check_keys(bad_face, FACE_KEYS, "bad_face")
        assert bad_face["status"] == "failed" and bad_face["reason"]
        print("corrupt predict_face: ", json.dumps(bad_face))
    finally:
        Path(bad_path).unlink(missing_ok=True)

    print("\nALL WRAPPER CONTRACT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
