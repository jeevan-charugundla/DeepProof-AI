"""Smoke test for backend/app/detectors/audio_detector.py on branch p3-audio.

Tests:
- all audio samples in evaluation/samples_audio/ (with spectrogram evidence on 1 sample)
- very short audio (< 1s, tiled cleanly to 64,600 samples)
- > 120s audio (truncated to first 120s with reason)
- corrupt audio file (failed + reason, never raises)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.detectors import audio_detector as ad  # noqa: E402

SAMPLES_DIR = REPO_ROOT / "evaluation" / "samples_audio"
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


def main() -> int:
    print("WARMUP:", json.dumps(ad.warmup()))

    samples = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    print(f"\nFound {len(samples)} audio sample(s)\n")
    print("filename | sr | dur_s | windows | score | verdict | latency_ms | evidence")
    print("---|---|---|---|---|---|---|---")

    for i, p in enumerate(samples):
        aid = "test_audio_hi" if p.name == "ai_voice_3_hindi.wav" else None
        res = ad.predict_audio(str(p), analysis_id=aid)
        s = res["synthetic_speech"]
        a = res["audio"]
        print(
            f"{p.name} | {a['sample_rate']} | {a['duration_sec']} | {a['windows']} | "
            f"{s['score']} | {s['verdict']} | {s['latency_ms']} | {len(s['evidence'])}"
        )
        if aid:
            print("  SAMPLE_EVIDENCE:", json.dumps(s["evidence"]))
            print("  SAMPLE_REASON:  ", s["reason"])

    print("\n--- Edge cases ---")
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        short_wav = td / "short_0p5s.wav"
        t = np.linspace(0, 0.5, 8000, endpoint=False)
        sf.write(str(short_wav), (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 16000)
        r_short = ad.predict_audio(str(short_wav))
        print("short_0p5s.wav:", json.dumps(r_short))

        long_wav = td / "long_130s.wav"
        sf.write(str(long_wav), np.zeros(130 * 16000, dtype=np.float32), 16000)
        r_long = ad.predict_audio(str(long_wav))
        print(
            "long_130s.wav:",
            json.dumps(
                {
                    "status": r_long["synthetic_speech"]["status"],
                    "verdict": r_long["synthetic_speech"]["verdict"],
                    "reason": r_long["synthetic_speech"]["reason"],
                    "duration_sec": r_long["audio"]["duration_sec"],
                    "windows": r_long["audio"]["windows"],
                }
            ),
        )

        bad_wav = td / "corrupt.wav"
        bad_wav.write_bytes(b"not an audio file")
        r_bad = ad.predict_audio(str(bad_wav))
        print("corrupt.wav:", json.dumps(r_bad))

    spec_path = REPO_ROOT / "storage" / "analysis" / "test_audio_hi" / "spectrogram.png"
    print(f"\nSPECTROGRAM_EXISTS: {spec_path.is_file()} ({spec_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
