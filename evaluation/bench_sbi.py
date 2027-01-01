"""Benchmark SBI EfficientNet-B4 latency configurations on RTX 4050 vs CPU."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.detectors import face_detector as fd  # noqa: E402

SAMPLES = [
    "ai_1_portrait_man.jpg",
    "ai_2_street_market.jpg",
    "commfor_dalle2_00000420.png",
    "commfor_dalle2_00000989.png",
    "genuine_1_portrait_man.jpg",
]


def main() -> int:
    m, _, ypath, err = fd._get_model()
    assert m is not None and ypath is not None, err

    crops_map = {}
    for n in SAMPLES:
        rgb = np.array(Image.open(REPO_ROOT / "evaluation" / "samples" / n).convert("RGB"))
        crops_map[n] = [c[0] for c in fd._detect_and_crop_faces(rgb, ypath)]
    print("FACE COUNTS:", {k: len(v) for k, v in crops_map.items()})

    configs = [
        ("CUDA batch=var bench=False", torch.device("cuda"), False, False),
        ("CUDA batch=1   bench=False", torch.device("cuda"), True, False),
        ("CUDA batch=1   bench=True", torch.device("cuda"), True, True),
        ("CPU  batch=1   bench=False", torch.device("cpu"), True, False),
    ]

    for label, device, per_face, bench_flag in configs:
        torch.backends.cudnn.benchmark = bench_flag
        m.to(device)
        m.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        tw = time.perf_counter()
        dummy = torch.zeros(1, 3, 380, 380, device=device)
        with torch.inference_mode():
            _ = m(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wms = (time.perf_counter() - tw) * 1000

        times = {}
        scores = {}
        for n, cs in crops_map.items():
            t0 = time.perf_counter()
            with torch.inference_mode():
                if per_face:
                    out = [
                        m(torch.tensor(c[None], device=device, dtype=torch.float32) / 255.0)
                        .softmax(dim=1)[0, 1]
                        .item()
                        for c in cs
                    ]
                else:
                    b = torch.tensor(np.stack(cs), device=device, dtype=torch.float32) / 255.0
                    out = m(b).softmax(dim=1)[:, 1].cpu().tolist()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times[n] = round((time.perf_counter() - t0) * 1000, 1)
            scores[n] = round(max(out), 4)

        peak = (
            f"{torch.cuda.max_memory_allocated(device) / 1048576:.1f}MB"
            if device.type == "cuda"
            else "CPU"
        )
        print(
            f"{label:26s} | warm={wms:6.1f}ms | peak={peak:8s} | total={sum(times.values()):7.1f}ms | {times}"
        )
        print(f"  scores: {scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
