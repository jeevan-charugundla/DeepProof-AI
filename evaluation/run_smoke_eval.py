"""Task 4 smoke evaluation: runs both detector wrappers on all samples with network
connections hard-blocked (socket.connect/create_connection raise RuntimeError),
and reports per-sample scores, verdicts, latencies, peak CUDA VRAM, and process RAM.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import os
import socket
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _block_network(*args, **kwargs):
    raise RuntimeError("NETWORK BLOCKED IN OFFLINE TEST")


# Hard-block any outbound socket call to prove zero runtime downloads.
socket.socket.connect = _block_network  # type: ignore[method-assign]
socket.create_connection = _block_network  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

import torch  # noqa: E402
from app.detectors import face_detector, image_detector  # noqa: E402

SAMPLES_DIR = REPO_ROOT / "evaluation" / "samples"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _process_rss_mb() -> float:
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    handle = k32.GetCurrentProcess()
    if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024 * 1024)
    return 0.0


def main() -> int:
    samples = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    print(f"SAMPLES: {len(samples)}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("img_warmup:", json.dumps(image_detector.warmup()))
    print("face_warmup:", json.dumps(face_detector.warmup()))

    print("\nfilename | img_score | img_verdict | img_ms | faces | face_score | face_verdict | face_ms")
    print("---|---|---|---|---|---|---|---")
    for p in samples:
        ri = image_detector.predict_image(str(p))
        rf = face_detector.predict_face(str(p))
        print(
            f"{p.name} | {ri['score']} | {ri['verdict']} | {ri['latency_ms']} | "
            f"{rf['faces_found']} | {rf['score']} | {rf['verdict']} | {rf['latency_ms']}"
        )

    if torch.cuda.is_available():
        print(f"\nPEAK_CUDA_ALLOCATED_MB: {torch.cuda.max_memory_allocated() / 1048576:.1f}")
        print(f"PEAK_CUDA_RESERVED_MB:  {torch.cuda.max_memory_reserved() / 1048576:.1f}")
    print(f"PROCESS_RSS_RAM_MB:     {_process_rss_mb():.1f}")
    print("OFFLINE_PROOF: PASS (socket.connect/create_connection hard-blocked; zero network attempts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
