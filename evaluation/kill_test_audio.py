"""Step 1 Audio Kill Test: Spectra-AASIST3 (lab260/Spectra-AASIST3, CC BY-NC 4.0).

Loads model.safetensors + wav2vec2_config.json completely offline (zero downloads),
runs every audio file in evaluation/samples_audio/, and prints:
    filename | logit_real | logit_fake | score | latency_ms | device

Note: `score` is softmax(logits)[0] (raw spoof/AI score, NOT a calibrated probability).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import Wav2Vec2Config, Wav2Vec2Model

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models" / "spectra-aasist3"
SAMPLES_DIR = REPO_ROOT / "evaluation" / "samples_audio"

WEIGHTS_PATH = MODELS_DIR / "model.safetensors"
W2V_CONFIG_PATH = MODELS_DIR / "wav2vec2_config.json"

# Import upstream architecture definitions from models/spectra-aasist3/model.py
sys.path.insert(0, str(MODELS_DIR))
import model as upstream_model  # noqa: E402

TARGET_SR = 16000
WINDOW_SAMPLES = 64600  # ~4.04s @ 16kHz (from spectra_aasist3.py)
PREEMPH = 0.97
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


class OfflineWav2Vec2Encoder(nn.Module):
    """Same parameter layout as upstream Wav2Vec2Encoder, instantiated from local config JSON."""

    def __init__(self, config_path: Path) -> None:
        super().__init__()
        cfg = Wav2Vec2Config.from_json_file(str(config_path))
        cfg.apply_spec_augment = False
        self.model = Wav2Vec2Model(cfg)
        self.model.masked_spec_embed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(-1)
        outputs = self.model(x, output_attentions=False, output_hidden_states=False, return_dict=True)
        return outputs.last_hidden_state


def load_offline_spectra(device: torch.device) -> nn.Module:
    # Build SpectraAASIST3 without calling Wav2Vec2Model.from_pretrained (zero network).
    net = upstream_model.SpectraAASIST3.__new__(upstream_model.SpectraAASIST3)
    nn.Module.__init__(net)
    net.ssl_encoder = OfflineWav2Vec2Encoder(W2V_CONFIG_PATH)
    net.bridge = upstream_model.MLPBridge(
        1024, 128, hidden_dim=128, dropout=0.1, activation=nn.SELU(), n_layers=1
    )
    net.aasist = upstream_model.KANAASIST(
        d_args={
            "architecture": "AASIST",
            "nb_samp": 64400,
            "filts": [128, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.5, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0],
        },
        size=200,
        layer_type="KANLinear",
    )
    state = load_file(str(WEIGHTS_PATH), device="cpu")
    net.load_state_dict(state, strict=True)
    net.to(device)
    net.eval()
    return net


def preemphasis(x: np.ndarray, coeff: float = PREEMPH) -> np.ndarray:
    """Matches spectra_aasist3.py::preemphasis."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    y = x.copy()
    if len(y) > 1:
        y[1:] = x[1:] - coeff * x[:-1]
    return y


def _fft_resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited FFT resampling (avoids linear-interpolation aliasing artifacts)."""
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    spec = np.fft.rfft(x)
    n_freq = n_out // 2 + 1
    out_spec = np.zeros(n_freq, dtype=spec.dtype)
    m = min(len(spec), n_freq)
    out_spec[:m] = spec[:m]
    return (np.fft.irfft(out_spec, n=n_out) * (n_out / len(x))).astype(np.float32)


def load_mono_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # Average channels -> mono
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        mono = _fft_resample(mono, sr, TARGET_SR)
    return mono


def make_windows(x: np.ndarray, win_len: int = WINDOW_SAMPLES) -> list[np.ndarray]:
    if len(x) < win_len:
        reps = win_len // max(len(x), 1) + 1
        return [np.tile(x, reps)[:win_len].astype(np.float32)]
    hop = win_len // 2
    windows: list[np.ndarray] = []
    pos = 0
    while pos + win_len <= len(x):
        windows.append(x[pos : pos + win_len])
        pos += hop
    if not windows:
        windows.append(x[:win_len])
    return windows


def main() -> int:
    if not WEIGHTS_PATH.is_file():
        print(f"ERROR: Missing weights: {WEIGHTS_PATH}")
        return 1
    if not W2V_CONFIG_PATH.is_file():
        print(f"ERROR: Missing wav2vec2 config: {W2V_CONFIG_PATH}")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | Device: {device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_load = time.perf_counter()
    net = load_offline_spectra(device)
    print(f"Loaded Spectra-AASIST3 offline in {(time.perf_counter() - t_load) * 1000:.0f} ms")

    # Warmup
    dummy = torch.zeros(1, WINDOW_SAMPLES, device=device, dtype=torch.float32)
    with torch.inference_mode():
        _ = net(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        samples = sorted(
            SAMPLES_DIR / name for name in wanted if (SAMPLES_DIR / name).is_file()
        )
    else:
        samples = sorted(
            p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
    print(f"Found {len(samples)} audio sample(s)\n")
    print("filename | logit_real | logit_fake | score | latency_ms | device")
    print("---|---|---|---|---|---")

    for path in samples:
        t0 = time.perf_counter()
        try:
            mono = load_mono_16k(path)
            emph = preemphasis(mono)
            windows = make_windows(emph)
            logits_real: list[float] = []
            logits_fake: list[float] = []
            fake_scores: list[float] = []
            with torch.inference_mode():
                for w in windows:
                    xt = torch.from_numpy(w).unsqueeze(0).to(device)
                    out = net(xt).reshape(1, 2)  # index 0 = spoof (fake), index 1 = bona fide (real)
                    probs = torch.softmax(out, dim=1)
                    logits_fake.append(float(out[0, 0].item()))
                    logits_real.append(float(out[0, 1].item()))
                    fake_scores.append(float(probs[0, 0].item()))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000
            print(
                f"{path.name} | {np.mean(logits_real):+.4f} | {np.mean(logits_fake):+.4f} | "
                f"{np.mean(fake_scores):.4f} | {dt_ms:.1f} | {device.type}"
            )
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000
            print(f"{path.name} | ERROR | {exc} | - | {dt_ms:.1f} | {device.type}")

    if device.type == "cuda":
        print(f"\nPEAK_CUDA_ALLOCATED_MB: {torch.cuda.max_memory_allocated(device) / 1048576:.1f}")
        print(f"PEAK_CUDA_RESERVED_MB:  {torch.cuda.max_memory_reserved(device) / 1048576:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
