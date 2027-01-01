"""Experimental synthetic-speech detector using Spectra-AASIST3 (CC BY-NC 4.0).

Source repository: https://huggingface.co/lab260/Spectra-AASIST3
Licence: CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 — verified
         from lab260/Spectra-AASIST3/main/README.md). NOT Apache-2.0.

Preprocessing mirrors spectra_aasist3.py:
  - Decode to mono via soundfile (WAV/MP3/OGG/FLAC; M4A requires ffmpeg/extra codec).
  - Band-limited FFT resampling to 16 kHz (NEVER linear np.interp, which aliases).
  - Pre-emphasis coeff 0.97 on the full waveform.
  - Windows of 64,600 samples (~4.04 s) with 50% overlap; tile-repeat if shorter.
  - Output logits: index 0 = spoof (fake), index 1 = bona fide (real).

Note: `score` is the raw mean softmax class-0 score, NOT a calibrated probability.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import Wav2Vec2Config, Wav2Vec2Model

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models" / "spectra-aasist3"
DEFAULT_WEIGHTS_PATH = MODELS_DIR / "model.safetensors"
DEFAULT_W2V_CONFIG_PATH = MODELS_DIR / "wav2vec2_config.json"
EVIDENCE_DIR = REPO_ROOT / "storage" / "analysis"

MODEL_INFO: dict[str, str] = {
    "name": "Spectra-AASIST3 (Experimental)",
    "version": "lab260/Spectra-AASIST3",
    "licence": "CC BY-NC 4.0",
}

DISCLOSURE_TEXT: str = (
    "Experimental: best on Hindi/Indian languages; English AI voices may be missed."
)

TARGET_SR: int = 16000
WINDOW_SAMPLES: int = 64600
PREEMPH: float = 0.97
MAX_DURATION_SEC: float = 120.0

THRESHOLD: float = 0.50
LOWER_THRESHOLD: float = 0.35
UPPER_THRESHOLD: float = 0.80


class _OfflineWav2Vec2Encoder(nn.Module):
    """Parameter-identical to upstream Wav2Vec2Encoder, built from local config JSON."""

    def __init__(self, config_path: Path) -> None:
        super().__init__()
        cfg = Wav2Vec2Config.from_json_file(str(config_path))
        cfg.apply_spec_augment = False
        self.model = Wav2Vec2Model(cfg)
        self.model.masked_spec_embed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(-1)
        outputs = self.model(
            x, output_attentions=False, output_hidden_states=False, return_dict=True
        )
        return outputs.last_hidden_state


_lock = threading.Lock()
_model: Optional[nn.Module] = None
_device: Optional[torch.device] = None
_load_error: Optional[str] = None


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_offline_net(weights_path: Path, w2v_config_path: Path) -> nn.Module:
    if str(MODELS_DIR) not in sys.path:
        sys.path.insert(0, str(MODELS_DIR))
    import model as upstream_model  # noqa: E402

    net = upstream_model.SpectraAASIST3.__new__(upstream_model.SpectraAASIST3)
    nn.Module.__init__(net)
    net.ssl_encoder = _OfflineWav2Vec2Encoder(w2v_config_path)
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
    state = load_file(str(weights_path), device="cpu")
    net.load_state_dict(state, strict=True)
    return net


def _get_model() -> tuple[Optional[nn.Module], Optional[torch.device], Optional[str]]:
    global _model, _device, _load_error
    if _model is not None:
        return _model, _device, None
    if _load_error is not None:
        return None, None, _load_error

    with _lock:
        if _model is not None:
            return _model, _device, None
        if _load_error is not None:
            return None, None, _load_error

        weights_path = Path(os.environ.get("SPECTRA_WEIGHTS_PATH", str(DEFAULT_WEIGHTS_PATH)))
        w2v_cfg_path = Path(os.environ.get("SPECTRA_W2V_CONFIG_PATH", str(DEFAULT_W2V_CONFIG_PATH)))
        if not weights_path.is_file():
            _load_error = f"Spectra-AASIST3 weights not found at {weights_path}"
            return None, None, _load_error
        if not w2v_cfg_path.is_file():
            _load_error = f"Wav2Vec2 offline config not found at {w2v_cfg_path}"
            return None, None, _load_error

        try:
            preferred = _select_device()
            try:
                net = _build_offline_net(weights_path, w2v_cfg_path)
                net.to(preferred)
                net.eval()
                device = preferred
            except RuntimeError:
                if preferred.type != "cuda":
                    raise
                device = torch.device("cpu")
                net = _build_offline_net(weights_path, w2v_cfg_path)
                net.to(device)
                net.eval()

            _model = net
            _device = device
            return _model, _device, None
        except Exception as exc:
            _load_error = f"Failed to load Spectra-AASIST3: {exc}"
            return None, None, _load_error


def warmup() -> dict[str, Any]:
    """Optional startup hook for Person 2 to preload Spectra-AASIST3 and run one dummy window."""
    t0 = time.perf_counter()
    net, device, err = _get_model()
    if err or net is None or device is None:
        return {
            "status": "unavailable",
            "device": None,
            "reason": err,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
    try:
        dummy = torch.zeros(1, WINDOW_SAMPLES, device=device, dtype=torch.float32)
        with torch.inference_mode():
            _ = net(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {
            "status": "completed",
            "device": device.type,
            "reason": None,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "device": device.type,
            "reason": f"Warmup failed: {exc}",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }


def _fft_resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited FFT resampling (avoids linear np.interp aliasing artifacts)."""
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    spec = np.fft.rfft(x)
    n_freq = n_out // 2 + 1
    out_spec = np.zeros(n_freq, dtype=spec.dtype)
    m = min(len(spec), n_freq)
    out_spec[:m] = spec[:m]
    return (np.fft.irfft(out_spec, n=n_out) * (n_out / len(x))).astype(np.float32)


def _preemphasis(x: np.ndarray, coeff: float = PREEMPH) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    y = x.copy()
    if len(y) > 1:
        y[1:] = x[1:] - coeff * x[:-1]
    return y


def _make_windows(x: np.ndarray, sr: int = TARGET_SR) -> list[tuple[float, np.ndarray]]:
    """Return list of (start_time_sec, window_64600_float32)."""
    if len(x) < WINDOW_SAMPLES:
        reps = WINDOW_SAMPLES // max(len(x), 1) + 1
        return [(0.0, np.tile(x, reps)[:WINDOW_SAMPLES].astype(np.float32))]

    hop = WINDOW_SAMPLES // 2
    windows: list[tuple[float, np.ndarray]] = []
    pos = 0
    while pos + WINDOW_SAMPLES <= len(x):
        windows.append((round(pos / sr, 2), x[pos : pos + WINDOW_SAMPLES]))
        pos += hop
    if not windows:
        windows.append((0.0, x[:WINDOW_SAMPLES]))
    return windows


def _save_spectrogram(mono_16k: np.ndarray, analysis_id: str) -> str:
    out_dir = EVIDENCE_DIR / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "spectrogram.png"

    fig, ax = plt.subplots(figsize=(8, 3), dpi=120)
    ax.specgram(mono_16k, NFFT=512, Fs=TARGET_SR, noverlap=256, cmap="magma")
    ax.set_title("Spectrogram (16 kHz mono)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)
    return f"/api/evidence/{analysis_id}/spectrogram.png"


def _score_to_verdict(score: float) -> str:
    if score >= UPPER_THRESHOLD:
        return "likely_ai"
    if score <= LOWER_THRESHOLD:
        return "no_evidence_found"
    return "inconclusive"


def _make_response(
    *,
    status: str,
    verdict: Optional[str],
    score: Optional[float],
    reason: Optional[str],
    latency_ms: int,
    evidence: Optional[list[dict[str, str]]] = None,
    duration_sec: float = 0.0,
    sample_rate: int = 0,
    windows: int = 0,
    timeline: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    return {
        "synthetic_speech": {
            "status": status,
            "verdict": verdict,
            "score": score,
            "threshold": THRESHOLD,
            "model": MODEL_INFO,
            "reason": reason,
            "latency_ms": int(latency_ms),
            "evidence": evidence if evidence is not None else [],
        },
        "audio": {
            "duration_sec": round(float(duration_sec), 3),
            "sample_rate": int(sample_rate),
            "windows": int(windows),
            "timeline": timeline if timeline is not None else [],
        },
    }


def predict_audio(audio_path: str, analysis_id: Optional[str] = None) -> dict[str, Any]:
    """Run Spectra-AASIST3 on an audio file and return the agreed detector + timeline dict.

    Never raises on invalid/corrupt files. Returns `status='failed'` with `reason`.
    """
    t0 = time.perf_counter()

    net, device, err = _get_model()
    if err or net is None or device is None:
        return _make_response(
            status="unavailable",
            verdict=None,
            score=None,
            reason=err or "Spectra-AASIST3 unavailable",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    path = Path(audio_path)
    if not path.is_file():
        return _make_response(
            status="failed",
            verdict=None,
            score=None,
            reason=f"Audio file not found: {audio_path}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    try:
        audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
        if audio.size == 0 or orig_sr <= 0:
            raise ValueError(f"Empty or invalid audio data (sr={orig_sr})")
        mono = audio.mean(axis=1)
        orig_duration = len(mono) / float(orig_sr)

        truncated = orig_duration > MAX_DURATION_SEC
        if truncated:
            mono = mono[: int(round(MAX_DURATION_SEC * orig_sr))]

        if orig_sr != TARGET_SR:
            mono_16k = _fft_resample(mono, orig_sr, TARGET_SR)
        else:
            mono_16k = mono.astype(np.float32)

        emph = _preemphasis(mono_16k, PREEMPH)
        win_list = _make_windows(emph, TARGET_SR)

        timeline: list[dict[str, Any]] = []
        win_scores: list[float] = []
        with torch.inference_mode():
            for t_sec, win in win_list:
                xt = torch.from_numpy(win).unsqueeze(0).to(device)
                logits = net(xt).reshape(1, 2)  # index 0 = spoof (fake), index 1 = bona fide
                fake_score = float(torch.softmax(logits, dim=1)[0, 0].item())
                win_scores.append(fake_score)
                timeline.append({"t_sec": t_sec, "score": round(fake_score, 6)})

        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except Exception as exc:
        return _make_response(
            status="failed",
            verdict=None,
            score=None,
            reason=f"Audio decoding/inference error: {exc}",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    agg_score = round(float(np.mean(win_scores)), 6)
    verdict = _score_to_verdict(agg_score)
    reason = DISCLOSURE_TEXT
    if truncated:
        reason = f"Audio exceeds 120s; analysed first 120s only. {DISCLOSURE_TEXT}"

    evidence: list[dict[str, str]] = []
    if analysis_id:
        try:
            url = _save_spectrogram(mono_16k, analysis_id)
            evidence.append(
                {
                    "type": "spectrogram",
                    "url": url,
                    "label": f"Spectrogram · {DISCLOSURE_TEXT}",
                }
            )
        except Exception:
            # Never fail detector result just because spectrogram save failed.
            pass

    return _make_response(
        status="completed",
        verdict=verdict,
        score=agg_score,
        reason=reason,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        evidence=evidence,
        duration_sec=orig_duration,
        sample_rate=orig_sr,
        windows=len(timeline),
        timeline=timeline,
    )
