# Smoke test on 5 samples — not an accuracy claim.

> **Important:** Only the **5 official DALL-E 2 test images** from
> `JeongsooP/Community-Forensics/main/test_images/` were present in `evaluation/samples/`
> when this file was generated. Genuine camera photos, confirmed face-swap deepfakes,
> newest-generation images, and a WhatsApp-compressed copy have **not yet been supplied**,
> so genuine-vs-fake separation and compression robustness are not yet measured.

---

## Score Table — Both Detectors (`evaluation/run_smoke_eval.py`, CUDA)

Note: `img_score` (CommFor-384 sigmoid) and `face_score` (SBI FF-c23 softmax class-1, max across faces) are **raw model scores, NOT calibrated probabilities**.

| filename | img_score | img_verdict | img_ms | faces | face_score | face_verdict | face_ms |
|---|---:|---|---:|---:|---:|---|---:|
| `commfor_dalle2_00000274.png` | `0.998781` | `likely_ai` | 52 | 0 | `None` | `inconclusive` (`No face detected in image`) | 101 |
| `commfor_dalle2_00000420.png` | `0.987381` | `likely_ai` | 51 | 1 | `0.997914` | `likely_ai` | 3981 |
| `commfor_dalle2_00000845.png` | `0.963610` | `likely_ai` | 37 | 0 | `None` | `inconclusive` (`No face detected in image`) | 101 |
| `commfor_dalle2_00000916.png` | `0.950821` | `likely_ai` | 48 | 0 | `None` | `inconclusive` (`No face detected in image`) | 87 |
| `commfor_dalle2_00000989.png` | `0.765535` | `likely_ai` | 44 | 3 | `0.116212` | `no_evidence_found` | 4113 |

### GPU vs CPU Latency (`evaluation/kill_test.py`)

| Model | CUDA Avg Latency | CPU Avg Latency | Notes |
|---|---:|---:|---|
| CommFor-384 | **17.5 ms** (37–52 ms w/ PIL) | **170.6 ms** | Exact 4/4 decimal match on CPU vs official notebook (`0.9988`, `0.9878`, `0.9569`, `0.9516`, `0.7860`). |
| SBI EfficientNet-B4 (FF-c23) + YuNet | **3981–4113 ms** (face images) / **87–101 ms** (no face) | **618.7 ms** (face images) / **75–103 ms** (no face) | First CUDA run per batch size (1 face, 3 faces) triggers cuDNN autotuning/compilation. |

---

## Thresholds & Uncertain Band (Both Detectors)

Configured in both `backend/app/detectors/image_detector.py` and `backend/app/detectors/face_detector.py`:

- `THRESHOLD = 0.50`
- `LOWER_THRESHOLD = 0.35`
- `UPPER_THRESHOLD = 0.65`
  - `score >= 0.65` → `likely_ai`
  - `score <= 0.35` → `no_evidence_found` (never "real", "genuine", or "proven")
  - `0.35 < score < 0.65` → `inconclusive`

**Reasoning from the actual numbers:**
- On the 5 official DALL-E 2 samples, **CommFor-384** scores span `0.7655` to `0.9988` — all sit comfortably above `UPPER_THRESHOLD = 0.65`.
- On **SBI EfficientNet-B4 (FF-c23)**, `commfor_dalle2_00000420.png` (1 face) scored `0.9979` (`likely_ai`), while `commfor_dalle2_00000989.png` (3 faces) scored `0.1162` (`no_evidence_found`).
- We **cannot** measure where genuine photos and fake images separate or overlap yet because zero genuine photos and zero confirmed deepfakes are in `evaluation/samples/`. Keeping the wide band `[0.35, 0.65]` around `0.50` is deliberately conservative until real samples are added and re-run.

---

## Known Weaknesses Observed & Expected

1. **Detectors measure different artifacts — never blend scores:** On `commfor_dalle2_00000989.png`, CommFor-384 scored `0.7655` (`likely_ai`) while SBI scored `0.1162` (`no_evidence_found`) across 3 detected faces. SBI is trained specifically on **self-blended face-swap boundaries** (FaceForensics++ c23), not full-frame DALL-E 2 generation.
2. **Crop-margin sensitivity (observed):** Changing SBI's face crop margin from `12.5%` (`w/8`) to `20%` shifted `commfor_dalle2_00000989.png` from `0.0470` to `0.1162` (and `00000420.png` from `0.9993` to `0.9979`).
3. **Sample coverage gap:** No genuine photos, no confirmed face-swap deepfakes, no newest-generation image models (e.g., Flux, Midjourney v6+, GPT Image), and no WhatsApp-compressed copies have been tested yet.
4. **Compression & small faces:** Heavy JPEG/WhatsApp recompression and tiny/occluded faces typically degrade high-frequency synthesis/blending cues and can cause missed YuNet detections or lower scores.
5. **SBI CUDA first-batch latency:** First inference at a new face count (1, 3) incurs ~3.8–4.1 s of cuDNN kernel autotuning on RTX 4050.
6. **Licence disclosure (mandatory for README & expo report):**
   - **Community Forensics-384:** MIT License.
   - **OpenCV Zoo YuNet:** MIT License.
   - **SBI (Self-Blended Images, `FFc23.tar`):** **Academic / Non-Profit Organization Noncommercial Research Use Only** (Yamasaki Lab, The University of Tokyo). Separate agreement required for commercial use.

---

## VRAM, RAM & Offline Proof

- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Windows, Python 3.12.14, `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`.
- **Peak CUDA VRAM allocated (both models loaded together):** **`356.4 MB`** (~5.8% of 6 GB VRAM).
- **Peak CUDA VRAM reserved:** **`524.0 MB`** (~8.5% of 6 GB VRAM).
- **Process RSS RAM:** Not captured (`GetProcessMemoryInfo` returned 0 in `run_smoke_eval.py`); combined weights on disk total **218.2 MB** (`83.22 MB` + `134.75 MB` + `0.23 MB`).
- **Offline inference proof:** Verified programmatically with `evaluation/run_smoke_eval.py` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `socket.socket.connect` + `socket.create_connection` monkey-patched to raise `RuntimeError`). Result: **`OFFLINE_PROOF: PASS`** — all 5 samples completed with zero network attempts. *(I cannot toggle the laptop's physical Wi-Fi adapter from this shell; please run `evaluation/run_smoke_eval.py` once with Wi-Fi off before the expo demo as a final physical check.)*
