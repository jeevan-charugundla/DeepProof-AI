# Smoke test on 14 samples — not an accuracy claim.

> **Sample set (`evaluation/samples/`, documented in `README-SAMPLES.md`):**
> - `genuine_1..4` — real photographs (Nikon/Canon EXIF, Pexels)
> - `ai_1..3` — AI-generated images from 2027-01-01 (portrait, street market, puppy)
> - `whatsapp_sim_genuine_1.jpg`, `whatsapp_sim_ai_1.jpg` — simulated WhatsApp compression (1600px, JPEG q70, EXIF stripped)
> - `commfor_dalle2_00000274..00000989.png` — 5 official repo DALL-E 2 test images
> - **No true face-swap deepfake** sample is included yet (FaceForensics++ etc. require access agreements).

---

## Full 14-Sample Score Table (After `batch=1` CUDA Fix, `evaluation/run_smoke_eval.py`)

Note: `img_score` (CommFor-384 sigmoid) and `face_score` (SBI FF-c23 softmax class-1, max across faces) are **raw model scores, NOT calibrated probabilities**.

| filename | img_score | img_verdict | img_ms | faces | face_score | face_verdict | face_ms |
|---|---:|---|---:|---:|---:|---|---:|
| `ai_1_portrait_man.jpg` | `0.000586` | `no_evidence_found` | 40 | 2 | `0.508798` | `inconclusive` | 6648* |
| `ai_2_street_market.jpg` | `0.011672` | `no_evidence_found` | 53 | 24 | `0.750357` | `likely_ai` | 1131 |
| `ai_3_puppy.jpg` | `0.000059` | `no_evidence_found` | 51 | 2 | `0.684957` | `likely_ai` | 252 |
| `commfor_dalle2_00000274.png` | `0.998781` | `likely_ai` | 48 | 0 | `None` | `inconclusive` | 94 |
| `commfor_dalle2_00000420.png` | `0.987381` | `likely_ai` | 54 | 1 | `0.997914` | `likely_ai` | 141 |
| `commfor_dalle2_00000845.png` | `0.963610` | `likely_ai` | 39 | 0 | `None` | `inconclusive` | 93 |
| `commfor_dalle2_00000916.png` | `0.950821` | `likely_ai` | 51 | 0 | `None` | `inconclusive` | 123 |
| `commfor_dalle2_00000989.png` | `0.765535` | `likely_ai` | 50 | 3 | `0.116330` | `no_evidence_found` | 203 |
| `genuine_1_portrait_man.jpg` | `0.002380` | `no_evidence_found` | 123 | 1 | `0.738011` | `likely_ai` | 782 |
| `genuine_2_portrait_woman.jpg` | `0.000193` | `no_evidence_found` | 43 | 1 | `0.035369` | `no_evidence_found` | 141 |
| `genuine_3_charminar.jpg` | `0.016032` | `no_evidence_found` | 37 | 1 | `0.101856` | `no_evidence_found` | 77 |
| `genuine_4_landscape.jpg` | `0.000544` | `no_evidence_found` | 51 | 0 | `None` | `inconclusive` | 87 |
| `whatsapp_sim_ai_1.jpg` | `0.000375` | `no_evidence_found` | 50 | 2 | `0.554651` | `inconclusive` | 199 |
| `whatsapp_sim_genuine_1.jpg` | `0.001866` | `no_evidence_found` | 52 | 1 | `0.239008` | `no_evidence_found` | 172 |

*\*First real CUDA face inference in the process triggers one-time cuDNN kernel loading; every subsequent image (even 3–24 faces) reuses the single `batch=1` kernel.*

---

## Flagged Failures & Unexpected Scores (Honest Disclosure)

### Genuine photo scoring > 0.35
- **`genuine_1_portrait_man.jpg` on SBI (`0.738011`, `likely_ai`)** — **FALSE POSITIVE.** CommFor-384 correctly gave it `0.002380` (`no_evidence_found`). After simulated WhatsApp compression (`whatsapp_sim_genuine_1.jpg`, 1600px JPEG q70), SBI dropped to `0.239008` (`no_evidence_found`). This shows SBI is sensitive to high-resolution portrait sharpness/compression differences and is NOT reliable as a standalone "proven fake" signal.
- **On CommFor-384:** **0/5** genuine photos scored > 0.35 (range `0.000193` – `0.016032`).

### AI-generated images scoring < 0.65
- **On CommFor-384 — ALL 4 brand-new 2027 AI images MISSED:**
  - `ai_1_portrait_man.jpg`: **`0.000586`** (`no_evidence_found`)
  - `ai_2_street_market.jpg`: **`0.011672`** (`no_evidence_found`)
  - `ai_3_puppy.jpg`: **`0.000059`** (`no_evidence_found`)
  - `whatsapp_sim_ai_1.jpg`: **`0.000375`** (`no_evidence_found`)
  - *Explanation:* CommFor-384 (`OwensLab/commfor-model-384`) was trained on generators up to ~2024. It caught **5/5** official DALL-E 2 images (`0.7655` – `0.9988`), with zero false positives on genuine photos (`0.0002` – `0.0160`), **but completely overlaps genuine photos on these 2027 AI images**. No threshold adjustment can separate them.
- **On SBI EfficientNet-B4 (FF-c23):**
  - `ai_1_portrait_man.jpg`: `0.508798` (`inconclusive`)
  - `whatsapp_sim_ai_1.jpg`: `0.554651` (`inconclusive`)
  - `commfor_dalle2_00000989.png`: `0.116330` (`no_evidence_found`)
  - *Explanation:* SBI was trained specifically on **self-blended face-swap boundaries** (FaceForensics++ c23), not full-frame image generation.

### Face-detector false positives (YuNet)
- **`ai_3_puppy.jpg`:** YuNet detected **2 false-positive "faces"** on a puppy (SBI scored `0.684957`, `likely_ai`).
- **`ai_2_street_market.jpg`:** YuNet detected **24 tiny faces** (SBI scored `0.750357`, `likely_ai`).

---

## SBI Latency Investigation (`evaluation/bench_sbi.py`)

**Root cause:** Running SBI with variable batch size `B` (1, 2, 3, 24 faces) triggered a **~6.2–6.6 s cuDNN kernel compilation stall on every new batch size** and spiked VRAM to `1,625–1,709 MB`.

| Configuration (5 face images, 31 faces) | Total Time | Peak CUDA VRAM | `00000420` (1f) | `ai_1` (2f) | `00000989` (3f) | `ai_2` (24f) | `genuine_1` (1f) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA `batch=var`, `bench=False` (before) | 25,819.3 ms | 1,625.0 MB | 6,188.3 ms | 6,531.2 ms | 6,596.5 ms | 6,387.8 ms | 115.5 ms |
| **CUDA `batch=1`, `bench=False` (chosen)** | **1,459.9 ms** | **144.2 MB** | **35.2 ms** | **135.5 ms** | **125.7 ms** | **1,113.5 ms** | **50.0 ms** |
| CUDA `batch=1`, `bench=True` (rejected) | 897.1 ms* | 144.2 MB* | 25.9 ms | 54.5 ms | 99.3 ms | 680.0 ms | 37.4 ms |
| CPU `batch=1`, `bench=False` | 6,542.9 ms | CPU | 150.8 ms | 340.4 ms | 557.3 ms | 5,303.9 ms | 190.5 ms |

*\*In a fresh process, `cudnn.benchmark=True` caused a **12,235 ms warmup** + **28,504 ms** first-call stall and spiked peak VRAM to **2,823.4 MB** — rejected.*

**End-to-end `run_smoke_eval.py` before vs after (`batch=1`, `cudnn.benchmark=False`):**
- Total wall time: **39 s → 21 s**
- Peak CUDA allocated: **`1,708.9 MB` → `226.8 MB`** (**7.5× less VRAM**, 3.7% of 6 GB)
- Peak CUDA reserved: **`2,974.0 MB` → `260.0 MB`** (**11.4× less reserved**)
- Process RSS RAM: **`1,400.8 MB`** (8.6% of 16 GB)

---

## Thresholds & Reasoning

Both `backend/app/detectors/image_detector.py` and `backend/app/detectors/face_detector.py` use:
- `THRESHOLD = 0.50`
- `LOWER_THRESHOLD = 0.35`
- `UPPER_THRESHOLD = 0.65`

**Reasoning:**
- **CommFor-384:** All 5 genuine photos scored `≤ 0.0160` (far below `0.35`), and all 5 official DALL-E 2 images scored `≥ 0.7655` (far above `0.65`). Lowering `UPPER_THRESHOLD` would not rescue the 2027 AI images (`0.000059`–`0.0117`) without flooding genuine photos with false positives. `[0.35, 0.65]` is the honest, clean operating band.
- **SBI EfficientNet-B4 (FF-c23):** Kept at `[0.35, 0.65]` (**provisional**) because no true face-swap deepfake sample has been tested yet and `genuine_1` produced a false positive (`0.7380`). Do not lower/raise the band to hide a single sample's failure.

---

## Offline Proof & Licence Disclosure

- **Offline proof:** `OFFLINE_PROOF: PASS` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `socket.socket.connect` + `socket.create_connection` hard-blocked; zero network attempts).
- **Licences (mandatory README/report disclosure):**
  - Community Forensics-384: **MIT**
  - OpenCV Zoo YuNet: **MIT**
  - SBI EfficientNet-B4 (`FFc23.tar`): **Academic / Non-Profit Organization Noncommercial Research Use Only** (Yamasaki Lab, The University of Tokyo).
