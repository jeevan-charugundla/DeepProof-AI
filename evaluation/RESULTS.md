# Smoke test on 14 samples — not an accuracy claim.

> **Sample set (`evaluation/samples/`, documented in `README-SAMPLES.md`):**
> - `genuine_1..4` — real photographs (Nikon/Canon EXIF, Pexels)
> - `ai_1..3` — AI-generated images from 2027-01-01 (portrait, street market, puppy)
> - `whatsapp_sim_genuine_1.jpg`, `whatsapp_sim_ai_1.jpg` — simulated WhatsApp compression (1600px, JPEG q70, EXIF stripped)
> - `commfor_dalle2_00000274..00000989.png` — 5 official repo DALL-E 2 test images
> - **No true face-swap deepfake** sample is included yet (FaceForensics++ etc. require access agreements).

---

## Full 14-Sample Score Table (Final — 1280px YuNet + `.contiguous()` `batch=1` + SBI `UPPER_THRESHOLD=0.80`)

Note: `img_score` (CommFor-384 sigmoid) and `face_score` (SBI FF-c23 softmax class-1, max across faces) are **raw model scores, NOT calibrated probabilities**.

| filename | img_score | img_verdict | img_ms | faces | face_score | face_verdict | face_ms |
|---|---:|---|---:|---:|---:|---|---:|
| `ai_1_portrait_man.jpg` | `0.000586` | `no_evidence_found` | 40 | 1 | `0.178177` | `no_evidence_found` | 151 |
| `ai_2_street_market.jpg` | `0.011672` | `no_evidence_found` | 49 | 0 | `None` | `inconclusive` | 93 |
| `ai_3_puppy.jpg` | `0.000059` | `no_evidence_found` | 49 | 0 | `None` | `inconclusive` | 89 |
| `commfor_dalle2_00000274.png` | `0.998781` | `likely_ai` | 57 | 0 | `None` | `inconclusive` | 98 |
| `commfor_dalle2_00000420.png` | `0.987381` | `likely_ai` | 52 | 1 | `0.997917` | `likely_ai` | 149 |
| `commfor_dalle2_00000845.png` | `0.963610` | `likely_ai` | 45 | 0 | `None` | `inconclusive` | 98 |
| `commfor_dalle2_00000916.png` | `0.950821` | `likely_ai` | 50 | 0 | `None` | `inconclusive` | 90 |
| `commfor_dalle2_00000989.png` | `0.765535` | `likely_ai` | 47 | 3 | `0.115532` | `no_evidence_found` | 180 |
| `genuine_1_portrait_man.jpg` | `0.002380` | `no_evidence_found` | 116 | 1 | `0.592519` | `inconclusive` | 201 |
| `genuine_2_portrait_woman.jpg` | `0.000193` | `no_evidence_found` | 32 | 1 | `0.035520` | `no_evidence_found` | 96 |
| `genuine_3_charminar.jpg` | `0.016032` | `no_evidence_found` | 20 | 1 | `0.101974` | `no_evidence_found` | 47 |
| `genuine_4_landscape.jpg` | `0.000544` | `no_evidence_found` | 32 | 0 | `None` | `inconclusive` | 62 |
| `whatsapp_sim_ai_1.jpg` | `0.000375` | `no_evidence_found` | 26 | 1 | `0.116340` | `no_evidence_found` | 92 |
| `whatsapp_sim_genuine_1.jpg` | `0.001866` | `no_evidence_found` | 28 | 1 | `0.523248` | `inconclusive` | 112 |

---

## Face Detection Scale Fix Before vs After (`YUNET_MAX_SIDE=1280`, `YUNET_SCORE_THRESHOLD=0.87`, `MIN_FACE_RATIO=0.05`, `MAX_FACES=5`)

| filename | faces (full-res, 0.85) | faces (1280px, 0.87) | Notes |
|---|---:|---:|---|
| `ai_1_portrait_man.jpg` | 1 | **1** | Unchanged (conf `0.951` at 1280px). |
| `ai_2_street_market.jpg` | 0 | **0** | Unchanged (tiny crowd faces `< 5%`). |
| `ai_3_puppy.jpg` | 0 | **0** | Unchanged (puppy FP `0.855` at 1280px dropped by `0.87`). |
| `commfor_dalle2_00000274.png` | 0 | **0** | Unchanged. |
| `commfor_dalle2_00000420.png` | 1 | **1** | Unchanged (conf `0.906`). |
| `commfor_dalle2_00000845.png` | 0 | **0** | Unchanged. |
| `commfor_dalle2_00000916.png` | 0 | **0** | Unchanged. |
| `commfor_dalle2_00000989.png` | 3 | **3** | Unchanged (all 3 real faces `0.889–0.929`). |
| `genuine_1_portrait_man.jpg` | 0 | **1** | **Recovered!** Conf jumped `0.628 → 0.923` at 1280px; SBI verdict `inconclusive` (`0.5925`). |
| `genuine_2_portrait_woman.jpg` | 1 | **1** | Unchanged (conf `0.875`). |
| `genuine_3_charminar.jpg` | 1 | **1** | Unchanged (conf `0.878`). |
| `genuine_4_landscape.jpg` | 0 | **0** | Unchanged. |
| `whatsapp_sim_ai_1.jpg` | 1 | **1** | Unchanged. |
| `whatsapp_sim_genuine_1.jpg` | 1 | **1** | Unchanged (conf `0.923` at 1280px; SBI verdict `inconclusive`, `0.5232`). |

---

## SBI Warmup & Latency Root-Cause Fix

- **Root cause found by profiling:** `warmup()` used contiguous NCHW `torch.rand(1, 3, 380, 380)`, while `predict_face()` passed `crop_resized.transpose((2, 0, 1))`, which had **NHWC channels-last strides** — forcing a **3,772 ms** NHWC cuDNN kernel compile on the very first real image.
- **Fix:** Added `.contiguous()` on the input tensor in `predict_face()` (plus 2 `torch.rand` + `.softmax(1)` passes in `warmup()`).
- **Fresh-process timing evidence:**
  - Before fix: `warmup = 800 ms`, **first `predict_face("ai_1_portrait_man.jpg") = 5,498 ms`**
  - After fix: `warmup = 749 ms`, **first `predict_face("ai_1_portrait_man.jpg") = 114 ms`** (**48× faster**, well under `500 ms`!)
- **Full 14-sample `run_smoke_eval.py` progression:** `39 s` (`batch=var`) → `21 s` (`batch=1`) → **`~5.6 s`** (`.contiguous()` + 1280px YuNet)!
- **Memory footprint:** Peak CUDA allocated **`226.8 MB`** (3.7% of 6 GB), reserved **`260.0 MB`** (4.2% of 6 GB), Process RSS RAM **`1,357.9 MB`** (8.3% of 16 GB).
- **Offline proof:** `OFFLINE_PROOF: PASS` (sockets hard-blocked; zero network attempts).

---

## Thresholds & Limitations

### Community Forensics-384 (`backend/app/detectors/image_detector.py` — unchanged)
- `THRESHOLD = 0.50`, `LOWER_THRESHOLD = 0.35`, `UPPER_THRESHOLD = 0.65`
- All 5 genuine photos scored `≤ 0.0160` (`no_evidence_found`); all 5 official DALL-E 2 images scored `≥ 0.7655` (`likely_ai`).
- **Plain limitation:** Detects DALL-E 2 / older-generator images reliably; newest generators may score as no_evidence_found.

### SBI EfficientNet-B4 (`FFc23`) + YuNet (`backend/app/detectors/face_detector.py`)
- `THRESHOLD = 0.50`, `LOWER_THRESHOLD = 0.35`, **`UPPER_THRESHOLD = 0.80`**
- **Provisional status:** Tuned on a small sample, pending a true face-swap deepfake sample. Genuine portrait `genuine_1` now scores `0.5925` (`inconclusive`) and `whatsapp_sim_genuine_1` scores `0.5232` (`inconclusive`) — zero false `likely_ai` accusations across all 14 samples.

---

## Licence Disclosure (Mandatory for README & Expo Report)
- **Community Forensics-384:** MIT License.
- **OpenCV Zoo YuNet:** MIT License.
- **SBI EfficientNet-B4 (`FFc23.tar`):** **Academic / Non-Profit Organization Noncommercial Research Use Only** (Yamasaki Lab, The University of Tokyo).
