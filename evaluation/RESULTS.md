# Smoke test on 14 samples — not an accuracy claim.

> **Sample set (`evaluation/samples/`, documented in `README-SAMPLES.md`):**
> - `genuine_1..4` — real photographs (Nikon/Canon EXIF, Pexels)
> - `ai_1..3` — AI-generated images from 2027-01-01 (portrait, street market, puppy)
> - `whatsapp_sim_genuine_1.jpg`, `whatsapp_sim_ai_1.jpg` — simulated WhatsApp compression (1600px, JPEG q70, EXIF stripped)
> - `commfor_dalle2_00000274..00000989.png` — 5 official repo DALL-E 2 test images
> - **No true face-swap deepfake** sample is included yet (FaceForensics++ etc. require access agreements).

---

## Full 14-Sample Score Table (Final — After YuNet Filtering + SBI `batch=1` + `UPPER_THRESHOLD=0.80`)

Note: `img_score` (CommFor-384 sigmoid) and `face_score` (SBI FF-c23 softmax class-1, max across faces) are **raw model scores, NOT calibrated probabilities**.

| filename | img_score | img_verdict | img_ms | faces | face_score | face_verdict | face_ms |
|---|---:|---|---:|---:|---:|---|---:|
| `ai_1_portrait_man.jpg` | `0.000586` | `no_evidence_found` | 38 | 1 | `0.047733` | `no_evidence_found` | 3962* |
| `ai_2_street_market.jpg` | `0.011672` | `no_evidence_found` | 32 | 0 | `None` | `inconclusive` | 140 |
| `ai_3_puppy.jpg` | `0.000059` | `no_evidence_found` | 41 | 0 | `None` | `inconclusive` | 186 |
| `commfor_dalle2_00000274.png` | `0.998781` | `likely_ai` | 45 | 0 | `None` | `inconclusive` | 84 |
| `commfor_dalle2_00000420.png` | `0.987381` | `likely_ai` | 47 | 1 | `0.997914` | `likely_ai` | 136 |
| `commfor_dalle2_00000845.png` | `0.963610` | `likely_ai` | 41 | 0 | `None` | `inconclusive` | 84 |
| `commfor_dalle2_00000916.png` | `0.950821` | `likely_ai` | 40 | 0 | `None` | `inconclusive` | 90 |
| `commfor_dalle2_00000989.png` | `0.765535` | `likely_ai` | 54 | 3 | `0.116330` | `no_evidence_found` | 223 |
| `genuine_1_portrait_man.jpg` | `0.002380` | `no_evidence_found` | 123 | 0 | `None` | `inconclusive` | 779 |
| `genuine_2_portrait_woman.jpg` | `0.000193` | `no_evidence_found` | 31 | 1 | `0.035369` | `no_evidence_found` | 100 |
| `genuine_3_charminar.jpg` | `0.016032` | `no_evidence_found` | 17 | 1 | `0.101856` | `no_evidence_found` | 60 |
| `genuine_4_landscape.jpg` | `0.000544` | `no_evidence_found` | 37 | 0 | `None` | `inconclusive` | 71 |
| `whatsapp_sim_ai_1.jpg` | `0.000375` | `no_evidence_found` | 30 | 1 | `0.228296` | `no_evidence_found` | 113 |
| `whatsapp_sim_genuine_1.jpg` | `0.001866` | `no_evidence_found` | 29 | 1 | `0.239008` | `no_evidence_found` | 229 |

*\*First real CUDA face inference in the process triggers one-time cuDNN kernel loading; every subsequent image reuses the single `batch=1` kernel.*

---

## Face Filtering Before vs After (`YUNET_SCORE_THRESHOLD=0.85`, `MIN_FACE_RATIO=0.05`, `MAX_FACES=5`)

| filename | faces_found (before) | faces_found (after) | Effect |
|---|---:|---:|---|
| `ai_1_portrait_man.jpg` | 2 | **1** | Dropped 1.2% noise patch (conf 0.799); SBI score dropped `0.5088 → 0.0477`. |
| `ai_2_street_market.jpg` | 24 | **0** | Dropped 24 tiny crowd faces (< 3% of min image dimension). |
| `ai_3_puppy.jpg` | 2 | **0** | Dropped puppy false positive (conf 0.833) + 1.1% noise patch. |
| `commfor_dalle2_00000274.png` | 0 | **0** | Unchanged. |
| `commfor_dalle2_00000420.png` | 1 | **1** | Kept (conf 0.906, 48.3% of image). |
| `commfor_dalle2_00000845.png` | 0 | **0** | Unchanged. |
| `commfor_dalle2_00000916.png` | 0 | **0** | Unchanged. |
| `commfor_dalle2_00000989.png` | 3 | **3** | Kept all 3 real faces (conf 0.889–0.929, 7.1–8.6%). |
| `genuine_1_portrait_man.jpg` | 1 | **0** | Side effect: at 2500×3746 YuNet conf was `0.628 < 0.85` (kept at 1068×1600 in `whatsapp_sim_genuine_1.jpg`, conf `0.889`). |
| `genuine_2_portrait_woman.jpg` | 1 | **1** | Kept (conf 0.875, 63.5%). |
| `genuine_3_charminar.jpg` | 1 | **1** | Kept (conf 0.878, 7.6%). |
| `genuine_4_landscape.jpg` | 0 | **0** | Unchanged. |
| `whatsapp_sim_ai_1.jpg` | 2 | **1** | Dropped 1.4% noise patch (conf 0.709); SBI score dropped `0.5547 → 0.2283`. |
| `whatsapp_sim_genuine_1.jpg` | 1 | **1** | Kept (conf 0.889, 52.6%). |

---

## Thresholds & Limitations

### Community Forensics-384 (`backend/app/detectors/image_detector.py` — unchanged)
- `THRESHOLD = 0.50`, `LOWER_THRESHOLD = 0.35`, `UPPER_THRESHOLD = 0.65`
- All 5 genuine photos scored `≤ 0.0160` (`no_evidence_found`); all 5 official DALL-E 2 images scored `≥ 0.7655` (`likely_ai`).
- **Plain limitation:** Detects DALL-E 2 / older-generator images reliably; newest generators may score as no_evidence_found. (All 4 new 2027 AI images scored `0.000059`–`0.0117`, overlapping genuine photos — cannot be fixed by lowering the threshold.)

### SBI EfficientNet-B4 (`FFc23`) + YuNet (`backend/app/detectors/face_detector.py`)
- `THRESHOLD = 0.50`, `LOWER_THRESHOLD = 0.35`, **`UPPER_THRESHOLD = 0.80`**
- Raised `UPPER_THRESHOLD` from `0.65` to `0.80` (keeping `LOWER_THRESHOLD = 0.35`) because `genuine_1_portrait_man.jpg` scored **`0.7380`** before YuNet confidence filtering — at `0.80`, a genuine portrait scoring `0.738` lands in **`inconclusive`** rather than **`likely_ai`**. False accusations are worse than misses for our demo.
- **Provisional status:** This `0.80` upper bound is **provisional, tuned on a small sample, pending a true face-swap deepfake sample**.

---

## SBI Latency Fix & Memory Footprint

- **Fix:** Fixed `batch=1` per-face loop with `cudnn.benchmark = False` (avoids 6.2–6.6 s cuDNN kernel compilation stalls on every new face count and avoids the 12.2 s / 28.5 s stall caused by `cudnn.benchmark = True`).
- **End-to-end 14-sample `evaluation/run_smoke_eval.py`:**
  - Wall time: **39 s → 16 s**
  - Peak CUDA allocated: **`1,708.9 MB` → `226.8 MB`** (**3.7%** of 6 GB VRAM)
  - Peak CUDA reserved: **`2,974.0 MB` → `260.0 MB`** (**4.2%** of 6 GB VRAM)
  - Process RSS RAM: **`1,420.4 MB`** (**8.7%** of 16 GB RAM)
- **Offline proof:** `OFFLINE_PROOF: PASS` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, sockets hard-blocked; zero network attempts).

---

## Licence Disclosure (Mandatory for README & Expo Report)
- **Community Forensics-384:** MIT License.
- **OpenCV Zoo YuNet:** MIT License.
- **SBI EfficientNet-B4 (`FFc23.tar`):** **Academic / Non-Profit Organization Noncommercial Research Use Only** (Yamasaki Lab, The University of Tokyo).
