# DeepProof AI — Detector Smoke-Test Results (Task 4)

> **Important:** This is an **initial smoke test**, **NOT an accuracy claim** or benchmark.
> Only the **5 official DALL-E 2 test images** from `JeongsooP/Community-Forensics/main/test_images/`
> were present in `evaluation/samples/` when this report was generated.
> Genuine photos, face deepfake samples, newer-generator images, and a WhatsApp-compressed copy
> still need to be added to `evaluation/samples/` and re-run to finalize the operating band.

---

## Hardware & Runtime Environment

- **OS:** Windows
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)
- **Python:** 3.12.14 (`.venv`)
- **PyTorch:** `2.14.1+cu126` (`torchvision==0.29.1+cu126`)
- **Offline verification:** Run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; all weights loaded from local `models/` (`pretrained=False` for ViT, `EfficientNet.from_name` for SBI). Zero runtime downloads.
- **Peak CUDA VRAM allocated:**
  - CommFor-384: **106.9 MB**
  - SBI EfficientNet-B4 (FF-c23): **275.0 MB**
  - Combined peak: **~382 MB / 6,144 MB** (very comfortable on 6 GB VRAM)

---

## Kill-Test Benchmark (GPU vs CPU)

```text
KILL TEST: CommFor PASS (CUDA 17.3 ms, CPU 160.2 ms) | SBI PASS (CUDA 3874.6 ms (4 faces), CPU 418.4 ms (4 faces)) | Face detector: OpenCV Zoo YuNet (MIT) | Blockers: none
```

### Community Forensics-384 (`OwensLab/commfor-model-384`, MIT)

Note: `sigmoid_score` is the raw sigmoid-mapped model output, **NOT a calibrated probability**.

| Sample | Official Repo Notebook | CPU Score | CUDA Score | CPU (ms) | CUDA (ms) | Wrapper Verdict |
|---|---:|---:|---:|---:|---:|---|
| `commfor_dalle2_00000274.png` | `0.9988` | `0.9988` | `0.9988` | 157.6 | 17.7 | `likely_ai` |
| `commfor_dalle2_00000420.png` | `0.9878` | `0.9878` | `0.9874` | 160.8 | 17.7 | `likely_ai` |
| `commfor_dalle2_00000845.png` | `0.9569` | `0.9569` | `0.9636` | 161.2 | 17.1 | `likely_ai` |
| `commfor_dalle2_00000916.png` | `0.9516` | `0.9516` | `0.9508` | 162.4 | 16.4 | `likely_ai` |
| `commfor_dalle2_00000989.png` | `0.7860` | `0.7860` | `0.7655` | 159.0 | 17.7 | `likely_ai` |
| **Average** | — | — | — | **160.2** | **17.3** | — |

Exact **4/4 decimal match** on CPU vs the official `eval_using_huggingface.ipynb` output confirms our preprocessing and architecture faithfully match upstream. Small CPU↔CUDA float differences (up to `0.02` on `00000989.png`) are expected FP32/cuDNN numerical differences.

### SBI EfficientNet-B4 (`FFc23`, non-commercial research only) + OpenCV Zoo YuNet (MIT)

Note: `score` is the raw softmax class-1 model score (max across detected faces), **NOT a calibrated probability**.

| Sample | Faces Found | CPU Max Score | CUDA Max Score | CPU (ms) | CUDA (ms) | Wrapper Verdict |
|---|---:|---:|---:|---:|---:|---|
| `commfor_dalle2_00000274.png` | 0 | — | — | 58.7 | 187.3 | `inconclusive` (`No face detected in image`) |
| `commfor_dalle2_00000420.png` | 1 | `0.9993` | `0.9993` | 269.2 | 3975.7 | `likely_ai` |
| `commfor_dalle2_00000845.png` | 0 | — | — | 56.0 | 66.0 | `inconclusive` (`No face detected in image`) |
| `commfor_dalle2_00000916.png` | 0 | — | — | 57.5 | 64.3 | `inconclusive` (`No face detected in image`) |
| `commfor_dalle2_00000989.png` | 3 | `0.0471` | `0.0470` | 567.7 | 3773.6 | `no_evidence_found` |

> **Latency note on SBI CUDA:** First inference at a new batch size (1 face, then 3 faces) triggered ~3.8 s of cuDNN kernel autotuning/compilation on RTX 4050. Calling warmup or running SBI on CPU (`~418 ms` avg on face-containing images) gives predictable sub-second latency; both GPU and CPU fallback work cleanly.

---

## Thresholds & Uncertain Band (Provisional)

Current values configured in both `backend/app/detectors/image_detector.py` and `backend/app/detectors/face_detector.py`:

- **Nominal threshold:** `0.50`
- **Uncertain band:** `[0.35, 0.65]`
  - `score >= 0.65` → `likely_ai`
  - `score <= 0.35` → `no_evidence_found` (never "real", "genuine", or "proven")
  - `0.35 < score < 0.65` → `inconclusive`

**Reasoning:**
- On the 5 official DALL-E 2 samples, CommFor-384 scores ranged from `0.7655` to `0.9988` — all cleanly above `0.65`.
- We **cannot** properly validate the lower bound (`0.35`) or false-positive rate yet because **zero genuine photos** and **zero real face photos** were available in `evaluation/samples/`.
- `[0.35, 0.65]` is kept intentionally wide around `0.50` until user-provided genuine, modern-AI, deepfake, and WhatsApp-compressed samples are run.

---

## Honest Limitations & Observed Weaknesses

1. **Detectors measure different things — never blend scores:** On `commfor_dalle2_00000989.png`, CommFor-384 scored `0.7655` (`likely_ai`), while SBI scored `0.0470` (`no_evidence_found`) across 3 detected faces. SBI is trained specifically to spot **self-blended face-swap boundaries** (FaceForensics++ c23), **not** full-frame DALL-E 2 image generation.
2. **Sample coverage gap:** No genuine camera photos, no confirmed face-swap deepfakes, no newest-generation image models (e.g., Flux/Midjourney v6+/GPT Image), and no WhatsApp/JPEG-recompressed copies have been tested yet.
3. **Compression sensitivity:** Heavy social-media/WhatsApp recompression and resizing typically degrade high-frequency synthesis/blending artifacts and push scores toward `inconclusive` or false negatives.
4. **Licence disclosure (mandatory for README & expo report):**
   - **Community Forensics-384:** MIT License.
   - **OpenCV Zoo YuNet:** MIT License.
   - **SBI (Self-Blended Images, `FFc23.tar`):** **Academic / Non-Profit Organization Noncommercial Research Use Only** (Yamasaki Lab, The University of Tokyo). Not for commercial deployment without a separate licence agreement.
5. **Interpretation rule:** A model prediction cannot prove media is genuine or that a depicted event occurred. Scores are raw model outputs, not probabilities.

---

## Next Step to Finalize Task 4

Drop into `evaluation/samples/`:
- 3–5 genuine camera photos (including portraits)
- 3–5 AI-generated images (including newer generators if available)
- 2–3 face deepfake images
- 1 WhatsApp-compressed copy of an AI/deepfake image

Then re-run:
```powershell
.venv\Scripts\python.exe evaluation\kill_test.py --device both
.venv\Scripts\python.exe evaluation\test_wrappers.py
```
and update the table + uncertain band above.
