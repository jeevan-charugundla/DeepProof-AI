# Model Weights Manifest — DeepProof AI

> **Rule:** Never commit model weight files to git. Only this manifest is tracked.
> All weights below were downloaded from their official upstream repositories and verified offline.

## 1. Community Forensics-384 (AI-Generated Image Detector)

| Field | Value |
|---|---|
| Local path | `models/commfor-384/model.safetensors` |
| Source repo | https://github.com/JeongsooP/Community-Forensics |
| Weights URL | https://huggingface.co/OwensLab/commfor-model-384/resolve/main/model.safetensors |
| Architecture | ViT-Small (`vit_small_patch16_384.augreg_in21k_ft_in1k`, `input_size=384`, `patch_size=16`) |
| Licence | **MIT License** — verified from `JeongsooP/Community-Forensics/main/LICENSE` (Copyright (c) 2025 Jeongsoo Park) |
| File size | 87,262,324 bytes (83.22 MB) |
| SHA-256 | `B89F36275F3BF5E2B040EEE36597A8F19DB051BFF9A473A9CF7B2466284FB387` |
| Supporting files | `config.json` (116 B), `README.md` (605 B), `preprocessor_config.json`, `UPSTREAM_LICENSE.txt` |

---

## 2. Self-Blended Images (SBI) — EfficientNet-B4 (Face Deepfake Detector)

| Field | Value |
|---|---|
| Local path | `models/sbi/FFc23.tar` |
| Source repo | https://github.com/mapooon/SelfBlendedImages |
| Weights URL | Google Drive link from official README (`FF-c23`): `https://drive.google.com/file/d/1X0-NYT8KPursLZZdxduRQju6E52hauV0/view?usp=sharing` |
| Architecture | `EfficientNet-B4` (`num_classes=2`, trained on FF++ c23 Self-Blended Images) |
| Licence | **Academic / Non-Profit Organization Noncommercial Research Use Only** (Yamasaki Lab, The University of Tokyo) — verified from `mapooon/SelfBlendedImages/master/LICENSE`. **MUST be disclosed in project README and expo report; separate agreement required for commercial use.** |
| File size | 141,290,933 bytes (134.75 MB) |
| SHA-256 | `2B05C2BA36CCB9E9F4F9E1AAE9ACD443AE2E6400CE725F56104FDB175D3C3267` |
| Notes | `FFc23.tar` chosen over `FFraw.tar` because c23 compression generalizes better to compressed images (e.g. WhatsApp/JPEG). |

---

## 3. OpenCV Zoo YuNet (Face Detector for SBI crops)

| Field | Value |
|---|---|
| Local path | `models/face_detector/face_detection_yunet_2023mar.onnx` |
| Source repo | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet |
| Weights URL | https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx |
| Architecture | YuNet ONNX face detector (built into OpenCV `cv2.FaceDetectorYN`, no MediaPipe/dlib needed on Windows) |
| Licence | **MIT License** — verified from `opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE` (Copyright (c) 2020 Shiqi Yu) |
| File size | 232,589 bytes (227.14 KB) |
| SHA-256 | `8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4` |

---

## Verification Notes

- All 3 model files are stored locally under `models/` and loaded from local disk only — zero runtime downloads.
- Pretrained model weights are **excluded from git** via `.gitignore`.
- Re-verify integrity on the demo laptop with PowerShell:
  ```powershell
  Get-FileHash models/commfor-384/model.safetensors, models/sbi/FFc23.tar, models/face_detector/face_detection_yunet_2023mar.onnx -Algorithm SHA256
  ```
