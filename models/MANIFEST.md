# Model Weights Manifest — DeepProof AI

> **Rule:** Never commit model weight files to git. Only this manifest is tracked.
> All weights below were downloaded from their official upstream repositories and verified offline.

## 1. Community Forensics-384 (AI-Generated Image Detector)

| Field | Value |
|---|---|
| Weight filename | `model.safetensors` (`models/commfor-384/model.safetensors`) |
| Source URL (repo) | https://github.com/JeongsooP/Community-Forensics |
| Source URL (weights) | https://huggingface.co/OwensLab/commfor-model-384/resolve/main/model.safetensors |
| Architecture | ViT-Small (`vit_small_patch16_384.augreg_in21k_ft_in1k`, `input_size=384`, `patch_size=16`) |
| File size | 87,262,324 bytes (83.22 MB) |
| SHA-256 | `B89F36275F3BF5E2B040EEE36597A8F19DB051BFF9A473A9CF7B2466284FB387` |
| Licence | **MIT License** |

**Licence quoted from `JeongsooP/Community-Forensics/main/LICENSE`:**
> "MIT License
> Copyright (c) 2025 Jeongsoo Park
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:"

---

## 2. Self-Blended Images (SBI) — EfficientNet-B4 (Face Deepfake Detector)

| Field | Value |
|---|---|
| Weight filename | `FFc23.tar` (`models/sbi/FFc23.tar`) |
| Source URL (repo) | https://github.com/mapooon/SelfBlendedImages |
| Source URL (weights) | Google Drive link from official README (`FF-c23`): `https://drive.google.com/file/d/1X0-NYT8KPursLZZdxduRQju6E52hauV0/view?usp=sharing` |
| Architecture | `EfficientNet-B4` (`num_classes=2`, trained on FF++ c23 Self-Blended Images) |
| File size | 141,290,933 bytes (134.75 MB) |
| SHA-256 | `2B05C2BA36CCB9E9F4F9E1AAE9ACD443AE2E6400CE725F56104FDB175D3C3267` |
| Licence | **Academic / Non-Profit Organization Noncommercial Research Use Only** (must be disclosed in README and expo report) |

**Licence quoted from `mapooon/SelfBlendedImages/master/LICENSE`:**
> "SELF BLENDED IMAGES: SYNTHETIC TRAINING DATA FOR DEEPFAKE DETECTION
> SOFTWARE LICENSE AGREEMENT
> ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY
> ...
> This is a license agreement ("Agreement") between your academic institution or non-profit organization or self (called "Licensee" or "You" in this Agreement) and Yamasaki Lab (called "Licensor" in this Agreement)."

*(And from `mapooon/SelfBlendedImages/master/README.md`: "Our code and pretrained model are freely available for research purpose. For commercial use: A license agreement is required.")*

---

## 3. OpenCV Zoo YuNet (Face Detector for SBI crops)

| Field | Value |
|---|---|
| Weight filename | `face_detection_yunet_2023mar.onnx` (`models/face_detector/face_detection_yunet_2023mar.onnx`) |
| Source URL (repo) | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet |
| Source URL (weights) | https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx |
| Architecture | YuNet ONNX face detector (`cv2.FaceDetectorYN`, no MediaPipe/dlib needed on Windows) |
| File size | 232,589 bytes (227.14 KB) |
| SHA-256 | `8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4` |
| Licence | **MIT License** |

**Licence quoted from `opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE`:**
> "MIT License
> Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:"

---

## 4. Spectra-AASIST3 (Synthetic Speech Detector — `p3-audio`)

| Field | Value |
|---|---|
| Weight filename | `model.safetensors` (`models/spectra-aasist3/model.safetensors`) |
| Source repo | https://huggingface.co/lab260/Spectra-AASIST3 |
| Source URL (weights) | https://huggingface.co/lab260/Spectra-AASIST3/resolve/main/model.safetensors |
| Architecture | XLS-R 300M (`facebook/wav2vec2-xls-r-300m`) → MLP bridge → KAN-AASIST3 (~319M params, self-contained checkpoint) |
| File size | 1,276,330,956 bytes (1,217.20 MB) |
| SHA-256 | `327762CAAB3106ECEE5F26B821CCDC6AB1FE34906A3E7042F416C87927DF2088` |
| Licence | **CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0)** — verified from `lab260/Spectra-AASIST3/main/README.md` (`license: cc-by-nc-4.0`). **NOT Apache-2.0; non-commercial use only, must disclose in README/report.** |
| Offline config | `wav2vec2_config.json` (1,568 B) + `model.py` + `spectra_aasist3.py` saved locally for zero runtime downloads. |

---

## Verification Notes

- All 3 weight files are stored locally under `models/` and loaded from disk only (zero runtime downloads).
- Pretrained model weights are **excluded from git** via `.gitignore`.
- Re-verify integrity on the demo laptop with PowerShell:
  ```powershell
  Get-FileHash models/commfor-384/model.safetensors, models/sbi/FFc23.tar, models/face_detector/face_detection_yunet_2023mar.onnx -Algorithm SHA256
  ```
