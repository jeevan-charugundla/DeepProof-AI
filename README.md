# DeepProof AI
**Multimodal AI-Based Detection and Forensic Analysis of Manipulated Media**

DeepProof AI is a research-oriented prototype for assessing whether uploaded images, videos, and audio recordings contain indicators of AI generation or manipulation. It aims to provide explainable evidence, calibrated confidence, and provenance information when available.

> DeepProof is not a truth detector. A model prediction cannot prove that media is genuine or that a depicted event happened.

## Initial MVP
1. Image classification using a pretrained/fine-tuned detector.
2. Video frame extraction and frame-level analysis.
3. Evidence visualisation and a downloadable report.
4. Three outcome states: likely authentic, likely manipulated/synthetic, inconclusive.

Audio analysis, audio-video synchronisation, and C2PA verification are extensions after the core image/video pipeline works.

## Proposed stack
- Frontend: React + TypeScript
- Backend: Python + FastAPI
- ML: PyTorch
- Image/video: Pillow, OpenCV, FFmpeg
- Audio (later): librosa / torchaudio
- Database/auth/storage: Supabase
- Explainability: Grad-CAM or a suitable model-specific method

## First milestone
Build and evaluate one image detector on a leakage-resistant split. Do not begin with all three media types simultaneously.

This is a planning and research starter pack, not a completed detector or deployable application. No trained model weights or datasets are included.
