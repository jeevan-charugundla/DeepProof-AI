# Dataset Comparison and Data Governance

| Dataset | Media | Main use |
|---|---|---|
| GenImage | Images | Real vs AI-generated image detection |
| FaceForensics++ | Video | Facial manipulation detection |
| Celeb-DF | Video | Deepfake video evaluation |
| DFDC | Video | Face manipulation detection |
| ASVspoof 2021 | Audio | Spoofed/synthetic speech detection |

## Data rules
- Read licences before downloading or redistributing.
- Do not place datasets or model weights in this repository.
- Keep train, validation, and test sets separate.
- Split by source identity/video and generator where applicable to reduce leakage.
- Record provenance and preprocessing.
- Use licensed or synthetic demo media.
- Test cross-generator, compression/resizing, and content diversity.

Never report a result without specifying dataset, split, threshold, and preprocessing.
