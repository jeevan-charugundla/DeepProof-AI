# Candidate Model Comparison

## Image candidates
| Candidate | Role | Considerations |
|---|---|---|
| EfficientNet-B0 | Lightweight CNN baseline | Practical starting point |
| Xception | Deepfake/image-forensics baseline | Common in facial manipulation research |
| ResNet50 | Reference CNN | Useful comparison |
| ViT-B/16 | Transformer baseline | May need more compute and careful fine-tuning |

## Video
Start with frame-level image detection and transparent frame aggregation. Add a temporal model only after the baseline is measured. VideoMAE is one candidate direction.

## Audio
Investigate AASIST and RawNet2. Verify checkpoint licences, input format, and evaluation protocol.

## Lip-sync
Investigate SyncNet-style audio-visual correspondence. Synchronisation mismatch is supporting evidence, not proof.

Choose based on cross-generator performance, false-positive rate, compression robustness, inference cost, licence, and explanation quality.
