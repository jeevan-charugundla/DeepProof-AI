# Experiment Results Log

| Run | Dataset/split | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False-positive rate | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| EXP-001 | TBD | EfficientNet-B0 | | | | | | | |
| EXP-002 | TBD | Xception | | | | | | | |
| EXP-003 | TBD | ViT-B/16 | | | | | | | |

Report confusion matrix, calibration, per-generator results, robustness after compression/resizing, inference time, and hardware.

Three-way outcomes:
- Likely authentic: evidence below validated manipulation threshold and within operating range.
- Likely manipulated/synthetic: evidence exceeds validated threshold.
- Inconclusive: low confidence, conflicting models, unsupported input, or out-of-distribution indicators.

Select thresholds using validation data, never the final test set.
