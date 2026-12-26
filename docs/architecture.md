# Proposed Architecture

```text
React + TypeScript
        |
FastAPI API / job orchestration
        |
Secure upload validation and temporary storage
        |
   +----+----------+
   |       |       |
 Image   Video   Audio
   |       |       |
 Model  Frame     Model
        sampling
          |
   Temporal analysis
   +-------+-------+
           |
    Evidence aggregation
       /          \
 C2PA checks   Calibration
       \          /
     Forensic report
           |
      React results
```

## Implementation order
1. Image upload and inference.
2. Model evaluation and explanation.
3. Video frame extraction and frame-level inference.
4. Report generation.
5. Audio model integration.
6. Audio-video synchronisation.
7. C2PA verification and evidence fusion.
