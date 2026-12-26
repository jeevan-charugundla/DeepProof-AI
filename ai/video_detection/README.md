# Video Detection Work Area

1. Validate video file and duration.
2. Extract frames at a documented sampling rate using FFmpeg.
3. Detect and crop faces only where appropriate.
4. Run the selected image detector on sampled frames.
5. Aggregate frame evidence transparently.
6. Display timestamps and representative frames.
7. Evaluate video-level false positives and false negatives.

Frame-level detection is not equivalent to full video understanding.
