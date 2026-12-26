# Initial API Plan

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service health |
| POST | `/api/analyze/image` | Submit image analysis |
| POST | `/api/analyze/video` | Submit video analysis |
| POST | `/api/analyze/audio` | Submit audio analysis |
| GET | `/api/analysis/{analysis_id}` | Retrieve status/result |
| GET | `/api/analysis/history` | User analysis history |
| GET | `/api/report/{analysis_id}` | Generate/download report |

Long-running video/audio analysis should be asynchronous. Return an analysis ID and let the frontend poll status or use a task queue.

Validate file type, extension, MIME type, size, duration, and decoding. Never trust the filename or client-provided content type alone.
