"""DeepProof AI detector modules (Person 3).

Public interface delivered to Person 2:
- predict_image(image_path: str) -> dict
- predict_face(image_path: str) -> dict
- image_detector.warmup() / face_detector.warmup()
"""

from .face_detector import predict_face
from .image_detector import predict_image

__all__ = ["predict_image", "predict_face"]
