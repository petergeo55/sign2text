"""Hand landmark detection (MediaPipe Tasks) + feature normalisation shared by all scripts."""
from pathlib import Path
import urllib.request

import numpy as np

ROOT = Path(__file__).parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
N_FEATURES = 21 * 3


def normalize(landmarks: np.ndarray) -> np.ndarray:
    """(21, 3) landmarks -> 63 features, independent of hand position, size and left/right."""
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    pts -= pts[0]                                  # wrist at origin
    scale = np.linalg.norm(pts[9]) or 1.0          # wrist -> middle-finger base
    pts /= scale
    return pts.reshape(-1)


def mirror(landmarks: np.ndarray) -> np.ndarray:
    """Flip x so a left hand looks like a right hand."""
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    pts[:, 0] = 1.0 - pts[:, 0]
    return pts


class HandDetector:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not MODEL_PATH.exists():
            MODEL_PATH.parent.mkdir(exist_ok=True)
            print("Downloading hand landmark model (~8 MB)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        self._mp = mp
        self._det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6))

    def detect(self, frame_bgr):
        """Return (21, 3) landmarks of one hand, mirrored to a right hand, or None."""
        rgb = frame_bgr[:, :, ::-1].copy()
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks:
            return None
        pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
        if res.handedness[0][0].category_name == "Left":
            pts = mirror(pts)
        return pts


def draw(frame, pts):
    """Draw landmark dots on the frame (pts in normalised image coords)."""
    import cv2
    h, w = frame.shape[:2]
    for x, y, _ in pts:
        cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)


if __name__ == "__main__":  # self-check of the feature maths
    rng = np.random.default_rng(0)
    hand = rng.random((21, 3)).astype(np.float32)
    f = normalize(hand)
    assert f.shape == (N_FEATURES,) and np.allclose(f[:3], 0)
    moved = hand * 2.0 + 0.3                      # same pose, bigger and shifted
    assert np.allclose(normalize(moved), f, atol=1e-5)
    assert np.allclose(mirror(mirror(hand)), hand)
    print("hands.py self-check OK")
