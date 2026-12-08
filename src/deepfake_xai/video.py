from pathlib import Path

import cv2


def get_video_info(path):
    """Return basic information about a video file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No video at: {path}")

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "height": height,
        "width": width,
        "duration": frame_count / fps,
    }
