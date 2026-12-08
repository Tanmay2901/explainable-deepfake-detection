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

def read_frame_at(path, seconds):
    """Return the frame shown at 'seconds', as an RGB image."""

    info = get_video_info(path)
    index = round(seconds * info["fps"])

    if seconds < 0 or index >= info["frame_count"]:
        raise ValueError(
            f"{seconds}s is outside this {info['duration']:.1f}s video"
        )

    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise ValueError(f"Could not read frame {index}")

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)