import cv2
import numpy as np


def sample_times(duration, n=16):
    """
    n evenly spaced times: the middle of n equal slices of the video.
    """
    if duration <= 0:
        raise ValueError("Video has no length")
    step = duration/n
    return [(i+0.5)*step for i in range(n)]


def largest_face(frame, detector):
    """
    Box(x, y, w, h) of the largest face in the frame.
    """
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if faces is None:
        return None
    best = max(faces, key=lambda f: f[2]*f[3])  # largest area

    return tuple(int(round(v)) for v in best[:4])  # convert to int


def square_box(box, frame_w, frame_h, scale=1.3):
    """
    A square aroundd the face, scal time its longer side, kept inside the frame.
    """
    x, y, w, h = box
    cx, cy = x + w/2, y + h/2
    side = int(round(max(w, h) * scale))
    side = min(side, frame_w, frame_h)

    left = int(round(max(0, cx - side/2)))
    top = int(round(max(0, cy - side/2)))
    left = min(left, frame_w - side)
    top = min(top, frame_h - side)
    return (left, top, side, side)


def crop_resize(image, box, size=224):
    """
    Cut box out of image and resze to size x size. Works for frames and masks.
    """
    x, y, w, h = box
    crop = image[y:y+h, x:x+w]
    if crop.dtype == bool:
        small = cv2.resize(crop.astype(np.uint8), (size, size),
                           interpolation=cv2.INTER_NEAREST)
        return small.astype(bool)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
