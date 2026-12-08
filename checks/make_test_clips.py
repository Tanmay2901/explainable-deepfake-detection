"""Teacher file: makes tiny practice videos for checking your Milestone 1 code.

You don't need to edit this file. It writes clips that copy the
FaceForensics++ layout in miniature:

    real.mp4        a cartoon face that slides left and right (25 fps, 4 s)
    fake.mp4        the same clip, but the mouth has been changed
    mask.mp4        white where fake.mp4 was changed, black everywhere else
    real_30fps.mp4  the real clip again at 30 fps, to catch hard-coded fps

Every frame carries its own frame number twice:
  * as text in the bottom-left corner, so you can read it in your figure
  * as a row of 8 black/white squares in the top-left corner (a binary
    barcode), so the checks can tell exactly which frame your code returned

There is also a pure red square in the top-right corner. If it looks blue in
your figure, your code forgot that OpenCV stores colours as BGR, not RGB.

Run it:
    python checks/make_test_clips.py          # writes data/test_clips/
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

SIZE = 256  # width and height in pixels
BITS = 8  # barcode squares, enough for frame numbers 0..255
BLOCK = 12  # side of one barcode square in pixels
BARCODE_TOP, BARCODE_LEFT = 8, 8
RED_PATCH = (slice(8, 32), slice(SIZE - 32, SIZE - 8))  # (rows, columns)
FACE_Y = 140
MOUTH_DY = 38  # mouth sits this far below the face centre


def face_center_x(frame_index: int, fps: float) -> int:
    """The face slides 30 px left and right, one full swing every 2 seconds."""
    t = frame_index / fps
    return SIZE // 2 + int(round(30 * math.sin(2 * math.pi * t / 2.0)))


def _draw_real(frame_index: int, fps: float) -> np.ndarray:
    """One frame of the real clip, in OpenCV's BGR colour order."""
    gradient = np.linspace(70, 140, SIZE).astype(np.uint8)
    img = np.repeat(np.repeat(gradient[:, None, None], SIZE, axis=1), 3, axis=2)

    cx = face_center_x(frame_index, fps)
    cv2.ellipse(img, (cx, FACE_Y), (60, 78), 0, 0, 360, (150, 180, 225), -1)  # skin
    for dx in (-24, 24):
        cv2.circle(img, (cx + dx, FACE_Y - 22), 8, (60, 40, 30), -1)  # eyes
    cv2.ellipse(img, (cx, FACE_Y + MOUTH_DY), (22, 9), 0, 0, 360, (70, 60, 170), -1)

    img[RED_PATCH] = (0, 0, 255)  # pure red in BGR order
    for bit_position in range(BITS):
        bit = (frame_index >> (BITS - 1 - bit_position)) & 1
        left = BARCODE_LEFT + bit_position * BLOCK
        img[BARCODE_TOP:BARCODE_TOP + BLOCK, left:left + BLOCK] = 255 if bit else 0
    cv2.putText(img, f"frame {frame_index}", (8, SIZE - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _draw_fake(frame_index: int, fps: float) -> np.ndarray:
    """The real frame with a different, wider mouth painted over it."""
    img = _draw_real(frame_index, fps)
    cx = face_center_x(frame_index, fps)
    centre = (cx, FACE_Y + MOUTH_DY)
    cv2.ellipse(img, centre, (28, 14), 0, 0, 360, (150, 60, 120), -1)  # purple lips
    cv2.rectangle(img, (cx - 14, FACE_Y + MOUTH_DY - 4),
                  (cx + 14, FACE_Y + MOUTH_DY + 2), (235, 235, 235), -1)  # teeth
    return img


def _draw_mask(frame_index: int, fps: float) -> np.ndarray:
    """White region covering the edit. Like FF++ masks, it is a bit larger
    than the pixels that actually changed."""
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    cx = face_center_x(frame_index, fps)
    cv2.ellipse(img, (cx, FACE_Y + MOUTH_DY), (36, 22), 0, 0, 360, (255, 255, 255), -1)
    return img


def _write_video(path: Path, draw, fps: float, seconds: float) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE, SIZE))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not create {path}")
    for frame_index in range(int(round(fps * seconds))):
        writer.write(draw(frame_index, fps))
    writer.release()


def make_clips(out_dir: str | Path, seconds: float = 4.0) -> dict[str, Path]:
    """Write the four practice clips into out_dir and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "real": out_dir / "real.mp4",
        "fake": out_dir / "fake.mp4",
        "mask": out_dir / "mask.mp4",
        "real_30fps": out_dir / "real_30fps.mp4",
    }
    _write_video(paths["real"], _draw_real, 25, seconds)
    _write_video(paths["fake"], _draw_fake, 25, seconds)
    _write_video(paths["mask"], _draw_mask, 25, seconds)
    _write_video(paths["real_30fps"], _draw_real, 30, seconds)
    return paths


def decode_frame_index(frame: np.ndarray) -> int:
    """Read the barcode in the top-left corner back into a frame number.
    Works on RGB or BGR frames, because the squares are black or white."""
    index = 0
    for bit_position in range(BITS):
        left = BARCODE_LEFT + bit_position * BLOCK
        centre = frame[BARCODE_TOP + 3:BARCODE_TOP + BLOCK - 3, left + 3:left + BLOCK - 3]
        index = (index << 1) | int(centre.mean() > 127)
    return index


def main() -> None:
    default_out = Path(__file__).resolve().parents[1] / "data" / "test_clips"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=default_out)
    args = parser.parse_args()
    for name, path in make_clips(args.out).items():
        print(f"{name:11s} -> {path}")


if __name__ == "__main__":
    main()
