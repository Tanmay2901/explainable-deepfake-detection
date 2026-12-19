"""Checks for Milestone 2: face crops and leak-free splits.

Run them all:        python -m pytest checks -v -k ex2
Run one exercise:    python -m pytest checks -v -k ex2_3

These checks don't need the real face-detector model: they use a pretend
detector (StubDetector below) that behaves like OpenCV's FaceDetectorYN.
"""

import numpy as np
import pytest

from helpers import your_function


class StubDetector:
    """Acts like cv2.FaceDetectorYN, but returns faces we chose in advance.

    Each face row is [x, y, w, h, 10 landmark numbers, score], like YuNet's.
    It also remembers the size and image it was given, so checks can see them.
    """

    def __init__(self, boxes):
        if boxes is None:
            self.faces = None
        else:
            self.faces = np.array([[*b, *([0.0] * 10), 0.95] for b in boxes], np.float32)
        self.input_size = None
        self.image_seen = None

    def setInputSize(self, size):
        self.input_size = tuple(size)

    def detect(self, image):
        self.image_seen = image.copy()
        return (0 if self.faces is None else len(self.faces)), self.faces


# --- Exercise 2.1: sample_times ---------------------------------------------

def test_ex2_1_four_samples_sit_in_the_middle_of_four_slices():
    sample_times = your_function("faces", "sample_times", "2.1")
    assert sample_times(4.0, 4) == pytest.approx([0.5, 1.5, 2.5, 3.5]), (
        "split 4 s into 4 equal slices and take the middle of each: 0.5, 1.5, 2.5, 3.5")


def test_ex2_1_default_is_16_evenly_spaced_times_inside_the_video():
    sample_times = your_function("faces", "sample_times", "2.1")
    times = sample_times(13.0)
    assert len(times) == 16, "the default number of samples should be 16"
    assert all(0 < t < 13.0 for t in times), "every time must be inside the video"
    gaps = np.diff(times)
    assert np.allclose(gaps, gaps[0]), "the times should be evenly spaced"


def test_ex2_1_rejects_an_empty_video():
    sample_times = your_function("faces", "sample_times", "2.1")
    with pytest.raises(ValueError):
        sample_times(0.0)


# --- Exercise 2.2: largest_face ---------------------------------------------

def test_ex2_2_picks_the_biggest_face():
    largest_face = your_function("faces", "largest_face", "2.2")
    detector = StubDetector([(10, 10, 20, 20), (50, 40, 60, 80), (5, 5, 30, 30)])
    box = largest_face(np.zeros((480, 640, 3), np.uint8), detector)
    assert box == (50, 40, 60, 80), f"expected the 60x80 face, got {box}"
    assert all(isinstance(v, int) for v in box), "return plain whole numbers (int)"


def test_ex2_2_no_face_gives_none():
    largest_face = your_function("faces", "largest_face", "2.2")
    assert largest_face(np.zeros((480, 640, 3), np.uint8), StubDetector(None)) is None


def test_ex2_2_tells_the_detector_width_then_height():
    largest_face = your_function("faces", "largest_face", "2.2")
    detector = StubDetector([(1, 1, 5, 5)])
    largest_face(np.zeros((480, 640, 3), np.uint8), detector)
    assert detector.input_size == (640, 480), (
        f"setInputSize got {detector.input_size}. frame.shape is (height, width, 3), "
        "but the detector wants (width, height)")


def test_ex2_2_gives_the_detector_bgr_colours():
    largest_face = your_function("faces", "largest_face", "2.2")
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[0, 0] = (255, 0, 0)  # pure red in RGB order
    detector = StubDetector([(1, 1, 5, 5)])
    largest_face(frame, detector)
    assert detector.image_seen is not None, "call detector.detect(...)"
    assert detector.image_seen[0, 0].tolist() == [0, 0, 255], (
        "OpenCV's detector expects BGR. Your frames are RGB, so convert before detect()")


# --- Exercise 2.3: square_box -----------------------------------------------

def test_ex2_3_grows_the_box_into_a_square_around_the_same_centre():
    square_box = your_function("faces", "square_box", "2.3")
    assert square_box((100, 100, 100, 100), 640, 480) == (85, 85, 130, 130), (
        "a 100x100 face times 1.3 is a 130x130 square, centred on (150, 150)")


def test_ex2_3_uses_the_longer_side():
    square_box = your_function("faces", "square_box", "2.3")
    x, y, w, h = square_box((200, 100, 60, 100), 640, 480)
    assert w == h == 130, f"faces are taller than wide; use the longer side: got {w}x{h}"
    assert (x + w / 2, y + h / 2) == pytest.approx((230, 150), abs=1)


@pytest.mark.parametrize("face, expected", [
    ((0, 0, 100, 100), (0, 0, 130, 130)),            # touching the top-left corner
    ((580, 100, 60, 60), (562, 91, 78, 78)),         # touching the right edge
    ((0, 0, 600, 470), (60, 0, 480, 480)),           # bigger than the frame allows
])
def test_ex2_3_stays_inside_the_frame(face, expected):
    square_box = your_function("faces", "square_box", "2.3")
    got = square_box(face, 640, 480)
    assert got == expected, f"for face {face} in a 640x480 frame: expected {expected}, got {got}"


def test_ex2_3_scale_can_be_changed():
    square_box = your_function("faces", "square_box", "2.3")
    assert square_box((100, 100, 100, 100), 640, 480, scale=1.0) == (100, 100, 100, 100)


# --- Exercise 2.4: crop_resize ----------------------------------------------

def _scene():
    image = np.zeros((100, 200, 3), np.uint8)
    image[20:60, 30:70] = (0, 255, 0)  # a green 40x40 square
    mask = np.zeros((100, 200), bool)
    mask[20:60, 30:70] = True
    return image, mask


def test_ex2_4_crops_the_box_and_resizes_it():
    crop_resize = your_function("faces", "crop_resize", "2.4")
    image, _ = _scene()
    crop = crop_resize(image, (30, 20, 40, 40), size=64)
    assert crop.shape == (64, 64, 3) and crop.dtype == np.uint8
    assert (crop == (0, 255, 0)).all(), (
        "the box (x=30, y=20, w=40, h=40) covers exactly the green square. Remember: "
        "rows come first, so the crop is image[y:y+h, x:x+w]")


def test_ex2_4_default_size_is_224():
    crop_resize = your_function("faces", "crop_resize", "2.4")
    image, _ = _scene()
    assert crop_resize(image, (0, 0, 100, 100)).shape == (224, 224, 3)


def test_ex2_4_masks_stay_true_false():
    crop_resize = your_function("faces", "crop_resize", "2.4")
    _, mask = _scene()
    small = crop_resize(mask, (10, 10, 80, 80), size=64)
    assert small.shape == (64, 64), "a mask crop has one value per pixel"
    assert small.dtype == bool, "a cropped mask must still be True/False (dtype bool)"
    assert small.any() and not small.all(), "this crop holds part of the mask, not all of it"


# --- Exercise 2.5: video_split ----------------------------------------------

SPLITS = {
    "train": [["183", "253"], ["071", "054"]],
    "val": [["720", "672"]],
    "test": [["953", "974"]],
}


@pytest.mark.parametrize("name, expected", [
    ("183", "train"), ("253", "train"), ("071", "train"),
    ("720", "val"), ("953", "test"),
])
def test_ex2_5_finds_the_split_of_an_original(name, expected):
    video_split = your_function("splits", "video_split", "2.5")
    assert video_split(name, SPLITS) == expected


def test_ex2_5_a_fake_goes_where_its_original_goes():
    video_split = your_function("splits", "video_split", "2.5")
    for fake in ["183_253", "253_183"]:
        assert video_split(fake, SPLITS) == video_split("183", SPLITS) == "train", (
            f"{fake} is built on top of video {fake[:3]}, so it must share its split")
    assert video_split("672_720", SPLITS) == "val"


def test_ex2_5_unknown_video_raises_an_error():
    video_split = your_function("splits", "video_split", "2.5")
    with pytest.raises(KeyError):
        video_split("999", SPLITS)
