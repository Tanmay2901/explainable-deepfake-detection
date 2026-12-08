"""Checks for Milestone 1: data alignment.

Run them all:        python -m pytest checks -v
Run one exercise:    python -m pytest checks -v -k ex1_2

A failing check is normal until you've written that exercise. Read the
message: it says what was expected and what your code returned.
"""

from pathlib import Path

import numpy as np
import pytest

from helpers import your_function
from make_test_clips import RED_PATCH, decode_frame_index


# --- Exercise 1.1: get_video_info -------------------------------------------

def test_ex1_1_reads_the_basic_facts(clips):
    get_video_info = your_function("video", "get_video_info", "1.1")
    info = get_video_info(clips["real"])
    assert isinstance(info, dict), "return a dict, e.g. {'fps': 25.0, ...}"
    expected_keys = {"fps", "frame_count", "width", "height", "duration"}
    assert expected_keys <= set(info), f"missing keys: {expected_keys - set(info)}"
    assert info["fps"] == pytest.approx(25, abs=0.01)
    assert info["frame_count"] == 100, "4 seconds at 25 fps is 100 frames"
    assert (info["width"], info["height"]) == (256, 256)
    assert info["duration"] == pytest.approx(4.0, abs=0.05), "duration = frame_count / fps"


def test_ex1_1_works_with_a_different_fps_and_a_text_path(clips):
    get_video_info = your_function("video", "get_video_info", "1.1")
    info = get_video_info(str(clips["real_30fps"]))  # a plain string this time
    assert info["fps"] == pytest.approx(30, abs=0.01)
    assert info["frame_count"] == 120
    assert info["duration"] == pytest.approx(4.0, abs=0.05)


def test_ex1_1_missing_file_raises_an_error(tmp_path):
    get_video_info = your_function("video", "get_video_info", "1.1")
    with pytest.raises(OSError):  # FileNotFoundError is a kind of OSError
        get_video_info(tmp_path / "no_such_video.mp4")


# --- Exercise 1.2: read_frame_at --------------------------------------------

def test_ex1_2_returns_an_rgb_image(clips):
    read_frame_at = your_function("video", "read_frame_at", "1.2")
    frame = read_frame_at(clips["real"], 0.0)
    assert isinstance(frame, np.ndarray), "return the frame as a NumPy array"
    assert frame.shape == (256, 256, 3), "shape should be (height, width, 3)"
    assert frame.dtype == np.uint8
    red, _, blue = frame[RED_PATCH].reshape(-1, 3).mean(axis=0)
    assert red > 200 and blue < 60, (
        f"the red square came out as R={red:.0f}, B={blue:.0f}. OpenCV gives BGR; "
        "convert the frame to RGB before returning it")


@pytest.mark.parametrize("seconds, expected_frame", [
    (0.0, 0),
    (2.0, 50),
    (1.99, 50),  # 1.99 * 25 = 49.75, and the nearest frame is 50
    (3.96, 99),  # the very last frame
])
def test_ex1_2_picks_the_right_frame(clips, seconds, expected_frame):
    read_frame_at = your_function("video", "read_frame_at", "1.2")
    got = decode_frame_index(read_frame_at(clips["real"], seconds))
    assert got == expected_frame, (
        f"at {seconds} s of a 25 fps clip you returned frame {got}, "
        f"expected frame {expected_frame}")


def test_ex1_2_uses_each_videos_own_fps(clips):
    read_frame_at = your_function("video", "read_frame_at", "1.2")
    got = decode_frame_index(read_frame_at(clips["real_30fps"], 2.0))
    assert got == 60, f"2 s into a 30 fps clip is frame 60, you returned frame {got}"


@pytest.mark.parametrize("seconds", [-0.5, 4.0, 10.0])
def test_ex1_2_rejects_times_outside_the_video(clips, seconds):
    read_frame_at = your_function("video", "read_frame_at", "1.2")
    with pytest.raises(ValueError):
        read_frame_at(clips["real"], seconds)


# --- Exercise 1.3: mask_to_binary -------------------------------------------

COMPRESSED_MASK = np.array([[0, 5, 120],
                            [135, 250, 255]], dtype=np.uint8)


def test_ex1_3_cleans_up_compression_noise():
    mask_to_binary = your_function("masks", "mask_to_binary", "1.3")
    result = mask_to_binary(COMPRESSED_MASK)
    assert isinstance(result, np.ndarray) and result.dtype == bool, \
        "return a NumPy array of True/False values (dtype bool)"
    assert result.tolist() == [[False, False, False], [True, True, True]]


def test_ex1_3_accepts_a_colour_frame():
    mask_to_binary = your_function("masks", "mask_to_binary", "1.3")
    colour = np.stack([COMPRESSED_MASK] * 3, axis=-1)  # shape (2, 3, 3)
    result = mask_to_binary(colour)
    assert result.shape == (2, 3), "a mask has one value per pixel: (height, width)"
    assert result.tolist() == [[False, False, False], [True, True, True]]


def test_ex1_3_threshold_can_be_changed():
    mask_to_binary = your_function("masks", "mask_to_binary", "1.3")
    result = mask_to_binary(COMPRESSED_MASK, threshold=50)
    assert result.tolist() == [[False, False, True], [True, True, True]]


# --- Exercise 1.4: changed_pixels -------------------------------------------

def _colour(grey_rows):
    return np.stack([np.array(grey_rows, dtype=np.uint8)] * 3, axis=-1)


def test_ex1_4_small_differences_are_ignored_in_both_directions():
    changed_pixels = your_function("masks", "changed_pixels", "1.4")
    real = _colour([[10, 0], [200, 50]])
    fake = _colour([[20, 200], [0, 50]])
    result = changed_pixels(real, fake)
    assert isinstance(result, np.ndarray) and result.dtype == bool
    assert result.shape == (2, 2)
    assert result.tolist() == [[False, True], [True, False]], (
        "10 vs 20 should NOT count as changed. If it did, check what uint8 "
        "subtraction does when the answer is negative")
    assert changed_pixels(fake, real).tolist() == [[False, True], [True, False]]


def test_ex1_4_a_change_in_one_colour_channel_counts():
    changed_pixels = your_function("masks", "changed_pixels", "1.4")
    real = np.zeros((1, 1, 3), np.uint8)
    fake = np.array([[[0, 0, 100]]], np.uint8)  # only blue changed
    assert changed_pixels(real, fake).tolist() == [[True]]


def test_ex1_4_threshold_can_be_changed():
    changed_pixels = your_function("masks", "changed_pixels", "1.4")
    real, fake = _colour([[0]]), _colour([[40]])
    assert changed_pixels(real, fake, threshold=30).tolist() == [[True]]
    assert changed_pixels(real, fake, threshold=50).tolist() == [[False]]


def test_ex1_4_different_sizes_raise_an_error():
    changed_pixels = your_function("masks", "changed_pixels", "1.4")
    with pytest.raises(ValueError):
        changed_pixels(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 5, 3), np.uint8))


# --- Exercise 1.5: edit_overlap ---------------------------------------------

def test_ex1_5_counts_inside_and_coverage():
    edit_overlap = your_function("masks", "edit_overlap", "1.5")
    mask = np.zeros((3, 4), bool)
    mask[:, :2] = True  # 6 mask pixels in the left half
    changed = np.zeros((3, 4), bool)
    changed[0, 0] = changed[1, 0] = changed[2, 1] = True  # 3 inside the mask
    changed[0, 3] = True  # 1 outside
    result = edit_overlap(changed, mask)
    assert result["inside"] == pytest.approx(0.75), "3 of the 4 changed pixels are inside"
    assert result["coverage"] == pytest.approx(0.5), "3 of the 6 mask pixels changed"


def test_ex1_5_empty_inputs_give_zero_not_a_crash():
    edit_overlap = your_function("masks", "edit_overlap", "1.5")
    nothing = np.zeros((2, 2), bool)
    everything = np.ones((2, 2), bool)
    assert edit_overlap(nothing, everything) == {"inside": 0.0, "coverage": 0.0}
    assert edit_overlap(everything, nothing) == {"inside": 0.0, "coverage": 0.0}


# --- Everything together on the practice clips ------------------------------

def test_m1_real_fake_and_mask_line_up(clips):
    read_frame_at = your_function("video", "read_frame_at", "1.2")
    mask_to_binary = your_function("masks", "mask_to_binary", "1.3")
    changed_pixels = your_function("masks", "changed_pixels", "1.4")
    edit_overlap = your_function("masks", "edit_overlap", "1.5")

    real = read_frame_at(clips["real"], 2.0)
    fake = read_frame_at(clips["fake"], 2.0)
    mask = mask_to_binary(read_frame_at(clips["mask"], 2.0))
    assert decode_frame_index(real) == decode_frame_index(fake) == 50

    result = edit_overlap(changed_pixels(real, fake), mask)
    assert result["inside"] > 0.9, (
        f"only {result['inside']:.0%} of changed pixels fall inside the mask")
    assert result["coverage"] > 0.3, (
        f"only {result['coverage']:.0%} of the mask changed")
