# Milestone 2: Face crops and leak-free splits

## Why this comes next

A detector learns from the **face**, not from the news studio behind it. In milestone 1 you saw that the original videos range from 656×480 to 1920×1080 pixels, with the face taking up a small part of each frame. A neural network needs every input to be the **same size**, and it learns best when the input is mostly face.

So in this milestone you turn each video into **16 face crops of 224×224 pixels**, plus the matching mask crop for each fake. You'll also record which **split** each video belongs to (train, validation or test), using the official FaceForensics++ split so that no video leaks between them.

At the end you'll have a folder of crops and an `index.csv` listing every crop. That's exactly what milestone 3's training code will read.

## What you'll build

| File | Functions | Exercise |
|---|---|---|
| `src/deepfake_xai/faces.py` | `sample_times`, `largest_face`, `square_box`, `crop_resize` | 2.1–2.4 |
| `src/deepfake_xai/splits.py` | `video_split` | 2.5 |
| `scripts/m2_extract_faces.py` | turns every sample video into face crops and an index | 2.6 |

Run all the checks for this milestone with `python -m pytest checks -v -k ex2`. They start as **23 failed**.

---

## Setup: download the face detector and the official split

Run these in the terminal, one at a time.

**1. Make two folders** next to your videos:

```powershell
New-Item -ItemType Directory C:\deepfake-data\models, C:\deepfake-data\splits
```

**2. Download the face detector.** **YuNet** is a small model (230 KB) that OpenCV can run directly, and it's fast enough for your laptop:

```powershell
Invoke-WebRequest https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile C:\deepfake-data\models\face_detection_yunet_2023mar.onnx
```

`Invoke-WebRequest` is PowerShell's way of downloading a file from a web address. `-OutFile` says where to save it.

**3. Download the official split**, three small lists of video pairs:

```powershell
foreach ($s in "train", "val", "test") { Invoke-WebRequest "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/$s.json" -OutFile "C:\deepfake-data\splits\$s.json" }
```

This is a **loop** in PowerShell. It runs the download three times, once for each name, with `$s` standing for the current name.

Open `C:\deepfake-data\splits\val.json` in VS Code and look at it. It's a list of pairs like `["720", "672"]`. Each pair is two original videos whose faces were swapped with each other. The whole pair, and every fake made from it, belongs to one split. There are 360 pairs in train, 70 in validation and 70 in test.

---

## Concept: what a face detector gives you

Try it in the Python shell first (`python`):

```python
import cv2
from deepfake_xai.video import read_frame_at
frame = read_frame_at("C:/deepfake-data/ffpp/original_sequences/youtube/c23/videos/183.mp4", 5.0)
frame.shape
detector = cv2.FaceDetectorYN.create("C:/deepfake-data/models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.8)
detector.setInputSize((frame.shape[1], frame.shape[0]))
n, faces = detector.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
faces.shape
faces[0][:4]
faces[0][-1]
```

You may see a yellow `WARN ... Targets are not supported` line. It's harmless and you can ignore it.

What you're looking at:

- **`faces`** has one row per face found. Each row holds **15 numbers**: `x, y, w, h` (the box: left edge, top edge, width, height), then 10 numbers for 5 landmarks (eyes, nose tip, mouth corners), then the **confidence score** at the end.
- **`faces[0][:4]`** is the face box. For this frame it's roughly `[593, 94, 248, 332]`: a face 248 pixels wide and 332 tall, starting 593 pixels from the left.
- **`faces[0][-1]`** is the score, about `0.94`. The `0.8` you passed to `create` means "ignore anything below 80% confidence".
- **If no face is found, `faces` is `None`,** not an empty list. Your code has to check for that.

Two traps, and the checks test both:

1. **`setInputSize` wants `(width, height)`.** But `frame.shape` gives `(height, width, 3)`. That's why the code above uses `shape[1]` first.
2. **The detector expects BGR** like the rest of OpenCV. Your frames are RGB because `read_frame_at` converted them, so convert back before calling `detect`.

---

### Exercise 2.1: `sample_times(duration, n=16)`

You can't use every frame. A 17-second video has 510, and neighbouring frames are nearly identical. Take **16 frames spread evenly** across the video.

The idea: cut the video into 16 equal slices and take the **middle** of each. For a 4-second video with 4 samples, the slices are 0–1, 1–2, 2–3 and 3–4 s, so the times are **0.5, 1.5, 2.5 and 3.5**. Using the middle means you never ask for the very first or very last instant, which can be a black frame or past the end.

Create `src/deepfake_xai/faces.py`:

```python
import cv2
import numpy as np


def sample_times(duration, n=16):
    """n evenly spaced times: the middle of n equal slices of the video."""
    if duration <= 0:
        raise ___("Video has no length")
    step = duration / ___
    return [(i + ___) * step for i in range(n)]
```

The last line is a **list comprehension**: it builds a list by running the expression once for each `i` in `0, 1, ..., n-1`.

Check it: `python -m pytest checks -v -k ex2_1` (3 checks).

<details><summary>Answers</summary>

`ValueError`, `n`, `0.5`

</details>

### Exercise 2.2: `largest_face(frame, detector)`

Return the box `(x, y, w, h)` of the **biggest** face as whole numbers, or `None` if there's no face. The biggest face is almost always the person the video is about. Smaller ones are people in the background or faces on a TV screen behind them.

Add to `faces.py`:

```python
def largest_face(frame, detector):
    """Box (x, y, w, h) of the biggest face in an RGB frame, or None."""
    height, width = frame.shape[:2]
    detector.setInputSize((___, ___))
    _, faces = detector.detect(cv2.cvtColor(frame, cv2.___))
    if faces is ___:
        return None
    best = max(faces, key=lambda f: f[2] * f[___])
    return tuple(int(round(v)) for v in best[:4])
```

- `frame.shape[:2]` takes the first two numbers of the shape: height and width.
- `max(faces, key=...)` picks the row with the biggest value of the `key`. Here the key is **width × height**, the face's area. `lambda f: ...` is a tiny unnamed function: "given a row `f`, return its area".
- The last line turns the four box numbers from decimals into whole numbers.

Check it: `python -m pytest checks -v -k ex2_2` (4 checks). They use a **pretend detector** that remembers what it was given, so they can tell if you swapped width and height or forgot the colour conversion.

<details><summary>Answers</summary>

`width, height` · `COLOR_RGB2BGR` · `None` · `3` (row positions 0–3 are x, y, w, h, so `f[2]` is width and `f[3]` is height)

</details>

### Exercise 2.3: `square_box(box, frame_w, frame_h, scale=1.3)`

The detector's box is tight around the face and usually taller than it is wide. Two adjustments make it better for a crop:

- **Make it bigger, ×1.3.** Deepfake blending often leaves artifacts at the **edges** of the face: the jaw, the hairline, the colour seam on the cheeks. A tight box would cut those off.
- **Make it square,** using the longer side. Squeezing a tall box into a 224×224 square would stretch the face.

Keep the **same centre**. Then push the square back inside the frame if it hangs over an edge, and shrink it if it's bigger than the frame allows.

Worked example: face `(100, 100, 100, 100)` in a 640×480 frame. The centre is `(150, 150)`, the side is `100 × 1.3 = 130`, so the left edge is `150 − 65 = 85`. The result is `(85, 85, 130, 130)`.

```python
def square_box(box, frame_w, frame_h, scale=1.3):
    """A square around the face, scale times its longer side, kept inside the frame."""
    x, y, w, h = box
    centre_x = x + w / 2
    centre_y = y + ___ / 2
    side = int(round(max(w, h) * ___))
    side = min(side, frame_w, frame_h)            # can't be bigger than the frame

    left = int(round(centre_x - side / 2))
    top = int(round(centre_y - side / 2))
    left = min(max(left, 0), frame_w - ___)       # not past the left or right edge
    top = min(max(top, 0), frame_h - side)        # not past the top or bottom edge
    return (left, top, side, side)
```

The `min(max(value, low), high)` pattern **clamps** a number between a lowest and a highest allowed value. You'll see it everywhere in image code.

Check it: `python -m pytest checks -v -k ex2_3` (6 checks).

<details><summary>Answers</summary>

`h`, `scale`, `side`

</details>

### Exercise 2.4: `crop_resize(image, box, size=224)`

Cut the box out of the image and resize it to `size × size`. It must work for **frames** (colour, `uint8`) and for **masks** (True/False, `bool`).

```python
def crop_resize(image, box, size=224):
    """Cut box out of image and resize it to size x size. Works for frames and masks."""
    x, y, w, h = box
    crop = image[___:___ + h, x:x + ___]
    if crop.dtype == bool:
        small = cv2.resize(crop.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        return small.astype(___)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
```

Three things to understand:

1. **Rows come first.** An image is indexed `image[row, column]`, which is `image[y, x]`, the opposite order to `(x, y)` boxes. Mixing them up is the most common image-cropping bug.
2. **`cv2.resize` can't handle `bool`,** so the mask is turned into 0/1 numbers, resized, then turned back into True/False.
3. **Two ways to resize.**
   - `INTER_AREA` averages neighbouring pixels. That's good for photos.
   - `INTER_NEAREST` copies the nearest pixel. That's needed for masks, because averaging would create in-between values at the edges, and a pixel is either edited or not.

Check it: `python -m pytest checks -v -k ex2_4` (3 checks).

<details><summary>Answers</summary>

`y`, `y`, `w`, `bool`

</details>

---

## Concept: data leakage

In milestone 1's check questions you met the idea: fake `183_253` is built on top of original `183`, with the same studio, captions, body and lighting. If `183` were in training and `183_253` in testing, the model could recognise the scene instead of learning what fake faces look like. Its test score would look excellent and mean nothing. That's **data leakage**: test information sneaking into training.

The official split prevents it by assigning whole **pairs**. `["183", "253"]` is in train, so originals `183` and `253` and fakes `183_253` and `253_183` all go to train, every time.

### Exercise 2.5: `video_split(name, splits)`

Given a video name (an original like `"183"`, or a fake like `"183_253"`) and the loaded split lists, return `"train"`, `"val"` or `"test"`.

For a fake, use the **first** number: that's the original video it was built on. Create `src/deepfake_xai/splits.py`:

```python
def video_split(name, splits):
    """Which split ('train', 'val' or 'test') a video belongs to."""
    target = name.split("___")[0]
    for split, pairs in splits.___():
        for pair in pairs:
            if target in ___:
                return split
    raise KeyError(f"{name} is not in any split")
```

- `"183_253".split("_")` gives `["183", "253"]`, and `[0]` takes the first.
- `splits.items()` loops over a dictionary's keys and values together. Here that's each split name and its list of pairs.
- Video names are **text** with leading zeros, like `"071"`. Don't turn them into numbers, or `"071"` becomes `71` and stops matching.

Check it: `python -m pytest checks -v -k ex2_5` (7 checks).

<details><summary>Answers</summary>

`_`, `items`, `pair`

</details>

Now `python -m pytest checks -v -k ex2` should show **23 passed**.

---

## Exercise 2.6: the extraction script

`scripts/m2_extract_faces.py` puts everything together. For every sample video (10 real and 10 fake) it:

1. finds the video's split
2. picks 16 times
3. reads each frame, finds the face, makes the square box
4. saves a 224×224 face crop, and for fakes the matching mask crop
5. records each crop in a row of `index.csv`

```python
"""Milestone 2: turn every sample video into 16 face crops and an index.csv."""

import argparse
import csv
import json
from pathlib import Path

import cv2

from deepfake_xai.faces import crop_resize, largest_face, sample_times, square_box
from deepfake_xai.masks import mask_to_binary
from deepfake_xai.splits import video_split
from deepfake_xai.video import get_video_info, read_frame_at

DATA = Path("C:/deepfake-data")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract face crops from FF++ videos.")
    parser.add_argument("--frames", type=int, default=16, help="crops per video")
    parser.add_argument("--out", type=Path, default=DATA / "crops")
    return parser.parse_args()


def list_videos(ffpp):
    """(video path, label, method, mask path or None) for every sample video."""
    videos = []
    for path in sorted((ffpp / "original_sequences/youtube/c23/videos").glob("*.mp4")):
        videos.append((path, "real", "original", None))
    for path in sorted((ffpp / "manipulated_sequences/Deepfakes/c23/videos").glob("*.mp4")):
        mask = ffpp / "manipulated_sequences/Deepfakes/masks/videos" / path.name
        videos.append((path, "fake", "Deepfakes", mask))
    return videos


def main():
    args = parse_args()
    splits = {s: json.loads((DATA / "splits" / f"{s}.json").read_text()) for s in ["train", "val", "test"]}
    detector = cv2.FaceDetectorYN.create(str(DATA / "models/face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8)

    rows, no_face = [], 0
    for path, label, method, mask_path in list_videos(DATA / "ffpp"):
        split = video_split(path.___, splits)
        info = get_video_info(path)
        folder = args.out / method / path.stem
        folder.mkdir(parents=True, exist_ok=True)

        for i, seconds in enumerate(sample_times(info["duration"], args.___)):
            frame = read_frame_at(path, seconds)
            face = largest_face(frame, ___)
            if face is None:
                no_face += 1          # "Unable to assess": no usable face at this moment
                continue
            box = square_box(face, info["width"], info["___"])

            crop_file = folder / f"{i:02d}.png"
            crop = crop_resize(frame, box)
            cv2.imwrite(str(crop_file), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            mask_file = ""
            if mask_path is not None:
                mask = crop_resize(mask_to_binary(read_frame_at(mask_path, seconds)), ___)
                mask_file = folder / f"{i:02d}_mask.png"
                cv2.imwrite(str(mask_file), mask.astype("uint8") * 255)

            rows.append({"crop": crop_file, "mask": mask_file, "video": path.stem, "label": label,
                         "method": method, "split": split, "seconds": round(seconds, 3)})
        print(f"{path.stem:8s} {label:4s} {split}")

    with open(args.out / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} crops saved, {no_face} frames with no face -> {args.out / 'index.csv'}")


if __name__ == "__main__":
    main()
```

New pieces:

- **`path.stem`** is the file name without `.mp4`, so `183_253.mp4` becomes `183_253`.
- **`enumerate(...)`** gives you a counter `i` alongside each item, which is used to number the files `00.png` to `15.png`. `f"{i:02d}"` pads the number to two digits.
- **`cv2.imwrite` expects BGR,** hence the conversion before saving. Masks are saved as black (0) and white (255) images.
- **The mask is cropped with the same `box`** as the fake frame, so crop and mask stay lined up. Milestone 1's lesson again.
- **`csv.DictWriter`** writes a list of dictionaries as a spreadsheet-like file, one row per crop.
- **`no_face`** counts frames where no face was found. The demo app in milestone 7 will show these as *"Unable to assess"* instead of guessing.

Run it:

```powershell
python scripts/m2_extract_faces.py
```

**Expect it to take about 6 minutes.** It prints one line per video and ends with:

```
320 crops saved, 0 frames with no face -> C:\deepfake-data\crops\index.csv
```

The speed comes from `read_frame_at`, which reopens and seeks the video for every frame. Seeking in compressed video is slow. You'll fix this before milestone 3, when there are many more videos.

<details><summary>Answers</summary>

`stem`, `frames`, `detector`, `height`, `box`

</details>

### Look at your results

1. Open `C:\deepfake-data\crops\Deepfakes\183_253\` in File Explorer. You'll see sixteen 224×224 face crops, each next to its `_mask` file.
2. Open `C:\deepfake-data\crops\index.csv` in VS Code. Every row says which crop, which video, real or fake, and which split.
3. Count: 20 videos × 16 crops = **320 rows**. 12 videos are in **train** and 8 in **val** (each pair brings 2 originals and 2 fakes). There are **none in test**, because the first 10 sample videos happen to come from train and val pairs. You'll download test videos before milestone 3.

---

## Check questions

Answer these to me in your own words:

1. Why take the **middle** of each slice in `sample_times` rather than its start?
2. Why make the crop box **1.3× bigger** than the face, instead of using the detector's tight box?
3. Why must masks be resized with `INTER_NEAREST` and not `INTER_AREA`?
4. Fake `585_599` is in **val**. Without looking it up, which split are originals `585` and `599` in, and why must that be true?

## Done when

- [ ] All 23 milestone 2 checks pass (`-k ex2`), and the milestone 1 checks still pass.
- [ ] `index.csv` has 320 rows and you've looked at some crops and masks.
- [ ] You've answered the check questions.
- [ ] Your work is committed and pushed. The crops stay in `C:\deepfake-data`, never in git.

Next is milestone 3: your first neural network, a pretrained ResNet-18 that learns to tell real face crops from fake ones.
