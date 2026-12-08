# Milestone 1: Line up the real clip, the fake clip and the edit mask

## Why this comes first

In milestone 5 you'll ask: *does the heatmap's hottest point fall inside the edited region?* That question only makes sense if the real frame, the fake frame and the mask frame all show the **same moment**. If the mask comes from a slightly different time, a correct heatmap gets scored as a miss, and the whole experiment quietly breaks.

Here's how much it matters on the practice clips. With everything lined up, **100%** of the changed pixels fall inside the mask. If the mask is taken from 2.4 s instead of 2.0 s, that drops to **60%**.

In this milestone you build the code that lines the three up, plus a number that warns you when they don't.

## What you'll build

| File | Functions | Exercise |
|---|---|---|
| `src/deepfake_xai/video.py` | `get_video_info`, `read_frame_at` | 1.1, 1.2 |
| `src/deepfake_xai/masks.py` | `mask_to_binary`, `changed_pixels`, `edit_overlap` | 1.3, 1.4, 1.5 |
| `scripts/m1_show_triplet.py` | the four-panel figure | 1.6 |

The finished figure shows four panels side by side, with the frame number and two percentages in the title:

**Real frame | Fake frame | Edit mask | Changed pixels with the mask outlined**

---

## The practice clips

```powershell
python checks/make_test_clips.py
```

This writes four small videos to `data/test_clips/`. Open `real.mp4` and `fake.mp4` in a video player and look at them:

- A cartoon face slides left and right.
- In `fake.mp4` the mouth has been replaced with a purple one. That replacement is the "manipulation".
- `mask.mp4` is white where the fake was edited and black everywhere else.
- Each frame shows its own number in the bottom-left corner. The black-and-white squares in the top-left encode the same number, so the checks can tell which frame your code returned.
- The square in the top-right corner is pure red. Keep that in mind.

FaceForensics++ uses the same idea at full scale: an original video, a manipulated version and a mask video, all the same length.

---

## Concept: a video is a stack of images

**An image is a 3-D array of numbers.** In NumPy, a colour image has the shape `(height, width, 3)`: rows, then columns, then three colour values. Each value is a whole number from 0 to 255, stored with the type `uint8` (an *unsigned 8-bit integer*). `img[10, 20]` is the pixel at row 10, column 20, and gives back three numbers.

**A video is many images shown quickly.** The frame rate (**fps**, frames per second) says how many. A 4-second clip at 25 fps has 100 frames, numbered 0 to 99.

**To turn a time into a frame number**, multiply by fps and round to the nearest frame: at 25 fps, 2.0 s is frame 50. Videos don't all share one frame rate (FaceForensics++ has 25, 30 and 29.97 fps clips), so always use **that video's own fps**.

**OpenCV stores colours as BGR, not RGB.** Nearly everything else, including matplotlib and PyTorch's pretrained models, expects RGB. Forget to convert and red shows up as blue.

Explore before you write anything. Paste this into a Python shell (type `python` in the terminal):

```python
import cv2
cap = cv2.VideoCapture("data/test_clips/real.mp4")
print(cap.isOpened(), cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT))
ok, frame = cap.read()            # reads the next frame
print(ok, frame.shape, frame.dtype)
print(frame[20, 236])             # one pixel inside the red square
cap.release()
```

The last line prints something close to `[0 0 255]`. Which of those three numbers is red? Now try `cv2.VideoCapture("nope.mp4")` with a file that doesn't exist. What does `isOpened()` say? Does it raise an error?

### Exercise 1.1: `get_video_info(path)`

In `src/deepfake_xai/video.py`, write a function that returns the basic facts about a video as a dictionary:

```python
{"fps": 25.0, "frame_count": 100, "width": 256, "height": 256, "duration": 4.0}
```

- `path` can be a string or a `pathlib.Path`.
- `duration` is in seconds, calculated from the other values.
- If the file doesn't exist, raise `FileNotFoundError`. As your exploration showed, OpenCV won't raise an error itself. It quietly hands back a capture that isn't open, with meaningless numbers (fps comes back as -1), so your code has to check.
- Release the capture when you're done with it.

Check it: `python -m pytest checks -v -k ex1_1`

<details><summary>Hint 1</summary>

`Path(path).exists()` tells you whether the file is there. OpenCV wants a plain string, so use `cv2.VideoCapture(str(path))`.

</details>
<details><summary>Hint 2</summary>

The properties you need are `cv2.CAP_PROP_FPS`, `cv2.CAP_PROP_FRAME_COUNT`, `cv2.CAP_PROP_FRAME_WIDTH` and `cv2.CAP_PROP_FRAME_HEIGHT`. `cap.get(...)` always returns a float, so use `int(...)` for the counts and sizes.

</details>
<details><summary>Hint 3</summary>

`try: ... finally: cap.release()` releases the capture even if something goes wrong in between.

</details>

### Exercise 1.2: `read_frame_at(path, seconds)`

In the same file, write a function that returns the frame shown at `seconds` as an RGB array with shape `(height, width, 3)` and dtype `uint8`.

- The frame number is the nearest frame: `seconds × fps`, rounded.
- If `seconds` is negative, or the frame number is past the last frame, raise `ValueError` with a message that says why.
- Reuse `get_video_info` from 1.1 rather than repeating that code.

There are two ways to reach a frame, and the checks accept both:

- **Jump:** call `cap.set(cv2.CAP_PROP_POS_FRAMES, index)`, then `cap.read()`. It's fast. With some compressed videos, OpenCV has been known to land on a nearby frame instead of the exact one.
- **Step:** call `cap.read()` repeatedly until you reach the frame. It's slow on long videos, but always exact.

Pick one, and write a comment saying why.

Check it: `python -m pytest checks -v -k ex1_2`. The checks decode the barcode, so a wrong answer tells you which frame you returned.

<details><summary>Hint 1</summary>

`ok, frame = cap.read()`: if `ok` is `False`, there was no frame to read.

</details>
<details><summary>Hint 2</summary>

`cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` converts the colour order.

</details>
<details><summary>Hint 3</summary>

`int(49.75)` is 49 and `round(49.75)` is 50. One of the checks depends on this difference.

</details>

Commit when 1.1 and 1.2 pass and I've reviewed them.

---

## Concept: masks, and measuring what changed

**Masks are compressed too.** A FaceForensics++ mask is itself a video, so it goes through the same lossy compression. "White" pixels come out as 250 instead of 255, "black" ones as 5 instead of 0, and the edges are grey smudges. To get a clean yes/no for every pixel, use a **threshold**: brighter than 128 means inside the mask.

**Comparisons give True/False arrays.** `arr > 128` returns an array of the same shape holding `True` and `False` values. `.sum()` counts the `True`s. `a & b` is `True` only where both are `True`.

**Subtracting images has a trap.** Predict the answer first, then run it:

```python
import numpy as np
a = np.array([10], dtype=np.uint8)
b = np.array([20], dtype=np.uint8)
print(a - b)
```

Was it what you expected? Work out why before you start exercise 1.4.

**Why a threshold for differences too?** The real and the fake video were compressed separately, so even pixels nobody edited can differ by a few values. A pixel only counts as *changed* if some colour channel differs by more than 30.

### Exercise 1.3: `mask_to_binary(mask_frame, threshold=128)`

In `src/deepfake_xai/masks.py`, write a function that returns a `bool` array with shape `(height, width)`, `True` where the mask is brighter than `threshold`.

- The input may be a grey image `(H, W)` or a colour image `(H, W, 3)`. For a colour image, average the three channels first.

Check it: `python -m pytest checks -v -k ex1_3`

<details><summary>Hint</summary>

`arr.ndim` tells you the number of dimensions. `arr.mean(axis=2)` averages across the colour channels.

</details>

### Exercise 1.4: `changed_pixels(real, fake, threshold=30)`

Write a function that returns a `bool` array with shape `(height, width)`, `True` where the two frames differ.

- If the two frames have different shapes, raise `ValueError`.
- A pixel counts as changed if the **largest** difference across its three colour channels is more than `threshold`.
- The result must be the same whichever frame is brighter.

Check it: `python -m pytest checks -v -k ex1_4`

<details><summary>Hint 1</summary>

Change the type to a larger, signed integer before subtracting: `.astype(np.int16)`.

</details>
<details><summary>Hint 2</summary>

Use `np.abs(...)` for the size of the difference, then `.max(axis=2)` to take the largest channel.

</details>

### Exercise 1.5: `edit_overlap(changed, mask)`

Write a function that returns two numbers in a dictionary, `{"inside": ..., "coverage": ...}`:

- **inside** = (pixels both changed *and* inside the mask) ÷ (all changed pixels). Of the pixels that changed, what share falls inside the mask? Close to 100% means the three frames line up.
- **coverage** = (pixels both changed *and* inside the mask) ÷ (all mask pixels). What share of the mask actually changed? FaceForensics++ masks are drawn a bit larger than the edit, so a lower number here is normal.
- If either count you divide by is zero, return `0.0` for that value instead of crashing.

Check it: `python -m pytest checks -v -k ex1_5`

The **inside** number previews milestone 5. There, the question becomes whether the heatmap's hottest point falls inside the mask.

Now run everything: `python -m pytest checks -v`. All **22** checks should pass. The last check runs your functions together on the practice clips.

---

## Exercise 1.6: the figure

Write `scripts/m1_show_triplet.py` so that this command works:

```powershell
python scripts/m1_show_triplet.py --real data/test_clips/real.mp4 --fake data/test_clips/fake.mp4 --mask data/test_clips/mask.mp4 --seconds 2 --out outputs/m1_practice.png
```

The script must:

1. Read the five options with `argparse`. Make `--seconds` default to 2.0.
2. Use your five functions to get the three frames, the clean mask, the changed pixels and the overlap numbers.
3. Draw one row of four panels: Real, Fake, Edit mask, and Changed pixels with the mask's outline drawn on top.
4. Put the time, the frame number, the "inside" % and the "coverage" % in the title.
5. Save the PNG, creating the `outputs` folder if it doesn't exist, and print the two numbers.

No automatic check covers this one. You check it by looking. You should see:

- **frame 50** in both the real and fake panels.
- A **red** square, not a blue one.
- The purple mouth in the fake panel only.
- **inside ≈ 100%** and **coverage ≈ 50%**.

<details><summary>Hint 1: matplotlib</summary>

`fig, axes = plt.subplots(1, 4, figsize=(16, 4))` creates four panels. Draw images with `axes[0].imshow(frame)` or `axes[2].imshow(mask, cmap="gray")`. `axes[i].axis("off")` hides the tick marks. Save with `fig.savefig(path)`.

</details>
<details><summary>Hint 2: the outline</summary>

`axes[3].contour(mask, levels=[0.5], colors="lime")` draws the boundary of a True/False mask.

</details>
<details><summary>Hint 3: the folder</summary>

`Path(out).parent.mkdir(parents=True, exist_ok=True)` creates the folder.

</details>

**Then break it on purpose.** Change the script for a moment so it reads the mask at `seconds + 0.4`. Run it, watch "inside" fall to about 60%, and look at how the outline slides off the mouth. That drop is the warning you'll rely on with real data. Change the script back afterwards.

---

## When FaceForensics++ arrives

Use the script they email you to download a few clips. Run it with `-h` first to see its options; it can download just a handful of videos. You need three things:

- original videos at `c23` (light compression, the usual choice)
- Deepfakes videos at `c23`
- Deepfakes masks

The files are laid out like this:

```
C:\deepfake-data\ffpp\original_sequences\youtube\c23\videos\000.mp4
C:\deepfake-data\ffpp\manipulated_sequences\Deepfakes\c23\videos\000_003.mp4
C:\deepfake-data\ffpp\manipulated_sequences\Deepfakes\masks\videos\000_003.mp4
```

In a name like `000_003`, the first number is the original video that was edited, and the second is the video the new face came from. So fake `000_003` pairs with original `000`.

Run your script on three real videos and write the numbers in a small table: video, inside %, coverage %. Don't expect 100% this time. Real fakes are blended into the face, and recompression changes pixels everywhere. If your code raises an error about different shapes, don't work around it; tell me, because real data surprising you is part of the lesson.

---

## Check questions

Answer these to me in your own words. There's no need to look anything up.

1. A clip runs at 29.97 fps. Which frame is at 2.0 s? Would `int()` and `round()` give the same answer?
2. What did `a - b` print in the uint8 example, and why?
3. On the practice clips, coverage stays around 50% even when everything lines up. Why?
4. On a real video, "inside" comes out at 60%. Name two possible causes.
5. Why must an original clip and all its fake versions go into the same split, training or testing, and never both? This is a preview of milestone 2.

## Done when

- [ ] All 22 checks pass.
- [ ] The practice figure looks right.
- [ ] I've reviewed your code and you've answered the check questions.
- [ ] Your work is committed.
- [ ] Later, once access arrives: the figure for one real FaceForensics++ video.

Then we move on to milestone 2: cropping faces and splitting the data without leaks.
