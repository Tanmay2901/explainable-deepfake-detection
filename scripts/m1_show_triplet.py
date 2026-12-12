"""Milestone 1: show a real frame, its fake, the edit mask and the changed pixels.

Example (practice clips):
    python scripts/m1_show_triplet.py --real data/test_clips/real.mp4 --fake data/test_clips/fake.mp4 --mask data/test_clips/mask.mp4 --seconds 2 --out outputs/m1_practice.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt

from deepfake_xai.masks import changed_pixels, edit_overlap, mask_to_binary
from deepfake_xai.video import get_video_info, read_frame_at


def parse_args():
    parser = argparse.ArgumentParser(description="Line up real, fake and mask at one moment.")
    parser.add_argument("--real", required=True, help="original video")
    parser.add_argument("--fake", required=True, help="manipulated video")
    parser.add_argument("--mask", required=True, help="mask video for the fake")
    parser.add_argument("--seconds", type=float, default=2.0, help="moment to show")
    parser.add_argument("--out", default="outputs/m1_triplet.png", help="where to save the PNG")
    return parser.parse_args()


def main():
    args = parse_args()

    real = read_frame_at(args.real, args.seconds)
    fake = read_frame_at(args.fake, args.seconds)
    mask = mask_to_binary(read_frame_at(args.mask, args.seconds))
    changed = changed_pixels(real, fake)
    overlap = edit_overlap(changed, mask)
    frame_number = round(args.seconds * get_video_info(args.real)["fps"])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    panels = [
        (real, "Real"),
        (fake, "Fake"),
        (mask, "Edit mask"),
        (changed, "Changed pixels (green = mask edge)"),
    ]
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    axes[3].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)

    fig.suptitle(
        f"t = {args.seconds} s (frame {frame_number})   "
        f"inside mask: {overlap['inside']:.0%}   mask covered: {overlap['coverage']:.0%}"
    )
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"frame {frame_number}: inside {overlap['inside']:.1%}, "
          f"coverage {overlap['coverage']:.1%} -> {out}")


if __name__ == "__main__":
    main()
