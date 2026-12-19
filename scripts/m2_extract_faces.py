import argparse
import csv
import json
from pathlib import Path

import cv2

from deepfake_xai.splits import video_split
from deepfake_xai.faces import crop_resize, largest_face, sample_times, square_box
from deepfake_xai.masks import mask_to_binary
from deepfake_xai.video import get_video_info, read_frame_at

DATA = Path("C:/deepfake-data")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract face crops from FF++ videos")
    parser.add_argument("--frames", type=int, default=16,
                        help="crops per video")
    parser.add_argument("--out", type=Path, default=DATA / "crops")
    return parser.parse_args()


def list_videos(ffpp):
    """ (videos path, label, method, mask path or None) for every sample video. """
    videos = []
    for path in sorted((ffpp / "original_sequences" / "youtube" / "c23" / "videos").glob("*.mp4")):
        videos.append((path, "real", "original", None))
    for path in sorted((ffpp / "manipulated_sequences" / "Deepfakes" / "c23" / "videos").glob("*.mp4")):
        mask = ffpp / "manipulated_sequences" / \
            "Deepfakes" / "masks" / "videos" / path.name
        videos.append((path, "fake", "Deepfakes", mask))
    return videos


def main():
    args = parse_args()
    splits = {s: json.loads((DATA / "splits" / f"{s}.json").read_text())
              for s in ["train", "val", "test"]}
    detector = cv2.FaceDetectorYN.create(
        str(DATA / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.85)

    rows, no_faces = [], 0
    for path, label, method, mask_path in list_videos(DATA / "ffpp"):
        split = video_split(path.stem, splits)
        info = get_video_info(path)
        folder = args.out / method / path.stem
        folder.mkdir(parents=True, exist_ok=True)

        for i, seconds in enumerate(sample_times(info["duration"], args.frames)):
            frame = read_frame_at(path, seconds)
            face = largest_face(frame, detector)
            if face is None:
                no_faces += 1
                continue
            box = square_box(face, info["width"], info["height"])

            crop_file = folder / f"{i:02d}.png"
            crop = crop_resize(frame, box)
            cv2.imwrite(str(crop_file), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            mask_file = ""
            if mask_path is not None:
                mask = crop_resize(mask_to_binary(
                    read_frame_at(mask_path, seconds)), box)
                mask_file = folder / f"{i:02d}_mask.png"
                cv2.imwrite(str(mask_file), mask.astype("uint8") * 255)

            rows.append({"crop": crop_file, "mask": mask_file, "label": label, "method": method,
                         "split": split, "video": path.stem, "seconds": round(seconds, 3)})
        print(f"{path.stem:8s} {label:4s} {split}")

    with open(args.out / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} crops saved, {no_faces} frames without faces -> {args.out / 'index.csv'}")


if __name__ == "__main__":
    main()
