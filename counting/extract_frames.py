#!/usr/bin/env python3
"""Extract frames from video into YOLO-style dataset folders.

Usage:
  python3 counting/extract_frames.py --input kech.mp4 --out dataset --fps 1 --split 0.2

Creates: `dataset/images/train`, `dataset/images/val`, and corresponding `dataset/labels/*` folders.
"""
from pathlib import Path
import argparse
import random
import cv2


def parse_args():
    p = argparse.ArgumentParser(description="Extract frames and split into train/val folders")
    p.add_argument("--input", required=True, help="input video file")
    p.add_argument("--out", default="dataset", help="output dataset root")
    p.add_argument("--fps", type=float, default=1.0, help="frames per second to extract")
    p.add_argument("--split", type=float, default=0.2, help="val split fraction (0-1)")
    p.add_argument("--seed", type=int, default=42, help="random seed for split")
    return p.parse_args()


def main():
    args = parse_args()
    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(f"Input video not found: {inp}")

    out_root = Path(args.out)
    imgs_train = out_root / "images" / "train"
    imgs_val = out_root / "images" / "val"
    labels_train = out_root / "labels" / "train"
    labels_val = out_root / "labels" / "val"
    for d in (imgs_train, imgs_val, labels_train, labels_val):
        d.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {inp}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")
    step = max(1, int(round(video_fps / args.fps)))

    random.seed(args.seed)
    total = 0
    saved_train = 0
    saved_val = 0
    idx = 0
    out_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            # choose split
            if random.random() < args.split:
                dest = imgs_val
                saved_val += 1
            else:
                dest = imgs_train
                saved_train += 1
            fname = dest / f"{out_index:06d}.jpg"
            cv2.imwrite(str(fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            out_index += 1
            total += 1
        idx += 1

    cap.release()
    print(f"Extracted frames: total={total}, train={saved_train}, val={saved_val}")
    print(f"Train images dir: {imgs_train}")
    print(f"Val images dir:   {imgs_val}")


if __name__ == "__main__":
    main()
