#!/usr/bin/env python3
"""Create simple YOLO-format dummy labels for all images.

This writes one label per image with a single bbox occupying the full image
and a configurable class index. Useful for quick smoke-training when
annotations are not yet available.

Usage:
  python3 counting/create_dummy_labels.py --class 1
"""
from pathlib import Path
import argparse
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description="Create dummy YOLO labels for images")
    p.add_argument("--dataset", default="dataset", help="dataset root (default: dataset)")
    p.add_argument("--class", dest="cls", type=int, default=1, help="class index to use in labels")
    return p.parse_args()


def make_label_for_image(img_path: Path, label_path: Path, cls: int):
    # YOLO format: <class> <x_center> <y_center> <width> <height> (normalized)
    # Full-image bbox => center 0.5,0.5 width=1.0 height=1.0
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with label_path.open("w", encoding="utf-8") as f:
        f.write(f"{cls} 0.5 0.5 1.0 1.0\n")


def process_folder(images_folder: Path, labels_folder: Path, cls: int):
    images = sorted([p for p in images_folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    for img in images:
        label = labels_folder / (img.stem + ".txt")
        make_label_for_image(img, label, cls)
    return len(images)


def main():
    args = parse_args()
    root = Path(args.dataset)
    imgs_train = root / "images" / "train"
    imgs_val = root / "images" / "val"
    labels_train = root / "labels" / "train"
    labels_val = root / "labels" / "val"

    n_train = process_folder(imgs_train, labels_train, args.cls) if imgs_train.exists() else 0
    n_val = process_folder(imgs_val, labels_val, args.cls) if imgs_val.exists() else 0

    print(f"Created dummy labels for train={n_train} val={n_val} using class={args.cls}")


if __name__ == "__main__":
    main()
