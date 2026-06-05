#!/usr/bin/env python3
"""
O'z videongizda tur aniqligini oshirish (mototsikl ≠ car) uchun YOLO fine-tuning.

1) Videodan kadrlar va label (LabelImg / CVAT / Roboflow):
   dataset/
     images/train/, images/val/
     labels/train/, labels/val/

2) data/vehicles.yaml ni to'ldiring (class nomlari).

3) Ishga tushiring:
   PYTHONPATH=. python counting/train_vehicle.py

Natija: runs/train/vehicles/weights/best.pt
Keyin: args.yolo_model = Path("runs/train/vehicles/weights/best.pt")
"""
from pathlib import Path
import argparse
import yaml
import sys

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "vehicles.yaml"


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_dataset(root: Path, data_cfg: dict):
    ds_path = Path(data_cfg.get("path", "dataset"))
    train_images = ds_path / data_cfg.get("train", "images/train")
    val_images = ds_path / data_cfg.get("val", "images/val")
    if not train_images.exists():
        raise FileNotFoundError(f"Train images folder not found: {train_images}")
    if not val_images.exists():
        print(f"Warning: Val images folder not found: {val_images}")


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune YOLO on vehicle dataset")
    p.add_argument("--data", default=str(DATA_YAML), help="path to data YAML")
    p.add_argument("--model", default="yolov8m.pt", help="base YOLO model or .pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--project", default=str(ROOT / "runs" / "train"))
    p.add_argument("--name", default="vehicles")
    p.add_argument("--classes", nargs="*", type=int, help="optional class indices to train (overrides YAML)")
    return p.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Data YAML not found: {data_path}")

    data_cfg = load_yaml(data_path)
    # Validate dataset layout (best-effort)
    try:
        validate_dataset(Path(data_cfg.get("path", "dataset")), data_cfg)
    except FileNotFoundError as e:
        print("Dataset validation error:", e)
        print("Proceeding anyway — ensure your dataset is correctly organized.")

    # Determine classes to train
    classes = None
    if args.classes is not None and len(args.classes) > 0:
        classes = args.classes
    else:
        names = data_cfg.get("names") or {}
        try:
            classes = sorted([int(k) for k in names.keys()]) if isinstance(names, dict) else None
        except Exception:
            classes = None

    model = YOLO(args.model)
    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=1.0,
        mixup=0.1,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )
    if classes is not None:
        train_kwargs["classes"] = classes

    print("Starting training with args:")
    print(train_kwargs)
    model.train(**train_kwargs)

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print("Finished. Best weights (if produced):", best)


if __name__ == "__main__":
    main()
