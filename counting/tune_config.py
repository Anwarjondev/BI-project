"""
Aniqlik va label barqarorligi uchun tayyor presetlar.

Muammolar:
  - conf=0.6 juda yuqori → ko'p mashina o'tsa ham 2–3 tasi ko'rinadi
  - iou=0.7 NMS bir-biriga yaqin boxlarni o'chiradi
  - yolov8n kichik → mototsikl → car xatosi
  - tracker det_thresh ≠ model conf → ID/label uziladi

Ishlatish:
  from counting.tune_config import apply_preset
  apply_preset(args, "crowded")   # yoki "balanced", "accurate"
"""
from pathlib import Path

from boxmot.utils import BOXMOT


def get_tracking_config_path(tracking_method: str, profile: str | None = None) -> Path:
    configs_dir = BOXMOT / "configs"
    if profile:
        custom = configs_dir / f"{tracking_method}_{profile}.yaml"
        if custom.exists():
            return custom
    return configs_dir / f"{tracking_method}.yaml"


PRESETS = {
    # Eski defaultga yaqin
    "default": {
        "yolo_model": Path("yolov8n.pt"),
        "conf": 0.6,
        "iou": 0.7,
        "imgsz": [640],
        "tracking_method": "ocsort",
        "tracking_profile": None,
    },
    # Ko'p mashina / label uzilishi (tavsiya)
    "crowded": {
        "yolo_model": Path("yolov8m.pt"),
        "conf": 0.25,
        "iou": 0.45,
        "imgsz": [960],
        "tracking_method": "bytetrack",
        "tracking_profile": "crowd",
        "max_det": 300,
    },
    # Aniqroq tur (mototsikl/car) — sekinroq
    "accurate": {
        "yolo_model": Path("yolov8m.pt"),
        "conf": 0.3,
        "iou": 0.5,
        "imgsz": [1280],
        "tracking_method": "bytetrack",
        "tracking_profile": "crowd",
        "max_det": 300,
    },
    # Tez test (kech.mp4)
    "fast": {
        "yolo_model": Path("yolov8n.pt"),
        "conf": 0.35,
        "iou": 0.5,
        "imgsz": [640],
        "tracking_method": "bytetrack",
        "tracking_profile": "crowd",
        "max_det": 200,
    },
}


def apply_preset(args, name: str = "crowded") -> None:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choose: {list(PRESETS)}")
    for key, value in PRESETS[name].items():
        setattr(args, key, value)
    print(f"[tune_config] preset={name} | model={args.yolo_model} conf={args.conf} "
          f"iou={args.iou} imgsz={args.imgsz} tracker={args.tracking_method}"
          f" profile={getattr(args, 'tracking_profile', None)}")
