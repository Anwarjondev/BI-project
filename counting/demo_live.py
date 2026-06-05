"""
Real vaqt: label + ko'p transport aniqlash (crowded preset).
To'xtatish: q yoki Esc.

Ishga tushirish (loyiha ichida bo'lsangiz cd shart emas):
  bash scripts/run_live.sh
"""
import platform
import time

import cv2

from counting.count import args
from counting.run_count_exp import run
from counting.tune_config import apply_preset
from ultralytics.engine.predictor import BasePredictor

apply_preset(args, "fast")

args.source = "counting/car.mp4"
args.name = "live"
args.project = "runs/count"
args.show = True
args.show_labels = True
args.show_conf = True
args.save = False
args.save_db = True
args.db_path = "runs/count/live/vehicle_counts.db"
args.verbose = False
args.vid_stride = 2
args.filter_small_trucks = True
args.truck_min_area_ratio = 0.02
args.truck_min_conf = 0.5

args.counting_approach = "tracking_with_line_vicinity"
args.line_point11 = (0.0, 0.25)
args.line_point12 = (1.0, 0.75)
args.line_vicinity = 1.5
args.use_mask = False
args.show_counting_line = False

def show_live(self, p):
    im0 = self.plotted_img
    if platform.system() == "Linux" and p not in self.windows:
        self.windows.append(p)
        cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
    cv2.imshow(str(p), im0)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        cv2.destroyAllWindows()
        raise SystemExit("To'xtatildi (q yoki Esc)")


BasePredictor.show = show_live

if __name__ == "__main__":
    print(f"Oyna: {args.source} | model={args.yolo_model} | conf={args.conf} | tracker={args.tracking_method}")
    ti = time.time()
    counter_yolo, profilers = run(args)
    tf = time.time()
    cv2.destroyAllWindows()
    print(f"Vaqt: {tf - ti:.1f}s | Transport: {counter_yolo.counter}")
