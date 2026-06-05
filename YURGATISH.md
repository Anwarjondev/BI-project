# Loyihani ishga tushirish (Mac)

Transport hisoblash tizimi: YOLO aniqlash + tracking + chiziq bo‘yicha hisoblash.

---

## 1. Talablar

- macOS
- Python **3.11** (Homebrew: `brew install python@3.11`)
- Internet (birinchi marta model yuklanadi: `yolov8n.pt`, `yolov8m.pt`)

---

## 2. Loyiha papkasi

Loyiha iCloud Desktop’da bo‘lishi mumkin. Terminalda:

```bash
cd "/Users/zafaribragimov/Library/Mobile Documents/com~apple~CloudDocs/Desktop - Zafar’s MacBook Air/vehicle-counting-smart-sensor-v1"
```

**Muhim:** Yo‘ldagi apostrof to‘g‘ri bo‘lishi kerak (`Zafar’s`, `Zafar's` emas).  
Agar `cd` xato bersa — Cursor/Terminal allaqachon loyiha ichida bo‘lsa, `cd` shart emas.

---

## 3. Virtual muhit (birinchi marta)

Mavjud `vehicle_counter` ishlasa, to‘g‘ridan-to‘g‘ri Python ishlating:

```bash
vehicle_counter/bin/python --version
```

Agar muhit buzilgan bo‘lsa (eski Desktop yo‘li), qayta yarating:

```bash
python3.11 -m venv vehicle_counter
vehicle_counter/bin/pip install --upgrade pip setuptools wheel
vehicle_counter/bin/pip install -r requirements.txt
vehicle_counter/bin/pip install -e .
```

---

## 4. Tezkor tekshiruv (import)

```bash
PYTHONPATH=. vehicle_counter/bin/python -c "from counting.run_count import run; print('OK')"
```

---

## 5. Ishga tushirish usullari

### 5.1. Real vaqt — label bilan ko‘rish (tavsiya)

OpenCV oynasi ochiladi. To‘xtatish: **q** yoki **Esc**.

```bash
bash scripts/run_live.sh
```

Yoki:

```bash
PYTHONPATH=. vehicle_counter/bin/python counting/demo_live.py
```

**Standart sozlamalar** (`demo_live.py`):
- Video: `counting/car.mp4`
- Preset: `fast` (tezroq)
- Oq hisoblash chizig‘i: **yashirin** (`show_counting_line = False`)
- `vid_stride = 2` (har 2-kadr)

---

### 5.2. Video saqlash + terminalda hisob

Natija: `runs/count/car/car.mp4` va log.

```bash
PYTHONPATH=. vehicle_counter/bin/python counting/demo.py
```

---

### 5.3. Qisqa test video (`kech.mp4`)

`demo_live.py` yoki `demo.py` ichida:

```python
args.source = "kech.mp4"
args.vid_stride = 1
```

---

## 6. Presetlar (aniqlik / tezlik)

`counting/tune_config.py`:

| Preset | Model | Qachon ishlatish |
|--------|--------|------------------|
| `fast` | yolov8n, 640 | Live ko‘rish, tez test |
| `crowded` | yolov8m, 960 | Ko‘p mashina bir vaqtda |
| `accurate` | yolov8m, 1280 | Eng aniq, sekin |

`demo_live.py` boshida:

```python
from counting.tune_config import apply_preset
apply_preset(args, "crowded")   # yoki "fast", "accurate"
```

---

## 7. Muhim sozlamalar (`counting/count.py` yoki demo fayllarda)

```python
args.source = "counting/car.mp4"      # video yo‘li
args.conf = 0.25                       # past = ko‘proq detektsiya
args.iou = 0.45                        # past = zich oqimda kamroq yo‘qoladi
args.show_counting_line = False        # oq chiziqni yashirish
args.show = True                       # real vaqt oyna
args.save = True                       # video saqlash
args.vid_stride = 2                    # 2 = 2× tezroq, 1 = har kadr
args.filter_small_trucks = True        # musor quti → truck filtri
args.truck_min_area_ratio = 0.02
args.classes = [1, 2, 3, 5, 7]       # bicycle, car, motorcycle, bus, truck
```

### Hisoblash chizig‘ini ko‘rsatish / siljitish

```python
args.show_counting_line = True
args.line_point11 = (0.45, 0.0)   # chiziq bosh (foiz 0–1)
args.line_point12 = (0.55, 1.0)   # chiziq oxiri
args.line_vicinity = 1.5          # chiziq yaqinligi
```

---

## 8. O‘z modelingizni o‘rgatish (mototsikl ≠ car)

1. Videodan kadrlar + label (YOLO format): `dataset/images/train`, `labels/train`
2. `data/vehicles.yaml` da `path:` ni to‘g‘rilang
3. Ishga tushiring:

```bash
PYTHONPATH=. vehicle_counter/bin/python counting/train_vehicle.py
```

4. Ishlatish:

```python
args.yolo_model = Path("runs/train/vehicles/weights/best.pt")
```

---

## 9. Tez-tez xatolar

| Xato | Yechim |
|------|--------|
| `cd: no such file or directory` | Yuqoridagi to‘liq iCloud yo‘lini ishlating yoki `bash scripts/run_live.sh` |
| `No module named 'counting'` | `PYTHONPATH=.` qo‘shing |
| `configs/bytetrack.yaml` topilmadi | `tune_config.py` yangilangan bo‘lishi kerak (`boxmot/configs/`) |
| `ModuleNotFoundError: torch` | `vehicle_counter/bin/python` ishlating, tizim `python` emas |
| Juda sekin | `apply_preset(args, "fast")`, `args.vid_stride = 2` |
| Musr quti = truck | `filter_small_trucks = True` yoki `args.classes = [1,2,3,5]` |

---

## 10. Fayl tuzilmasi (qisqa)

```
vehicle-counting-smart-sensor-v1/
├── counting/
│   ├── demo.py          # saqlash + hisob
│   ├── demo_live.py     # real vaqt oyna
│   ├── tune_config.py   # presetlar
│   ├── train_vehicle.py # fine-tuning
│   └── car.mp4          # asosiy video
├── scripts/run_live.sh
├── vehicle_counter/     # virtual muhit
├── runs/count/          # natija videolar
└── YURGATISH.md         # bu qo‘llanma
```

---

## 11. Bir qatorlik buyruqlar

```bash
# Loyihaga kirish (yo‘lni o‘zingiznikiga almashtiring)
cd "/Users/zafaribragimov/Library/Mobile Documents/com~apple~CloudDocs/Desktop - Zafar’s MacBook Air/vehicle-counting-smart-sensor-v1"

# Live ko‘rish
bash scripts/run_live.sh

# Video saqlash
PYTHONPATH=. vehicle_counter/bin/python counting/demo.py
```

---

*Batafsil inglizcha hujjat: [README.md](README.md)*
