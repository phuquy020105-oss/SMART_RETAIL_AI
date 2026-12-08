# YOLO training

| File | Ý nghĩa |
|---|---|
| `train_yolo.py` | Train E0–E3, mỗi lần tự lưu `best.pt` theo validation tốt nhất. |
| `prepare_clahe_dataset.py` | Tạo bản dataset CLAHE cho E3; label không thay đổi. |
| `evaluate_yolo.py` | Chấm `best.pt` trên test và sinh mAP/precision/recall/confusion matrix. |
| `robustness.py` | Chấm model trong ảnh tối, sáng, mờ, nhiễu và giảm độ phân giải. |
| `COLAB.md` | Các cell copy sang Google Colab. |

| Experiment | Ý nghĩa |
|---|---|
| E0 | YOLO11n baseline nhẹ. |
| E1 | YOLO11s model chính, không augmentation. |
| E2 | YOLO11s + augmentation để đo hiệu quả cải tiến. |
| E3 | YOLO11s + CLAHE để so sánh preprocessing. |

Run the dataset readiness check before training:

```bash
python training/train_yolo.py --dry-run
```

Build E3 before its training run:

```bash
python training/prepare_clahe_dataset.py
```

Run the selected main experiment on a Colab CUDA GPU:

```bash
python training/train_yolo.py --device 0 --name E1_yolo11s_no_augmentation
```

The baseline and improvement experiments are:

```bash
python training/train_yolo.py --experiment E0 --device 0
python training/train_yolo.py --experiment E1 --device 0
python training/train_yolo.py --experiment E2 --device 0
python training/train_yolo.py --experiment E3 --device 0
```

Each run writes artifacts under `runs/smart_retail/<experiment>/`, including
`weights/best.pt`. Do not commit `runs/` or `.pt` files.

Xem [COLAB.md](COLAB.md) để train trên GPU Colab và đưa `best.pt` về local chạy demo.

Evaluate a winner only after training is complete:

```bash
python training/evaluate_yolo.py --weights runs/smart_retail/E1_yolo11s/weights/best.pt --device 0
```

Robustness test (repeat for `dark`, `bright`, `blur`, `noise`, `resize`):

```bash
python training/robustness.py --weights runs/smart_retail/E1_yolo11s/weights/best.pt --condition blur --device 0
```
