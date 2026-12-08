# Chạy training trên Google Colab

## Cần chuẩn bị ở máy local

1. Push branch `feat/yolo11-retail-training` lên GitHub.
2. Upload thư mục `dataset/processed/vietnamese_retail/` lên Google Drive tại:

```text
MyDrive/SMART_RETAIL_AI_DATA/vietnamese_retail/
```

Thư mục trên Drive phải có `train/`, `valid/`, `test/` và `data.yaml`.
Không upload raw dataset, `runs/` hay file `.pt` lên GitHub.

## Các cell chạy trong Colab

Chọn **Runtime > Change runtime type > T4 GPU**, rồi chạy từng cell.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!git clone -b feat/yolo11-retail-training https://github.com/phuquy020105-oss/SMART_RETAIL_AI.git
%cd SMART_RETAIL_AI
!pip install -r requirements.txt
!rsync -a /content/drive/MyDrive/SMART_RETAIL_AI_DATA/vietnamese_retail/ dataset/processed/vietnamese_retail/
!python training/train_yolo.py --experiment E0 --dry-run
```

Dry-run phải in đúng ba đường dẫn `train/images`, `valid/images`, `test/images` trước khi train.

```bash
!python training/train_yolo.py --experiment E0 --device 0
!python training/train_yolo.py --experiment E1 --device 0
!python training/train_yolo.py --experiment E2 --device 0
!python training/prepare_clahe_dataset.py
!python training/train_yolo.py --experiment E3 --device 0
```

Mỗi experiment tạo một `best.pt`: checkpoint ở epoch có kết quả validation tốt nhất. So sánh metric test của bốn checkpoint, sau đó chỉ evaluate và demo checkpoint thắng.

```bash
!python training/evaluate_yolo.py --weights runs/smart_retail/E1_yolo11s/weights/best.pt --device 0
!cp -r runs/smart_retail /content/drive/MyDrive/SMART_RETAIL_AI_RESULTS/
!cp -r reports/training /content/drive/MyDrive/SMART_RETAIL_AI_RESULTS/
```

Đổi đường dẫn `E1_yolo11s` ở hai lệnh cuối thành experiment thắng. Tải `best.pt` và các CSV/PNG từ Drive về máy local để chạy app và viết báo cáo.
