# SMART_RETAIL_AI — Preprocessing code đã gộp

Bộ 16 script cũ được sắp xếp lại thành 6 script theo 6 giai đoạn. Nội dung từng script gốc được bọc trong các hàm riêng để tránh đụng tên biến/hàm; thuật toán và các thông số xử lý gốc được giữ nguyên.

## Cấu trúc

```text
preprocessing/
├── 01_dataset_audit.py
├── 02_build_clean_dataset.py
├── 03_split_and_validate_dataset.py
├── 04_image_preprocessing_experiments.py
├── 05_augmentation_experiments.py
└── 06_dataset_documentation.py
```

## Thứ tự chạy

Chạy từ thư mục gốc `SMART_RETAIL_AI`:

```bash
python preprocessing/01_dataset_audit.py
python preprocessing/02_build_clean_dataset.py
python preprocessing/03_split_and_validate_dataset.py
python preprocessing/04_image_preprocessing_experiments.py
python preprocessing/05_augmentation_experiments.py
python preprocessing/06_dataset_documentation.py
```

## Các bảo vệ khi chạy

- `02_build_clean_dataset.py` luôn kiểm tra và xuất lại bảng quyết định KEEP/QUARANTINE. Nếu `dataset/processed/vietnamese_retail` đã có dữ liệu, script tự bỏ qua bước tạo mới để tránh ghi đè.
- `03_split_and_validate_dataset.py` vẫn chạy validation và diagnostic. Nếu `dataset/processed/vietnamese_retail_stratified` đã có dữ liệu, script tự bỏ qua bước chia lại và chạy validation trên Dataset hiện tại.
- Các thí nghiệm image enhancement, augmentation, resize/normalize chỉ tạo minh chứng trong `reports/`; không thay đổi Dataset huấn luyện chính.
- Không có script nào trong gói này tự chạy YOLO training.

## Lưu ý về gộp

Đây là gộp theo nhóm công việc, không phải viết lại hoặc tối ưu lại mọi thuật toán. Các hàm trợ giúp của từng script cũ được đặt trong hàm chạy riêng để giữ nguyên phạm vi biến cục bộ và thứ tự xử lý. Vì vậy số file giảm từ 16 xuống 6, còn nội dung thí nghiệm/kiểm định vẫn được bảo toàn.

Các kết quả đã có trong `reports/` không bị xóa bởi việc cài đặt bộ code này. Khi chạy lại các bước thực nghiệm, một số file báo cáo/ảnh cùng tên trong `reports/` có thể được tạo lại.

## Ánh xạ từ 16 file cũ sang 6 file mới

| File mới | Các file cũ được gộp |
|---|---|
| `01_dataset_audit.py` | `01_data_exploration.py`, `02_data_cleaning.py`, `03_duplicate_annotation_comparison.py` |
| `02_build_clean_dataset.py` | `04_create_cleaning_decisions.py`, `05_build_clean_dataset.py` |
| `03_split_and_validate_dataset.py` | `06_validate_clean_dataset.py`, `07_split_diagnostic.py`, `08_stratified_split.py`, `09_validate_stratified_dataset.py` |
| `04_image_preprocessing_experiments.py` | `10_image_preprocessing_experiments.py`, `10_image_preprocessing_experiments_60.py`, `15_resize_normalize_demo.py` |
| `05_augmentation_experiments.py` | `11_data_augmentation_experiment.py`, `12_validate_augmentation.py` |
| `06_dataset_documentation.py` | `13_dataset_information.py`, `14_create_dataset_visual_evidence.py` |
