# SMART_RETAIL_AI

Project xây dựng hệ thống nhận diện sản phẩm bán lẻ Việt Nam bằng Computer Vision và YOLO.

## 1. Dataset

Tên: Vietnamese Productions Classification

Nguồn: Roboflow Universe
Workspace: reail
Project: vietnamese-productions-classification-1awwr
Version: 1
License ghi trong metadata nguồn: CC BY 4.0

Dataset: https://universe.roboflow.com/reail/vietnamese-productions-classification-1awwr/dataset/1

Do dung lượng lớn, ảnh và nhãn Dataset không được lưu trực tiếp trong GitHub repository.

Sau khi tải Dataset, đặt tại:

    dataset/raw/vietnamese_productions/

Cấu trúc yêu cầu:

    vietnamese_productions/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/

## 2. Dataset sau xử lý

Dataset cuối cùng:

    dataset/processed/vietnamese_retail_stratified/

| Split | Images | Bounding boxes |
|---|---:|---:|
| Train | 2,390 | 2,408 |
| Validation | 598 | 627 |
| Test | 330 | 2,749 |
| Total | 3,318 | 5,784 |

Số class được khai báo: 154.

Kết quả kiểm định:
- Không còn ảnh trùng theo SHA-256.
- Không còn annotation lỗi theo các kiểm tra định dạng và tọa độ.
- Test được giữ nguyên sau quá trình chia lại Train/Validation.

Lưu ý:
- Class `poca` chỉ xuất hiện trong Test.
- Test có mật độ bounding box cao hơn đáng kể so với Train và Validation.
- Cần xem xét các đặc điểm này khi đánh giá mô hình.

## 3. Cài đặt môi trường

Khuyến nghị Python 3.10.

Tạo môi trường:

    python -m venv .venv

Kích hoạt trên macOS/Linux:

    source .venv/bin/activate

Cài thư viện:

    pip install -r requirements.txt

## 4. Chạy preprocessing

Chạy từ thư mục gốc dự án:

    python preprocessing/01_dataset_audit.py
    python preprocessing/02_build_clean_dataset.py
    python preprocessing/03_split_and_validate_dataset.py
    python preprocessing/04_image_preprocessing_experiments.py
    python preprocessing/05_augmentation_experiments.py
    python preprocessing/06_dataset_documentation.py

Các script sử dụng đường dẫn tương đối theo cấu trúc dự án.

Nếu Dataset Processed đã tồn tại, các bước tạo mới hoặc chia tập sẽ được bỏ qua để tránh ghi đè dữ liệu hiện có.

## 5. Kết quả và báo cáo

- `reports/preprocessing/tables/`: bảng CSV và JSON thống kê.
- `reports/preprocessing/`: báo cáo thực nghiệm.
- `reports/dataset_visual_evidence/`: hình ảnh minh chứng Dataset.
- `docs/`: tài liệu nguồn dữ liệu.

## 6. Cấu trúc chính

    SMART_RETAIL_AI/
    ├── app.py
    ├── dataset/
    ├── docs/
    ├── preprocessing/
    ├── reports/
    ├── requirements.txt
    └── README.md

## 7. Phạm vi phát triển

Giai đoạn hiện tại tập trung vào khảo sát, xây dựng, làm sạch, chia tập và thực nghiệm tiền xử lý Dataset.

Huấn luyện YOLO, đánh giá mô hình và giao diện nhận diện sẽ được phát triển tiếp theo.
