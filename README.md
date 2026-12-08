# SMART_RETAIL_AI

**Nhận diện sản phẩm bán lẻ Việt Nam bằng Computer Vision và YOLO**

## 1. Giới thiệu

SMART_RETAIL_AI là dự án xây dựng hệ thống nhận diện sản phẩm bán lẻ thông qua xử lý ảnh và kỹ thuật phát hiện đối tượng (Object Detection). Giai đoạn hiện tại tập trung vào khảo sát dữ liệu, chuyển đổi định dạng nhãn, kiểm định chất lượng dataset và thực nghiệm các phương pháp tiền xử lý/tăng cường dữ liệu.

> Trạng thái hiện tại: repository đã có pipeline chuẩn bị dữ liệu và báo cáo. Huấn luyện mô hình, đánh giá mô hình và giao diện ứng dụng sẽ được cập nhật khi các phần này được triển khai.

## 2. Công nghệ

- Python 3.10
- NumPy, Pandas
- OpenCV, Pillow
- Matplotlib, Seaborn
- PyTorch, Torchvision
- Ultralytics YOLO

Phiên bản thư viện được liệt kê trong [`requirements.txt`](requirements.txt).

## 3. Dataset

### 3.1. Nguồn dữ liệu

- Tên: **ĐỒ ÁN THỊ GIÁC MÁY 3**
- Nguồn: [Roboflow Universe](https://universe.roboflow.com/yolo-k0abu/dof-an-thi-giac-may-3/dataset/1)
- Số lớp: **20**
- Kích thước ảnh: **640 × 640 pixels**
- Định dạng ảnh: RGB JPEG
- Định dạng nhãn sau chuyển đổi: YOLO Object Detection

### 3.2. Danh sách lớp

| ID | Tên lớp |
|---:|---|
| 0 | 01_Mi_GauDo |
| 1 | 02_Mi_HaoHao |
| 2 | 03_Mi_Kokomi |
| 3 | 04_Sua_THtrueMilk |
| 4 | 05_Sua_Vinamilk |
| 5 | 06_NuocNgot_7Up |
| 6 | 07_NuocNgot_Coca |
| 7 | 08_NuocNgot_Pepsi |
| 8 | 09_Khan_Dot |
| 9 | 10_Khan_TopGia |
| 10 | 11_Khan_Kinkin |
| 11 | 12_Banh_Chocopie |
| 12 | 13_Banh_Custas |
| 13 | 14_Banh_LaiPhu |
| 14 | 15_Keo_Kopiko |
| 15 | 16_Keo_Pocky |
| 16 | 17_Keo_Toppo |
| 17 | 18_XaBong_Aiken |
| 18 | 19_XaBong_Camay |
| 19 | 20_XaBong_Lifebuoy |

### 3.3. Thống kê dataset đã xử lý

| Tập dữ liệu | Số ảnh | Số bounding box |
|---|---:|---:|
| Train | 7,511 | 29,190 |
| Valid | 716 | 2,824 |
| Test | 356 | 1,365 |
| **Tổng** | **8,583** | **33,379** |

Các thống kê bổ sung:

- 995 ảnh không chứa đối tượng (negative images).
- 5 ảnh có annotation quá nhỏ đã được loại khỏi tập processed và ghi nhận trong báo cáo.
- Dataset gồm 3,576 ảnh nguồn theo cách nhóm nguồn dựa trên quy ước tên file được dùng trong quá trình kiểm tra.

### 3.4. Lưu ý về dữ liệu

Ảnh và nhãn trong `dataset/raw/` và `dataset/processed/` được lưu cục bộ, không được commit lên GitHub. Repository chỉ lưu các file cấu hình `data.yaml`, tài liệu nguồn và mã xử lý. Người clone repository cần tải dataset riêng từ nguồn Roboflow và đặt đúng cấu trúc thư mục ở mục 5.

Dataset nguồn có thông tin giấy phép trong các tệp README đi kèm. Vui lòng đọc và tuân thủ điều khoản giấy phép/ghi nhận tác giả của nguồn dữ liệu trước khi sử dụng hoặc phân phối lại.

## 4. Cấu trúc repository

```text
SMART_RETAIL_AI/
├── dataset/
│   ├── raw/
│   │   └── do_an_thi_giac_may_3/
│   │       ├── train/images/       # dữ liệu cục bộ, không đưa lên Git
│   │       ├── train/labels/       # dữ liệu cục bộ, không đưa lên Git
│   │       ├── valid/images/
│   │       ├── valid/labels/
│   │       ├── test/images/
│   │       ├── test/labels/
│   │       └── data.yaml
│   └── processed/
│       └── vietnamese_retail/
│           ├── train/images/      # dữ liệu cục bộ, không đưa lên Git
│           ├── train/labels/      # dữ liệu cục bộ, không đưa lên Git
│           ├── valid/images/
│           ├── valid/labels/
│           ├── test/images/
│           ├── test/labels/
│           └── data.yaml
├── preprocessing/
│   ├── 01_dataset_audit.py
│   ├── 02_build_detection_dataset.py
│   ├── 03_validate_detection_dataset.py
│   ├── 04_image_preprocessing.py
│   ├── 05_augmentation_experiments.py
│   ├── 06_dataset_documentation.py
│   └── 07_source_split_audit.py
├── reports/
│   ├── figures/
│   ├── preprocessing/
│   ├── tables/
│   ├── visualization/
│   └── DATASET_PREPROCESSING_REPORT.md
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Cài đặt và chuẩn bị dữ liệu

### 5.1. Clone repository

```bash
git clone -b develop https://github.com/phuquy020105-oss/SMART_RETAIL_AI.git
cd SMART_RETAIL_AI
```

### 5.2. Tạo môi trường ảo

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 5.3. Cài đặt thư viện

```bash
pip install -r requirements.txt
python -m pip check
```

Lưu ý: PyTorch/Torchvision có thể cần bộ cài phù hợp với hệ điều hành và phần cứng. Nếu cài đặt từ `requirements.txt` không tương thích với máy, hãy tham khảo hướng dẫn cài đặt chính thức của [PyTorch](https://pytorch.org/get-started/locally/) và điều chỉnh hai package này theo môi trường.

### 5.4. Tải và đặt dataset

1. Tải phiên bản dataset phù hợp từ [Roboflow Universe](https://universe.roboflow.com/yolo-k0abu/dof-an-thi-giac-may-3/dataset/1).
2. Đặt dữ liệu gốc vào `dataset/raw/do_an_thi_giac_may_3/`.
3. Kiểm tra các split `train`, `valid`, `test`; mỗi split cần có `images/` và `labels/` theo định dạng được script yêu cầu.
4. Đảm bảo file `data.yaml` và đường dẫn dataset khớp với cấu trúc thực tế.

Các script tạo dataset processed cần dữ liệu gốc sẵn có. Không chạy chuyển đổi trước khi tải và kiểm tra dataset.

## 6. Pipeline preprocessing

Chạy các script từ thư mục gốc repository theo trình tự dưới đây:

| Script | Chức năng |
|---|---|
| `01_dataset_audit.py` | Khảo sát cấu trúc, ảnh, annotation và chất lượng dữ liệu gốc |
| `02_build_detection_dataset.py` | Chuyển nhãn YOLO Segmentation sang YOLO Object Detection và tạo dataset processed |
| `03_validate_detection_dataset.py` | Kiểm tra sự tương ứng ảnh/nhãn và tính hợp lệ của bounding box |
| `04_image_preprocessing.py` | Thực nghiệm, so sánh các phương pháp tiền xử lý ảnh trên ảnh mẫu |
| `05_augmentation_experiments.py` | Thực nghiệm các phương pháp tăng cường dữ liệu trên ảnh mẫu |
| `07_source_split_audit.py` | Kiểm tra nhóm ảnh nguồn giữa Train, Valid và Test |
| `06_dataset_documentation.py` | Tổng hợp thống kê, biểu đồ và báo cáo dataset |

Ví dụ lệnh chạy:

```bash
python preprocessing/01_dataset_audit.py
python preprocessing/02_build_detection_dataset.py
python preprocessing/03_validate_detection_dataset.py
python preprocessing/04_image_preprocessing.py
python preprocessing/05_augmentation_experiments.py
python preprocessing/07_source_split_audit.py
python preprocessing/06_dataset_documentation.py
```

Các thí nghiệm preprocessing và augmentation được thực hiện trên ảnh mẫu để so sánh; không đồng nghĩa các phép biến đổi đó đã được áp dụng hàng loạt lên toàn bộ dataset processed.

## 7. Báo cáo và kết quả

Báo cáo tổng hợp: [`reports/DATASET_PREPROCESSING_REPORT.md`](reports/DATASET_PREPROCESSING_REPORT.md).

Các thư mục kết quả:

- `reports/figures/`: biểu đồ thống kê dataset.
- `reports/tables/`: bảng thống kê, manifest và kết quả kiểm định.
- `reports/preprocessing/`: kết quả kiểm tra ảnh/nhãn và các mẫu liên quan.
- `reports/visualization/`: hình ảnh minh họa quá trình kiểm tra và thực nghiệm.

## 8. Trạng thái phát triển

- [x] Khảo sát và kiểm tra dataset gốc.
- [x] Chuyển đổi annotation sang YOLO Object Detection.
- [x] Kiểm định dataset processed.
- [x] Thực nghiệm tiền xử lý ảnh trên mẫu.
- [x] Thực nghiệm augmentation trên mẫu.
- [x] Tạo báo cáo và biểu đồ thống kê.
- [ ] Huấn luyện và lựa chọn mô hình nhận diện.
- [ ] Đánh giá kết quả mô hình trên tập test.
- [ ] Phân tích lỗi nhận diện và cải thiện mô hình.
- [ ] Xây dựng giao diện demo.

## 8.1. Huấn luyện YOLO trên Google Colab

Code train, đánh giá, robustness và demo nằm trong thư mục [`training/`](training/README.md).
Luồng khuyến nghị là: viết code ở local → train/test trên Colab GPU → tải checkpoint
`best.pt` thắng cuộc về local → chạy giao diện Streamlit. Hướng dẫn cell Colab đầy đủ:
[`training/COLAB.md`](training/COLAB.md).

Không commit ảnh dataset, `runs/` hoặc model weights `.pt` lên GitHub.

## 9. Nguồn dữ liệu và ghi nhận

Dataset tham khảo: [ĐỒ ÁN THỊ GIÁC MÁY 3 - Roboflow Universe](https://universe.roboflow.com/yolo-k0abu/dof-an-thi-giac-may-3/dataset/1).

Giữ lại thông tin nguồn và giấy phép đi kèm dataset khi sử dụng, chỉnh sửa hoặc chia sẻ dữ liệu.

---

**SMART_RETAIL_AI — Computer Vision | Object Detection | Vietnamese Retail Product Recognition**
