# IMAGE PREPROCESSING EXPERIMENT REPORT

## 1. Mục tiêu

Đánh giá các kỹ thuật tăng cường và khử nhiễu hình ảnh trên tập ảnh sản phẩm bán lẻ.

## 2. Phương pháp thực nghiệm

- Lấy mẫu từ Train, mỗi nhóm ảnh nguồn chỉ chọn một ảnh.
- Kích thước ảnh gốc: 640x640.
- Không sửa ảnh và label trong dataset gốc.
- Mỗi kỹ thuật được thử nghiệm độc lập.

## 3. Các kỹ thuật

| Kỹ thuật | Tham số |
|---|---|
| Histogram Equalization | LAB, L channel |
| CLAHE | clipLimit=2.0, grid=8x8 |
| Gamma brighten | gamma=1.2 |
| Gamma darken | gamma=0.8 |
| Median Filter | 3x3 |
| Gaussian Filter | 3x3 |
| Bilateral Filter | d=7, sigma=50 |

## 4. Kết quả

Xem bảng image_preprocessing_metrics.csv và ảnh so sánh trong thư mục image_preprocessing.

## 5. Lưu ý đánh giá

PSNR và SSIM được tính so với ảnh gốc để đo mức độ thay đổi, không phải bằng chứng độc lập rằng ảnh đã được cải thiện.
Laplacian variance đo độ sắc nét nhưng có thể tăng cả khi ảnh chứa nhiễu. Cần kết hợp quan sát trực quan.

Thí nghiệm không thay đổi dataset gốc hoặc dataset processed.
