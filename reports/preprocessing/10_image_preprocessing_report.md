# IMAGE PREPROCESSING EXPERIMENT

## 1. Objective
Khảo sát tác động của một số phương pháp xử lý ảnh trên các mẫu đại diện từ tập Train.

## 2. Sample selection
- Total samples: 12
- Dark images: 4
- Median-brightness images: 4
- Bright images: 4

## 3. Processing methods
- Original: ảnh gốc.
- Gamma Correction (gamma=0.7): tăng độ sáng.
- CLAHE (clipLimit=2.0, tileGridSize=8x8): tăng tương phản cục bộ.
- Median Filtering (3x3): khử nhiễu bằng lọc trung vị.

## 4. Evaluation descriptors
- Brightness mean: độ sáng trung bình.
- Contrast standard deviation: độ phân tán cường độ sáng.
- Laplacian variance: chỉ số tham khảo về độ sắc nét.
- Entropy: độ đa dạng thông tin cường độ ảnh.

Các chỉ số trên là thống kê ảnh không có ảnh tham chiếu, không phải bằng chứng trực tiếp rằng mô hình nhận diện tốt hơn.

## 5. Results
| Method | Brightness | Contrast | Sharpness | Entropy |
|---|---:|---:|---:|---:|
| original | 154.815 | 51.867 | 268.412 | 5.865 |
| gamma_0.7 | 171.579 | 46.29 | 235.685 | 5.802 |
| clahe | 154.813 | 56.504 | 463.62 | 6.055 |
| median_3x3 | 154.814 | 51.507 | 114.102 | 5.847 |

## 6. Generated visual evidence
- figures/image_enhancement_comparison.png
- figures/image_enhancement/sample_XX/

## 7. Notes
- Ảnh gốc trong dataset không bị sửa đổi.
- Kích thước và hình học của ảnh được giữ nguyên.
- Annotation không bị thay đổi.
- Chưa áp dụng phương pháp nào lên toàn bộ dataset.
- Cần thực nghiệm YOLO để xác định phương pháp nào thực sự cải thiện nhận diện.