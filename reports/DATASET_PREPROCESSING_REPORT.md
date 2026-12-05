# DATASET PREPROCESSING REPORT

## 1. Thông tin Dataset

- Tên: Đồ án thị giác máy 3
- Nguồn: Roboflow Universe
- Workspace: yolo-k0abu
- Version: 1
- License: CC BY 4.0
- Task: Object Detection
- Số class: 20
- Kích thước ảnh: 640 × 640
- Màu ảnh: RGB
- Định dạng: JPEG

Nguồn dữ liệu: https://universe.roboflow.com/yolo-k0abu/dof-an-thi-giac-may-3/dataset/1

## 2. Thống kê Dataset sau xử lý

| Split | Images | Positive | Negative | Objects |
|---|---:|---:|---:|---:|
| train | 7511 | 6644 | 867 | 29190 |
| valid | 716 | 626 | 90 | 2824 |
| test | 356 | 318 | 38 | 1365 |

**Tổng số ảnh:** 8583

**Tổng số objects:** 33379

## 3. Phân bố class

| ID | Class | Train objects | Valid objects | Test objects | Total |
|---:|---|---:|---:|---:|---:|
| 0 | 01_Mi_GauDo | 1508 | 146 | 61 | 1715 |
| 1 | 02_Mi_HaoHao | 1464 | 158 | 70 | 1692 |
| 2 | 03_Mi_Kokomi | 1431 | 151 | 67 | 1649 |
| 3 | 04_Sua_THtrueMilk | 1212 | 122 | 46 | 1380 |
| 4 | 05_Sua_Vinamilk | 1503 | 152 | 64 | 1719 |
| 5 | 06_NuocNgot_7Up | 1412 | 137 | 67 | 1616 |
| 6 | 07_NuocNgot_Coca | 1413 | 150 | 74 | 1637 |
| 7 | 08_NuocNgot_Pepsi | 1374 | 121 | 49 | 1544 |
| 8 | 09_Khan_Dot | 1538 | 143 | 74 | 1755 |
| 9 | 10_Khan_TopGia | 1484 | 130 | 68 | 1682 |
| 10 | 11_Khan_Kinkin | 1617 | 152 | 76 | 1845 |
| 11 | 12_Banh_Chocopie | 1335 | 135 | 70 | 1540 |
| 12 | 13_Banh_Custas | 1505 | 144 | 70 | 1719 |
| 13 | 14_Banh_LaiPhu | 1424 | 138 | 62 | 1624 |
| 14 | 15_Keo_Kopiko | 1497 | 157 | 77 | 1731 |
| 15 | 16_Keo_Pocky | 1563 | 144 | 80 | 1787 |
| 16 | 17_Keo_Toppo | 1452 | 129 | 71 | 1652 |
| 17 | 18_XaBong_Aiken | 1479 | 127 | 68 | 1674 |
| 18 | 19_XaBong_Camay | 1455 | 144 | 79 | 1678 |
| 19 | 20_XaBong_Lifebuoy | 1524 | 144 | 72 | 1740 |

## 4. Quy trình tiền xử lý

1. Kiểm tra ảnh và annotation gốc.
2. Kiểm tra class ID và tọa độ polygon.
3. Ghi nhận 5 ảnh nguồn có polygon bất thường và loại khỏi bản processed.
4. Chuyển polygon segmentation sang bounding box YOLO.
5. Giữ lại các ảnh negative có label rỗng.
6. Kiểm tra lại cấu trúc và tọa độ bounding box.

## 5. Thực nghiệm Image Preprocessing

Đã thử nghiệm Histogram Equalization, CLAHE, Gamma Correction, Median Filter, Gaussian Filter và Bilateral Filter trên 8 ảnh mẫu.
Các phép biến đổi chỉ phục vụ thực nghiệm; không tự động áp dụng lên toàn bộ dataset.

| Method | Samples | Brightness | Contrast | Sharpness | SSIM |
|---|---:|---:|---:|---:|---:|
| Bilateral | 8 | 171.0759 | 67.6614 | 603.0978 | 0.9872 |
| CLAHE | 8 | 169.5315 | 69.2198 | 1049.8036 | 0.9207 |
| Gamma 0.8 | 8 | 160.5101 | 70.0698 | 701.2612 | 0.9853 |
| Gamma 1.2 | 8 | 178.3707 | 65.8384 | 641.1063 | 0.9932 |
| Gaussian 3x3 | 8 | 171.0853 | 67.1223 | 67.0377 | 0.9786 |
| Histogram Equalization | 8 | 127.8788 | 89.8832 | 1086.9586 | 0.7887 |
| Median 3x3 | 8 | 171.0688 | 67.5439 | 283.2516 | 0.9771 |
| Original | 8 | 171.0718 | 67.7565 | 670.6566 | 1.0 |

## 6. Thực nghiệm Data Augmentation

Đã thử nghiệm Horizontal Flip, Rotation ±10°, Scale 0.9/1.1, Brightness +15% và Contrast +15% trên 8 ảnh nguồn.
Bounding box được biến đổi đồng bộ với ảnh.
Thực nghiệm không bổ sung ảnh vào dataset chính thức.

| Method | Samples | Objects before | Objects after |
|---|---:|---:|---:|
| Original | 8 | 37 | 37 |
| Horizontal Flip | 8 | 37 | 37 |
| Rotate +10 | 8 | 37 | 37 |
| Rotate -10 | 8 | 37 | 37 |
| Scale 0.9 | 8 | 37 | 37 |
| Scale 1.1 | 8 | 37 | 37 |
| Brightness +15% | 8 | 37 | 37 |
| Contrast +15% | 8 | 37 | 37 |

## 7. Kết quả kiểm toán cuối

- Ảnh: 8583
- Bounding boxes: 33379
- Nhóm ảnh trùng hoàn toàn: 0
- Nhóm source xuất hiện ở nhiều split: 0

Ghi chú: Kết quả kiểm tra tự động không thay thế việc đánh giá trực quan toàn bộ annotation. Các kết quả Image Preprocessing và Augmentation được thực hiện trên tập mẫu nhỏ, chưa chứng minh cải thiện mAP của mô hình.

## 8. Cấu hình YOLO

File cấu hình: dataset/processed/vietnamese_retail/data.yaml

## 9. Tài liệu tham khảo và giấy phép

Dataset được cung cấp theo giấy phép CC BY 4.0. Khi sử dụng hoặc phân phối lại, cần ghi công nguồn dữ liệu và tuân thủ điều khoản giấy phép.
