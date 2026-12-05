from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import yaml
import csv
import json
import hashlib
import random
import math

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/processed/vietnamese_retail"

REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
VISUALS = REPORTS / "visualization/final_dataset_samples"

SPLITS = ["train", "valid", "test"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED = 42

random.seed(SEED)


def load_config():
    path = DATA / "data.yaml"

    if not path.exists():
        raise FileNotFoundError(path)

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = config["names"]

    if isinstance(names, dict):
        names = [
            names[k]
            for k in sorted(names, key=lambda x: int(x))
        ]

    if len(names) != config["nc"]:
        raise ValueError("Class count mismatch in data.yaml")

    return names


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def source_key(image_path):
    # Các phiên bản augmentation có chung tên nguồn trước .rf.
    return image_path.stem.split(".rf.")[0]


def read_boxes(label_path, nc):
    boxes = []

    for line_no, line in enumerate(
        label_path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        values = line.split()

        if not values:
            continue

        if len(values) != 5:
            raise ValueError(
                f"{label_path.name}, line {line_no}: "
                "Expected 5 YOLO values"
            )

        nums = list(map(float, values))
        cls, xc, yc, bw, bh = nums

        if not all(math.isfinite(x) for x in nums):
            raise ValueError(f"Non-finite value: {label_path.name}")

        if cls != int(cls) or not 0 <= int(cls) < nc:
            raise ValueError(f"Invalid class ID: {label_path.name}")

        if not (
            0 <= xc <= 1 and
            0 <= yc <= 1 and
            0 < bw <= 1 and
            0 < bh <= 1 and
            xc - bw / 2 >= -1e-8 and
            xc + bw / 2 <= 1 + 1e-8 and
            yc - bh / 2 >= -1e-8 and
            yc + bh / 2 <= 1 + 1e-8
        ):
            raise ValueError(f"Invalid bounding box: {label_path.name}")

        boxes.append((int(cls), xc, yc, bw, bh))

    return boxes


def make_contact_sheet(split, records, names):
    positive = [r for r in records if r["boxes"]]
    negative = [r for r in records if not r["boxes"]]

    selected = (
        random.sample(positive, min(12, len(positive))) +
        random.sample(negative, min(4, len(negative)))
    )

    if not selected:
        return

    columns = 4
    cell_w, cell_h = 360, 300
    rows = math.ceil(len(selected) / columns)

    sheet = Image.new(
        "RGB",
        (columns * cell_w, rows * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, record in enumerate(selected):
        image = Image.open(record["image"]).convert("RGB")
        original_w, original_h = image.size
        image.thumbnail((340, 255))

        col, row = i % columns, i // columns
        x, y = col * cell_w, row * cell_h

        ox = x + (340 - image.width) // 2
        oy = y + 30 + (255 - image.height) // 2

        sheet.paste(image, (ox, oy))

        sx = image.width / original_w
        sy = image.height / original_h

        for cid, xc, yc, bw, bh in record["boxes"]:
            x1 = ox + (xc - bw / 2) * original_w * sx
            y1 = oy + (yc - bh / 2) * original_h * sy
            x2 = ox + (xc + bw / 2) * original_w * sx
            y2 = oy + (yc + bh / 2) * original_h * sy

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=3
            )

            draw.text(
                (x1, max(y + 1, y1 - 14)),
                f"ID {cid}: {names[cid]}",
                fill="red"
            )

        status = "NEGATIVE" if not record["boxes"] else "POSITIVE"

        draw.text(
            (x + 5, y + 5),
            f"{split.upper()} | {status}",
            fill="black"
        )

    output = VISUALS / f"{split}_final_samples.jpg"
    sheet.save(output, quality=95)

    print("Saved visualization:", output)


def summarize_experiments():
    path = TABLES / "image_preprocessing_metrics.csv"

    if not path.exists():
        return []

    groups = defaultdict(list)

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["method"]].append(row)

    results = []

    metric_names = [
        "brightness_mean",
        "contrast_std",
        "sharpness_laplacian",
        "psnr_vs_original",
        "ssim_vs_original"
    ]

    for method, rows in groups.items():
        result = {
            "method": method,
            "samples": len(rows)
        }

        for metric in metric_names:
            values = [
                float(r[metric])
                for r in rows
                if r.get(metric, "")
            ]

            result[metric] = (
                round(sum(values) / len(values), 4)
                if values else None
            )

        results.append(result)

    results.sort(key=lambda x: x["method"])

    write_csv(
        TABLES / "preprocessing_experiment_summary.csv",
        results,
        ["method", "samples"] + metric_names
    )

    return results


def summarize_augmentation():
    path = TABLES / "augmentation_experiment_manifest.csv"

    if not path.exists():
        return []

    groups = defaultdict(list)

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["method"]].append(row)

    results = []

    for method, rows in groups.items():
        before = [int(r["objects_before"]) for r in rows]
        after = [int(r["objects_after"]) for r in rows]

        results.append({
            "method": method,
            "samples": len(rows),
            "objects_before": sum(before),
            "objects_after": sum(after),
            "objects_preserved": sum(after) / max(1, sum(before))
        })

    write_csv(
        TABLES / "augmentation_method_summary.csv",
        results,
        [
            "method", "samples", "objects_before",
            "objects_after", "objects_preserved"
        ]
    )

    return results


def create_charts(class_rows, split_summary, box_sizes):
    # Biểu đồ số lượng ảnh theo split
    plt.figure(figsize=(8, 5))

    split_names = list(split_summary.keys())
    image_counts = [
        split_summary[s]["images"] for s in split_names
    ]

    plt.bar(split_names, image_counts)
    plt.title("Dataset Image Distribution")
    plt.xlabel("Dataset Split")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(FIGURES / "split_distribution.png", dpi=180)
    plt.close()

    # Biểu đồ số object theo class
    plt.figure(figsize=(12, 9))

    labels = [r["class_name"] for r in class_rows]
    values = [r["total_objects"] for r in class_rows]

    plt.barh(labels, values)
    plt.title("Object Distribution by Class")
    plt.xlabel("Number of Bounding Boxes")
    plt.ylabel("Product Class")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIGURES / "class_distribution.png", dpi=180)
    plt.close()

    # Biểu đồ phân bố kích thước bounding box
    if box_sizes:
        widths = [x[0] for x in box_sizes]
        heights = [x[1] for x in box_sizes]

        plt.figure(figsize=(9, 5))
        plt.hist(widths, bins=30, alpha=0.65, label="Width")
        plt.hist(heights, bins=30, alpha=0.65, label="Height")
        plt.title("Normalized Bounding Box Size Distribution")
        plt.xlabel("Normalized Size")
        plt.ylabel("Frequency")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES / "bbox_size_distribution.png", dpi=180)
        plt.close()


def main():
    for folder in [TABLES, FIGURES, VISUALS]:
        folder.mkdir(parents=True, exist_ok=True)

    names = load_config()
    nc = len(names)

    summary = {
        "dataset": "DO AN THI GIAC MAY 3",
        "task": "Object Detection",
        "num_classes": nc,
        "class_names": names,
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "total_negative_images": 0,
        "exact_duplicate_groups": 0,
        "cross_split_source_groups": 0,
        "invalid_annotations": 0,
    }

    class_objects = Counter()
    class_images = defaultdict(Counter)
    class_split_objects = defaultdict(Counter)

    class_rows = []
    all_records = {}
    hash_groups = defaultdict(list)
    source_groups = defaultdict(set)
    box_sizes = []

    # ------------------------------------------------
    # Quét toàn bộ Dataset Detection
    # ------------------------------------------------
    for split in SPLITS:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"

        images = sorted(
            p for p in image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXT
        )
        labels = sorted(label_dir.rglob("*.txt"))

        image_map = {p.stem: p for p in images}
        label_map = {p.stem: p for p in labels}

        if set(image_map) != set(label_map):
            raise RuntimeError(
                f"Image/label mismatch in {split}"
            )

        records = []
        image_classes = Counter()
        objects = 0
        negative = 0

        for stem, image_path in image_map.items():
            label_path = label_map[stem]

            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode
                image_format = img.format

            boxes = read_boxes(label_path, nc)
            hash_groups[sha256(image_path)].append(
                (split, image_path.name)
            )

            source_groups[source_key(image_path)].add(split)

            present_classes = set()

            for cid, xc, yc, bw, bh in boxes:
                class_objects[cid] += 1
                class_split_objects[cid][split] += 1
                present_classes.add(cid)
                objects += 1

                box_sizes.append((bw, bh))

            for cid in present_classes:
                class_images[cid][split] += 1

            if not boxes:
                negative += 1

            records.append({
                "image": image_path,
                "boxes": boxes,
                "width": width,
                "height": height,
                "mode": mode,
                "format": image_format
            })

        all_records[split] = records

        summary["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "objects": objects,
            "negative_images": negative,
            "positive_images": len(images) - negative
        }

        summary["total_images"] += len(images)
        summary["total_objects"] += objects
        summary["total_negative_images"] += negative

        print(f"\n===== {split.upper()} =====")
        print("Images:", len(images))
        print("Objects:", objects)
        print("Negative images:", negative)

        make_contact_sheet(split, records, names)

    # ------------------------------------------------
    # Duplicate và source group audit
    # ------------------------------------------------
    duplicate_rows = []

    for digest, files in hash_groups.items():
        if len(files) > 1:
            summary["exact_duplicate_groups"] += 1

            for split, filename in files:
                duplicate_rows.append({
                    "sha256": digest,
                    "split": split,
                    "image": filename
                })

    for source_id, splits in source_groups.items():
        if len(splits) > 1:
            summary["cross_split_source_groups"] += 1

    # ------------------------------------------------
    # Class distribution
    # ------------------------------------------------
    for cid, name in enumerate(names):
        row = {
            "class_id": cid,
            "class_name": name,
            "total_objects": class_objects[cid],
        }

        for split in SPLITS:
            row[f"{split}_objects"] = class_split_objects[cid][split]
            row[f"{split}_images"] = class_images[cid][split]

        class_rows.append(row)

    write_csv(
        TABLES / "final_class_distribution.csv",
        class_rows,
        [
            "class_id", "class_name", "total_objects",
            "train_objects", "valid_objects", "test_objects",
            "train_images", "valid_images", "test_images"
        ]
    )

    write_csv(
        TABLES / "final_exact_duplicates.csv",
        duplicate_rows,
        ["sha256", "split", "image"]
    )

    summary["class_distribution"] = class_rows
    summary["cross_split_source_group_count"] = (
        summary["cross_split_source_groups"]
    )

    # ------------------------------------------------
    # Tạo biểu đồ
    # ------------------------------------------------
    create_charts(class_rows, summary["splits"], box_sizes)

    preprocessing_results = summarize_experiments()
    augmentation_results = summarize_augmentation()

    # ------------------------------------------------
    # Lưu JSON
    # ------------------------------------------------
    (TABLES / "final_dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # ------------------------------------------------
    # Tạo báo cáo Markdown
    # ------------------------------------------------
    lines = [
        "# DATASET PREPROCESSING REPORT",
        "",
        "## 1. Thông tin Dataset",
        "",
        "- Tên: Đồ án thị giác máy 3",
        "- Nguồn: Roboflow Universe",
        "- Workspace: yolo-k0abu",
        "- Version: 1",
        "- License: CC BY 4.0",
        "- Task: Object Detection",
        "- Số class: 20",
        "- Kích thước ảnh: 640 × 640",
        "- Màu ảnh: RGB",
        "- Định dạng: JPEG",
        "",
        "Nguồn dữ liệu: "
        "https://universe.roboflow.com/yolo-k0abu/"
        "dof-an-thi-giac-may-3/dataset/1",
        "",
        "## 2. Thống kê Dataset sau xử lý",
        "",
        "| Split | Images | Positive | Negative | Objects |",
        "|---|---:|---:|---:|---:|"
    ]

    for split in SPLITS:
        s = summary["splits"][split]

        lines.append(
            f"| {split} | {s['images']} | "
            f"{s['positive_images']} | "
            f"{s['negative_images']} | {s['objects']} |"
        )

    lines += [
        "",
        f"**Tổng số ảnh:** {summary['total_images']}",
        "",
        f"**Tổng số objects:** {summary['total_objects']}",
        "",
        "## 3. Phân bố class",
        "",
        "| ID | Class | Train objects | Valid objects | Test objects | Total |",
        "|---:|---|---:|---:|---:|---:|"
    ]

    for row in class_rows:
        lines.append(
            f"| {row['class_id']} | {row['class_name']} | "
            f"{row['train_objects']} | "
            f"{row['valid_objects']} | "
            f"{row['test_objects']} | "
            f"{row['total_objects']} |"
        )

    lines += [
        "",
        "## 4. Quy trình tiền xử lý",
        "",
        "1. Kiểm tra ảnh và annotation gốc.",
        "2. Kiểm tra class ID và tọa độ polygon.",
        "3. Ghi nhận 5 ảnh nguồn có polygon bất thường và loại khỏi bản processed.",
        "4. Chuyển polygon segmentation sang bounding box YOLO.",
        "5. Giữ lại các ảnh negative có label rỗng.",
        "6. Kiểm tra lại cấu trúc và tọa độ bounding box.",
        "",
        "## 5. Thực nghiệm Image Preprocessing",
        "",
        "Đã thử nghiệm Histogram Equalization, CLAHE, Gamma Correction, "
        "Median Filter, Gaussian Filter và Bilateral Filter trên 8 ảnh mẫu.",
        "Các phép biến đổi chỉ phục vụ thực nghiệm; không tự động áp dụng "
        "lên toàn bộ dataset.",
        ""
    ]

    if preprocessing_results:
        lines += [
            "| Method | Samples | Brightness | Contrast | Sharpness | SSIM |",
            "|---|---:|---:|---:|---:|---:|"
        ]

        for row in preprocessing_results:
            lines.append(
                f"| {row['method']} | {row['samples']} | "
                f"{row['brightness_mean']} | "
                f"{row['contrast_std']} | "
                f"{row['sharpness_laplacian']} | "
                f"{row['ssim_vs_original']} |"
            )

    lines += [
        "",
        "## 6. Thực nghiệm Data Augmentation",
        "",
        "Đã thử nghiệm Horizontal Flip, Rotation ±10°, Scale 0.9/1.1, "
        "Brightness +15% và Contrast +15% trên 8 ảnh nguồn.",
        "Bounding box được biến đổi đồng bộ với ảnh.",
        "Thực nghiệm không bổ sung ảnh vào dataset chính thức.",
        ""
    ]

    if augmentation_results:
        lines += [
            "| Method | Samples | Objects before | Objects after |",
            "|---|---:|---:|---:|"
        ]

        for row in augmentation_results:
            lines.append(
                f"| {row['method']} | {row['samples']} | "
                f"{row['objects_before']} | "
                f"{row['objects_after']} |"
            )

    lines += [
        "",
        "## 7. Kết quả kiểm toán cuối",
        "",
        f"- Ảnh: {summary['total_images']}",
        f"- Bounding boxes: {summary['total_objects']}",
        f"- Nhóm ảnh trùng hoàn toàn: {summary['exact_duplicate_groups']}",
        f"- Nhóm source xuất hiện ở nhiều split: "
        f"{summary['cross_split_source_groups']}",
        "",
        "Ghi chú: Kết quả kiểm tra tự động không thay thế việc đánh giá "
        "trực quan toàn bộ annotation. Các kết quả Image Preprocessing "
        "và Augmentation được thực hiện trên tập mẫu nhỏ, chưa chứng minh "
        "cải thiện mAP của mô hình.",
        "",
        "## 8. Cấu hình YOLO",
        "",
        "File cấu hình: dataset/processed/vietnamese_retail/data.yaml",
        "",
        "## 9. Tài liệu tham khảo và giấy phép",
        "",
        "Dataset được cung cấp theo giấy phép CC BY 4.0. "
        "Khi sử dụng hoặc phân phối lại, cần ghi công nguồn dữ liệu "
        "và tuân thủ điều khoản giấy phép.",
        ""
    ]

    report_path = REPORTS / "DATASET_PREPROCESSING_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------
    # Hoàn tất
    # ------------------------------------------------
    print("\n========== DOCUMENTATION COMPLETE ==========")
    print("Images:", summary["total_images"])
    print("Objects:", summary["total_objects"])
    print("Classes:", nc)
    print("Negative images:", summary["total_negative_images"])
    print("Exact duplicate groups:", summary["exact_duplicate_groups"])
    print("Cross-split source groups:", summary["cross_split_source_groups"])
    print("\nReport:", report_path)
    print("Tables:", TABLES)
    print("Figures:", FIGURES)
    print("Visual samples:", VISUALS)
    print("Dataset modified: NO")


if __name__ == "__main__":
    main()
