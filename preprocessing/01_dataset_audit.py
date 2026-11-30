"""Consolidated preprocessing stage for SMART_RETAIL_AI.

Original processing logic is retained in isolated functions to avoid
variable collisions between the former standalone scripts.
"""
from pathlib import Path


# STAGE 1 — RAW EXPLORATION, CLEANING AUDIT, DUPLICATE REVIEW

def run_data_exploration():
    """Original script 01: exploratory statistics and annotation-format checks."""
    from pathlib import Path
    from collections import Counter, defaultdict
    from PIL import Image
    import csv
    import json
    import yaml
    import matplotlib.pyplot as plt

    # =====================================================
    # 1. KHAI BÁO ĐƯỜNG DẪN
    # =====================================================
    PROJECT = Path(__file__).resolve().parents[1]
    RAW = PROJECT / "dataset/raw/vietnamese_productions"

    OUT = PROJECT / "reports/preprocessing"
    TABLES = OUT / "tables"
    FIGURES = OUT / "figures"
    LOGS = OUT / "logs"

    for folder in [TABLES, FIGURES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    SPLITS = ["train", "valid", "test"]
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # =====================================================
    # 2. ĐỌC CẤU HÌNH DATASET
    # =====================================================
    yaml_path = RAW / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    NC = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        CLASS_NAMES = {
            int(k): str(v) for k, v in raw_names.items()
        }
    else:
        CLASS_NAMES = {
            i: str(name) for i, name in enumerate(raw_names)
        }

    if len(CLASS_NAMES) != NC:
        raise ValueError(
            f"Số tên class ({len(CLASS_NAMES)}) khác nc ({NC})"
        )

    # =====================================================
    # 3. KHỞI TẠO BIẾN THỐNG KÊ
    # =====================================================
    summary_rows = []
    image_rows = []
    issue_rows = []

    object_counts = {
        split: Counter() for split in SPLITS
    }
    image_class_counts = {
        split: Counter() for split in SPLITS
    }

    all_widths = []
    all_heights = []

    # =====================================================
    # 4. KHẢO SÁT TỪNG TẬP DỮ LIỆU
    # =====================================================
    for split in SPLITS:
        image_dir = RAW / split / "images"
        label_dir = RAW / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(
                f"Thiếu thư mục images hoặc labels của {split}"
            )

        image_files = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_files = list(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_files}

        missing_labels = image_stems - label_stems
        orphan_labels = label_stems - image_stems

        empty_labels = 0
        valid_objects = 0
        invalid_lines = 0
        orientations = Counter()

        for name in sorted(missing_labels):
            issue_rows.append({
                "split": split,
                "file": name,
                "issue": "missing_label",
                "details": "Image không có file TXT tương ứng"
            })

        for name in sorted(orphan_labels):
            issue_rows.append({
                "split": split,
                "file": name,
                "issue": "orphan_label",
                "details": "File TXT không có ảnh tương ứng"
            })

        for image_path in image_files:
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                    mode = img.mode

                if width > height:
                    orientation = "landscape"
                elif height > width:
                    orientation = "portrait"
                else:
                    orientation = "square"

                orientations[orientation] += 1
                all_widths.append(width)
                all_heights.append(height)

                image_rows.append({
                    "split": split,
                    "image": image_path.name,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 4),
                    "orientation": orientation,
                    "color_mode": mode,
                    "size_kb": round(image_path.stat().st_size / 1024, 2)
                })

            except Exception as e:
                issue_rows.append({
                    "split": split,
                    "file": image_path.name,
                    "issue": "unreadable_image",
                    "details": str(e)
                })
                continue

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            content = label_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip()

            if not content:
                empty_labels += 1
                issue_rows.append({
                    "split": split,
                    "file": label_path.name,
                    "issue": "empty_label",
                    "details": "File nhãn không chứa bounding box"
                })
                continue

            classes_in_image = set()

            for line_number, line in enumerate(content.splitlines(), 1):
                parts = line.split()

                try:
                    if len(parts) != 5:
                        raise ValueError("Bounding box phải có 5 giá trị")

                    class_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if not 0 <= class_id < NC:
                        raise ValueError("Class ID ngoài phạm vi")

                    if not all(
                        0 <= value <= 1 for value in [x, y, w, h]
                    ):
                        raise ValueError("Tọa độ ngoài khoảng 0-1")

                    if w <= 0 or h <= 0:
                        raise ValueError("Bounding box có kích thước không hợp lệ")

                    if (
                        x - w / 2 < -1e-6
                        or y - h / 2 < -1e-6
                        or x + w / 2 > 1 + 1e-6
                        or y + h / 2 > 1 + 1e-6
                    ):
                        raise ValueError("Bounding box vượt khỏi ảnh")

                    object_counts[split][class_id] += 1
                    classes_in_image.add(class_id)
                    valid_objects += 1

                except Exception as e:
                    invalid_lines += 1
                    issue_rows.append({
                        "split": split,
                        "file": label_path.name,
                        "issue": "invalid_annotation",
                        "details": f"Dòng {line_number}: {e}"
                    })

            for class_id in classes_in_image:
                image_class_counts[split][class_id] += 1

        summary_rows.append({
            "split": split,
            "images": len(image_files),
            "label_files": len(label_files),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "empty_labels": empty_labels,
            "valid_objects": valid_objects,
            "invalid_lines": invalid_lines,
            "classes_present": len(object_counts[split]),
            "landscape": orientations["landscape"],
            "portrait": orientations["portrait"],
            "square": orientations["square"]
        })

    # =====================================================
    # 5. THỐNG KÊ TỪNG CLASS
    # =====================================================
    class_rows = []

    for class_id in range(NC):
        row = {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id]
        }

        for split in SPLITS:
            row[f"{split}_objects"] = object_counts[split][class_id]
            row[f"{split}_images"] = image_class_counts[split][class_id]

        row["total_objects"] = sum(
            object_counts[s][class_id] for s in SPLITS
        )
        row["total_images"] = sum(
            image_class_counts[s][class_id] for s in SPLITS
        )

        class_rows.append(row)

    # =====================================================
    # 6. HÀM GHI CSV
    # =====================================================
    def save_csv(filename, rows):
        if not rows:
            return

        path = TABLES / filename

        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

        print("Đã lưu:", path.relative_to(PROJECT))


    save_csv("dataset_summary.csv", summary_rows)
    save_csv("image_properties.csv", image_rows)
    save_csv("class_distribution.csv", class_rows)
    save_csv("annotation_issues.csv", issue_rows)

    # =====================================================
    # 7. TẠO JSON TỔNG HỢP
    # =====================================================
    total_images = sum(r["images"] for r in summary_rows)
    total_objects = sum(r["valid_objects"] for r in summary_rows)

    overview = {
        "dataset_name": "Vietnamese Productions Classification",
        "number_of_classes": NC,
        "total_images": total_images,
        "total_valid_objects": total_objects,
        "splits": summary_rows,
        "classes_with_objects": sum(
            1 for row in class_rows if row["total_objects"] > 0
        ),
        "classes_without_objects": [
            row["class_name"]
            for row in class_rows if row["total_objects"] == 0
        ],
        "annotation_issue_count": len(issue_rows)
    }

    json_path = TABLES / "data_quality_summary.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(overview, f, ensure_ascii=False, indent=4)

    print("Đã lưu:", json_path.relative_to(PROJECT))

    # =====================================================
    # 8. BIỂU ĐỒ 1: SỐ ẢNH VÀ OBJECT THEO SPLIT
    # =====================================================
    fig, ax = plt.subplots(figsize=(9, 5))

    x = list(range(len(SPLITS)))
    image_values = [r["images"] for r in summary_rows]
    object_values = [r["valid_objects"] for r in summary_rows]

    width = 0.35
    ax.bar(
        [v - width / 2 for v in x],
        image_values,
        width,
        label="Images"
    )
    ax.bar(
        [v + width / 2 for v in x],
        object_values,
        width,
        label="Valid objects"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS)
    ax.set_title("Image and Object Distribution by Split")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES / "split_distribution.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 9. BIỂU ĐỒ 2: TOP 30 CLASS THEO SỐ OBJECT
    # =====================================================
    top_classes = sorted(
        class_rows,
        key=lambda r: r["total_objects"],
        reverse=True
    )[:30]

    fig, ax = plt.subplots(figsize=(12, 8))

    labels = [r["class_name"] for r in top_classes]
    values = [r["total_objects"] for r in top_classes]

    ax.barh(labels[::-1], values[::-1])
    ax.set_title("Top 30 Classes by Number of Objects")
    ax.set_xlabel("Number of objects")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES / "class_distribution_top30.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 10. BIỂU ĐỒ 3: PHÂN BỐ KÍCH THƯỚC ẢNH
    # =====================================================
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(all_widths, all_heights, alpha=0.45, s=12)
    ax.set_title("Image Width and Height Distribution")
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES / "image_dimensions.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 11. BIỂU ĐỒ 4: TỶ LỆ ẢNH NGANG / DỌC / VUÔNG
    # =====================================================
    fig, ax = plt.subplots(figsize=(9, 5))

    orientation_names = ["landscape", "portrait", "square"]

    for i, split in enumerate(SPLITS):
        row = next(r for r in summary_rows if r["split"] == split)
        vals = [row[o] for o in orientation_names]

        ax.bar(
            [i + (j - 1) * 0.22 for j in range(3)],
            vals,
            width=0.22,
            label=split
        )

    ax.set_xticks(range(len(SPLITS)))
    ax.set_xticklabels(SPLITS)
    ax.set_title("Image Orientation by Split")
    ax.set_ylabel("Number of images")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES / "image_orientation.png", dpi=200)
    plt.close(fig)

    # =====================================================
    # 12. TẠO BÁO CÁO MARKDOWN TỰ ĐỘNG
    # =====================================================
    report_lines = [
        "# DATA EXPLORATION REPORT",
        "",
        "## 1. Dataset overview",
        f"- Dataset: Vietnamese Productions Classification",
        f"- Number of classes: {NC}",
        f"- Total images: {total_images}",
        f"- Valid bounding boxes: {total_objects}",
        f"- Classes with objects: {overview['classes_with_objects']}",
        "",
        "## 2. Statistics by split",
        "",
        "| Split | Images | Label files | Objects | Classes |",
        "|---|---:|---:|---:|---:|"
    ]

    for r in summary_rows:
        report_lines.append(
            f"| {r['split']} | {r['images']} | {r['label_files']} "
            f"| {r['valid_objects']} | {r['classes_present']} |"
        )

    report_lines += [
        "",
        "## 3. Data quality observations",
        f"- Missing labels: {sum(r['missing_labels'] for r in summary_rows)}",
        f"- Orphan labels: {sum(r['orphan_labels'] for r in summary_rows)}",
        f"- Empty labels: {sum(r['empty_labels'] for r in summary_rows)}",
        f"- Invalid annotation lines: {sum(r['invalid_lines'] for r in summary_rows)}",
        f"- Annotation issues recorded: {len(issue_rows)}",
        "",
        "## 4. Generated figures",
        "- split_distribution.png",
        "- class_distribution_top30.png",
        "- image_dimensions.png",
        "- image_orientation.png",
        "",
        "## 5. Notes",
        "- This report describes the original dataset before cleaning.",
        "- Empty labels are flagged for manual inspection; they are not automatically deleted.",
        "- Class names and class IDs are preserved from data.yaml.",
        "- Bounding box validation checks format and normalized coordinates, not visual correctness."
    ]

    report_path = OUT / "01_exploration_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    # =====================================================
    # 13. GHI NHẬT KÝ
    # =====================================================
    log_lines = [
        "DATA EXPLORATION LOG",
        f"Raw dataset: {RAW}",
        f"Number of classes: {NC}",
        f"Total images: {total_images}",
        f"Total valid objects: {total_objects}",
        f"Annotation issues: {len(issue_rows)}",
    ]

    for r in summary_rows:
        log_lines.append(str(r))

    (LOGS / "01_data_exploration.log").write_text(
        "\n".join(log_lines),
        encoding="utf-8"
    )

    # =====================================================
    # 14. HIỂN THỊ KẾT QUẢ
    # =====================================================
    print("\n========== DATA EXPLORATION COMPLETED ==========")
    print("Dataset:", "Vietnamese Productions Classification")
    print("Classes:", NC)
    print("Total images:", total_images)
    print("Valid bounding boxes:", total_objects)
    print("Annotation issues:", len(issue_rows))

    for r in summary_rows:
        print(
            f"{r['split'].upper()}: "
            f"{r['images']} images | "
            f"{r['valid_objects']} objects | "
            f"{r['classes_present']} classes"
        )

    print("\nKết quả được lưu trong:", OUT)
    print("Báo cáo:", report_path)
    print("================================================")

def run_data_cleaning_audit():
    """Original script 02: read-only data quality and exact-duplicate audit."""
    from pathlib import Path
    from collections import defaultdict, Counter
    from PIL import Image, ImageDraw
    import hashlib
    import csv
    import json
    import yaml

    # ==========================================
    # 1. ĐƯỜNG DẪN
    # ==========================================
    PROJECT = Path(__file__).resolve().parents[1]
    RAW = PROJECT / "dataset/raw/vietnamese_productions"

    OUT = PROJECT / "reports/preprocessing"
    TABLES = OUT / "tables"
    FIGURES = OUT / "figures/duplicate_review"
    LOGS = OUT / "logs"

    for folder in [TABLES, FIGURES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    SPLITS = ["train", "valid", "test"]
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # ==========================================
    # 2. ĐỌC DATA.YAML
    # ==========================================
    with open(RAW / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    NC = int(config["nc"])

    # ==========================================
    # 3. HÀM HỖ TRỢ
    # ==========================================
    def save_csv(path, rows, fields):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


    def file_hash(path):
        sha = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)

        return sha.hexdigest()


    def normalized_label(path):
        if not path.exists():
            return "MISSING"

        content = path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()

        if not content:
            return "EMPTY"

        return "\n".join(
            " ".join(line.split()) for line in content.splitlines()
        )


    # ==========================================
    # 4. KHỞI TẠO THỐNG KÊ
    # ==========================================
    issues = []
    duplicate_groups = []
    duplicate_files = []
    hash_groups = defaultdict(list)
    split_summary = {}

    # ==========================================
    # 5. KIỂM TRA DỮ LIỆU TỪNG SPLIT
    # ==========================================
    for split in SPLITS:
        image_dir = RAW / split / "images"
        label_dir = RAW / split / "labels"

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        labels = list(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        for stem in sorted(image_stems - label_stems):
            issues.append({
                "split": split,
                "file": stem,
                "issue": "missing_label",
                "details": "Ảnh không có file nhãn tương ứng"
            })

        for stem in sorted(label_stems - image_stems):
            issues.append({
                "split": split,
                "file": stem + ".txt",
                "issue": "orphan_label",
                "details": "File nhãn không có ảnh tương ứng"
            })

        empty_count = 0
        invalid_count = 0

        for img in images:
            # Kiểm tra ảnh có đọc được không
            try:
                with Image.open(img) as im:
                    im.verify()

                with Image.open(img) as im:
                    width, height = im.size

                if width <= 0 or height <= 0:
                    raise ValueError("Kích thước ảnh không hợp lệ")

            except Exception as e:
                issues.append({
                    "split": split,
                    "file": img.name,
                    "issue": "unreadable_image",
                    "details": str(e)
                })
                continue

            # Phát hiện ảnh trùng bằng SHA256
            sha = file_hash(img)
            hash_groups[sha].append({
                "split": split,
                "image": img,
                "label": label_dir / f"{img.stem}.txt"
            })

            label = label_dir / f"{img.stem}.txt"

            if not label.exists():
                continue

            content = label.read_text(
                encoding="utf-8", errors="replace"
            ).strip()

            if not content:
                empty_count += 1

                issues.append({
                    "split": split,
                    "file": label.name,
                    "issue": "empty_label",
                    "details": "File nhãn rỗng, cần kiểm tra ảnh"
                })
                continue

            for line_no, line in enumerate(content.splitlines(), 1):
                try:
                    parts = line.split()

                    if len(parts) != 5:
                        raise ValueError("Không đủ 5 cột YOLO")

                    class_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if not 0 <= class_id < NC:
                        raise ValueError("Class ID không hợp lệ")

                    if not all(0 <= v <= 1 for v in [x, y, w, h]):
                        raise ValueError("Tọa độ ngoài khoảng 0-1")

                    if w <= 0 or h <= 0:
                        raise ValueError("Chiều rộng hoặc chiều cao không hợp lệ")

                    if (
                        x - w / 2 < -1e-6
                        or y - h / 2 < -1e-6
                        or x + w / 2 > 1 + 1e-6
                        or y + h / 2 > 1 + 1e-6
                    ):
                        raise ValueError("Bounding box vượt khỏi ảnh")

                except Exception as e:
                    invalid_count += 1

                    issues.append({
                        "split": split,
                        "file": label.name,
                        "issue": "invalid_annotation",
                        "details": f"Dòng {line_no}: {e}"
                    })

        split_summary[split] = {
            "images": len(images),
            "labels": len(labels),
            "empty_labels": empty_count,
            "invalid_annotation_lines": invalid_count,
            "missing_labels": len(image_stems - label_stems),
            "orphan_labels": len(label_stems - image_stems)
        }

    # ==========================================
    # 6. PHÂN TÍCH NHÓM ẢNH TRÙNG
    # ==========================================
    duplicate_index = 0

    for sha, group in hash_groups.items():
        if len(group) < 2:
            continue

        duplicate_index += 1

        splits = sorted({item["split"] for item in group})
        duplicate_type = (
            "cross_split" if len(splits) > 1 else "within_split"
        )

        signatures = [
            normalized_label(item["label"]) for item in group
        ]

        annotation_agreement = len(set(signatures)) == 1

        duplicate_groups.append({
            "group_id": f"DUP_{duplicate_index:03d}",
            "sha256": sha,
            "duplicate_type": duplicate_type,
            "splits": ", ".join(splits),
            "file_count": len(group),
            "annotation_agreement": annotation_agreement,
            "files": " | ".join(
                f"{item['split']}/{item['image'].name}"
                for item in group
            )
        })

        for item in group:
            duplicate_files.append({
                "group_id": f"DUP_{duplicate_index:03d}",
                "split": item["split"],
                "image": item["image"].name,
                "label": item["label"].name,
                "label_content": normalized_label(item["label"]),
                "annotation_agreement": annotation_agreement
            })

        # ======================================
        # 7. TẠO ẢNH SO SÁNH BOUNDING BOX
        # ======================================
        tile_width = 520
        tile_height = 420
        columns = 2
        rows = (len(group) + columns - 1) // columns

        sheet = Image.new(
            "RGB",
            (tile_width * columns, tile_height * rows),
            "white"
        )

        draw_sheet = ImageDraw.Draw(sheet)

        for index, item in enumerate(group):
            with Image.open(item["image"]) as source:
                image = source.convert("RGB")

            label = item["label"]
            label_lines = []

            if label.exists():
                content = label.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()

                if content:
                    label_lines = content.splitlines()

            image.thumbnail((500, 350))

            x_tile = (index % columns) * tile_width
            y_tile = (index // columns) * tile_height

            header = f"{item['split']} | {item['image'].name[:48]}"
            draw_sheet.text(
                (x_tile + 10, y_tile + 8),
                header,
                fill="black"
            )

            x_offset = x_tile + 10
            y_offset = y_tile + 40

            sheet.paste(image, (x_offset, y_offset))

            draw = ImageDraw.Draw(sheet)

            for line in label_lines:
                parts = line.split()

                if len(parts) != 5:
                    continue

                try:
                    class_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])

                    left = x_offset + (cx - bw / 2) * image.width
                    top = y_offset + (cy - bh / 2) * image.height
                    right = x_offset + (cx + bw / 2) * image.width
                    bottom = y_offset + (cy + bh / 2) * image.height

                    draw.rectangle(
                        (left, top, right, bottom),
                        outline="red",
                        width=3
                    )
                    draw.text(
                        (left, max(y_offset, top - 15)),
                        f"Class {class_id}",
                        fill="red"
                    )

                except Exception:
                    continue

        review_path = FIGURES / f"duplicate_{duplicate_index:03d}.png"
        sheet.save(review_path)

    # ==========================================
    # 8. GHI KẾT QUẢ CSV
    # ==========================================
    save_csv(
        TABLES / "cleaning_audit.csv",
        issues,
        ["split", "file", "issue", "details"]
    )

    save_csv(
        TABLES / "duplicate_groups.csv",
        duplicate_groups,
        [
            "group_id", "sha256", "duplicate_type",
            "splits", "file_count",
            "annotation_agreement", "files"
        ]
    )

    save_csv(
        TABLES / "duplicate_files.csv",
        duplicate_files,
        [
            "group_id", "split", "image", "label",
            "label_content", "annotation_agreement"
        ]
    )

    # ==========================================
    # 9. GHI JSON TỔNG HỢP
    # ==========================================
    issue_counts = Counter(row["issue"] for row in issues)

    summary = {
        "source": "Raw Vietnamese Productions Classification",
        "splits": split_summary,
        "total_issues": len(issues),
        "issues_by_type": dict(issue_counts),
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_file_count": len(duplicate_files),
        "cross_split_duplicate_groups": sum(
            g["duplicate_type"] == "cross_split"
            for g in duplicate_groups
        ),
        "within_split_duplicate_groups": sum(
            g["duplicate_type"] == "within_split"
            for g in duplicate_groups
        ),
        "groups_with_different_annotations": sum(
            not g["annotation_agreement"]
            for g in duplicate_groups
        ),
        "raw_data_modified": False
    }

    summary_path = TABLES / "cleaning_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    # ==========================================
    # 10. GHI NHẬT KÝ
    # ==========================================
    log = [
        "DATA CLEANING AUDIT LOG",
        "Raw dataset được giữ nguyên, không xóa hoặc chỉnh sửa.",
        f"Tổng vấn đề phát hiện: {len(issues)}",
        f"Số nhóm ảnh trùng: {len(duplicate_groups)}",
        f"Số nhóm trùng giữa các split: {summary['cross_split_duplicate_groups']}",
        f"Số nhóm trùng trong cùng split: {summary['within_split_duplicate_groups']}",
        f"Số nhóm có annotation khác nhau: {summary['groups_with_different_annotations']}",
        "",
        "ISSUE COUNTS:"
    ]

    for issue, count in sorted(issue_counts.items()):
        log.append(f"{issue}: {count}")

    log.append("")
    log.append("SPLIT SUMMARY:")

    for split, values in split_summary.items():
        log.append(f"{split}: {values}")

    (LOGS / "02_data_cleaning.log").write_text(
        "\n".join(log), encoding="utf-8"
    )

    # ==========================================
    # 11. HIỂN THỊ KẾT QUẢ
    # ==========================================
    print("\n========== DATA CLEANING AUDIT ==========")

    for split, values in split_summary.items():
        print(f"\n{split.upper()}:")
        for key, value in values.items():
            print(f"  {key}: {value}")

    print("\nISSUES:")
    for issue, count in sorted(issue_counts.items()):
        print(f"  {issue}: {count}")

    print("\nDUPLICATES:")
    print("  Duplicate groups:", len(duplicate_groups))
    print("  Duplicate files:", len(duplicate_files))
    print("  Cross-split groups:", summary["cross_split_duplicate_groups"])
    print("  Within-split groups:", summary["within_split_duplicate_groups"])
    print("  Different annotations:", summary["groups_with_different_annotations"])

    print("\nKết quả được lưu tại:", OUT)
    print("Raw data modified:", False)
    print("=========================================")

def run_duplicate_annotation_comparison():
    """Original script 03: compare bounding boxes within exact duplicate groups."""
    from pathlib import Path
    from itertools import combinations
    from collections import defaultdict
    from PIL import Image
    import csv
    import json

    PROJECT = Path(__file__).resolve().parents[1]
    RAW = PROJECT / "dataset/raw/vietnamese_productions"
    TABLES = PROJECT / "reports/preprocessing/tables"
    LOGS = PROJECT / "reports/preprocessing/logs"

    TABLES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    with open(TABLES / "duplicate_files.csv", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))

    groups = defaultdict(list)
    for record in records:
        groups[record["group_id"]].append(record)


    def read_boxes(record):
        label_path = (
            RAW / record["split"] / "labels" / record["label"]
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        boxes = []

        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Nhãn không hợp lệ: {label_path}")

            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])

            boxes.append({
                "class_id": cls,
                "x1": x - w / 2,
                "y1": y - h / 2,
                "x2": x + w / 2,
                "y2": y + h / 2,
                "cx": x,
                "cy": y,
                "w": w,
                "h": h
            })

        return boxes


    def box_iou(a, b):
        ix1 = max(a["x1"], b["x1"])
        iy1 = max(a["y1"], b["y1"])
        ix2 = min(a["x2"], b["x2"])
        iy2 = min(a["y2"], b["y2"])

        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        intersection = iw * ih

        area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
        area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])

        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0


    results = []
    manual_review = []

    for group_id, items in sorted(groups.items()):
        if len(items) < 2:
            continue

        for a_record, b_record in combinations(items, 2):
            a_boxes = read_boxes(a_record)
            b_boxes = read_boxes(b_record)

            image_path = (
                RAW / a_record["split"] / "images" / a_record["image"]
            )

            with Image.open(image_path) as img:
                image_width, image_height = img.size

            if len(a_boxes) != 1 or len(b_boxes) != 1:
                manual_review.append(group_id)
                results.append({
                    "group_id": group_id,
                    "file_a": a_record["image"],
                    "file_b": b_record["image"],
                    "split_a": a_record["split"],
                    "split_b": b_record["split"],
                    "class_a": None,
                    "class_b": None,
                    "iou": None,
                    "center_shift_px": None,
                    "width_difference_px": None,
                    "height_difference_px": None,
                    "status": "MANUAL_REVIEW_MULTIPLE_BOXES"
                })
                continue

            a = a_boxes[0]
            b = b_boxes[0]

            iou = box_iou(a, b)

            center_shift = (
                ((a["cx"] - b["cx"]) * image_width) ** 2
                + ((a["cy"] - b["cy"]) * image_height) ** 2
            ) ** 0.5

            width_diff = abs(a["w"] - b["w"]) * image_width
            height_diff = abs(a["h"] - b["h"]) * image_height

            if a["class_id"] != b["class_id"]:
                status = "CLASS_MISMATCH"
            else:
                status = "SAME_CLASS_DIFFERENT_BOX"

            results.append({
                "group_id": group_id,
                "file_a": a_record["image"],
                "file_b": b_record["image"],
                "split_a": a_record["split"],
                "split_b": b_record["split"],
                "class_a": a["class_id"],
                "class_b": b["class_id"],
                "iou": round(iou, 4),
                "center_shift_px": round(center_shift, 2),
                "width_difference_px": round(width_diff, 2),
                "height_difference_px": round(height_diff, 2),
                "status": status
            })

    # Lưu CSV
    output = TABLES / "duplicate_annotation_comparison.csv"

    fields = [
        "group_id", "file_a", "file_b",
        "split_a", "split_b",
        "class_a", "class_b", "iou",
        "center_shift_px", "width_difference_px",
        "height_difference_px", "status"
    ]

    with open(output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # Lưu JSON tổng hợp
    summary = {
        "groups_examined": len(groups),
        "pairs_compared": len(results),
        "manual_review_groups": manual_review,
        "average_iou": (
            round(
                sum(r["iou"] for r in results if r["iou"] is not None)
                / sum(r["iou"] is not None for r in results),
                4
            )
            if any(r["iou"] is not None for r in results)
            else None
        ),
        "raw_data_modified": False
    }

    with open(
        TABLES / "duplicate_annotation_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    # Nhật ký
    lines = ["DUPLICATE ANNOTATION COMPARISON"]
    for row in results:
        lines.append(
            f"{row['group_id']}: "
            f"IoU={row['iou']}, "
            f"center_shift={row['center_shift_px']} px, "
            f"status={row['status']}"
        )

    (LOGS / "03_duplicate_annotation_comparison.log").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n===== ANNOTATION COMPARISON =====")
    print("Số nhóm:", len(groups))
    print("Số cặp đã so sánh:", len(results))
    print("Số nhóm cần xem thủ công:", len(manual_review))
    print("IoU trung bình:", summary["average_iou"])

    for row in results:
        print(
            f"\n{row['group_id']}: "
            f"IoU={row['iou']} | "
            f"Lệch tâm={row['center_shift_px']} px | "
            f"Class={row['class_a']}/{row['class_b']} | "
            f"{row['split_a']} -> {row['split_b']}"
        )

    print("\nCSV:", output)
    print("Raw data modified:", False)


def main():
    print("\n========== STAGE 1: DATASET AUDIT ==========")
    run_data_exploration()
    run_data_cleaning_audit()
    run_duplicate_annotation_comparison()
    print("\nStage 1 completed. Raw dataset was only read, not modified.")


if __name__ == "__main__":
    main()
