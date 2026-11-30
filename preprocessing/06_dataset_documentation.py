"""Consolidated preprocessing stage for SMART_RETAIL_AI.

Original processing logic is retained in isolated functions to avoid
variable collisions between the former standalone scripts.
"""
from pathlib import Path


# STAGE 6 — DATASET METADATA AND VISUAL EVIDENCE

def run_dataset_information():
    """Original script 13: compare Raw and final Dataset metadata."""
    from pathlib import Path
    from collections import Counter
    from statistics import mean, median
    from PIL import Image
    import csv
    import json
    import yaml

    # =====================================================
    # 1. PROJECT CONFIGURATION
    # =====================================================
    PROJECT = Path(__file__).resolve().parents[1]

    RAW = PROJECT / "dataset/raw/vietnamese_productions"
    FINAL = PROJECT / "dataset/processed/vietnamese_retail_stratified"

    OUT = PROJECT / "reports/preprocessing"
    TABLES = OUT / "tables"
    LOGS = OUT / "logs"
    DOCS = PROJECT / "docs"

    for folder in [TABLES, LOGS, DOCS]:
        folder.mkdir(parents=True, exist_ok=True)

    SPLITS = ["train", "valid", "test"]
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # =====================================================
    # 2. READ DATASET CONFIGURATION
    # =====================================================
    yaml_path = FINAL / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(yaml_path)

    with open(yaml_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    NC = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        CLASS_NAMES = {
            int(k): str(v) for k, v in raw_names.items()
        }
    else:
        CLASS_NAMES = {
            i: str(v) for i, v in enumerate(raw_names)
        }

    if len(CLASS_NAMES) != NC:
        raise ValueError("Số tên class không khớp với nc")

    # =====================================================
    # 3. UTILITY FUNCTIONS
    # =====================================================
    def save_csv(filename, rows):
        path = TABLES / filename

        if not rows:
            print("Không có dữ liệu để lưu:", filename)
            return

        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

        print("Đã lưu:", path)


    def get_label_statistics(label_path):
        object_counts = Counter()
        classes_in_image = set()

        if not label_path.exists():
            return object_counts, classes_in_image, 0

        content = label_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()

        if not content:
            return object_counts, classes_in_image, 0

        for line in content.splitlines():
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                cls = int(parts[0])
            except ValueError:
                continue

            if 0 <= cls < NC:
                object_counts[cls] += 1
                classes_in_image.add(cls)

        return object_counts, classes_in_image, len(content.splitlines())


    # =====================================================
    # 4. DATASET SCANNING FUNCTION
    # =====================================================
    def scan_dataset(root, dataset_name):
        split_rows = []
        format_counts = Counter()
        dimensions = []
        dimension_summaries = []

        class_image_counts = {
            split: Counter() for split in SPLITS
        }

        class_object_counts = {
            split: Counter() for split in SPLITS
        }

        total_images = 0
        total_objects = 0
        total_labels = 0
        unreadable_images = 0

        for split in SPLITS:
            image_dir = root / split / "images"
            label_dir = root / split / "labels"

            if not image_dir.exists() or not label_dir.exists():
                raise FileNotFoundError(
                    f"Thiếu thư mục {split}: {root}"
                )

            images = sorted(
                p for p in image_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in EXTENSIONS
            )

            labels = list(label_dir.glob("*.txt"))

            widths = []
            heights = []
            orientations = Counter()
            color_modes = Counter()
            split_formats = Counter()
            split_objects = 0

            for image_path in images:
                ext = image_path.suffix.lower()
                split_formats[ext] += 1
                format_counts[(dataset_name, split, ext)] += 1

                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                        color_mode = img.mode
                        img.verify()

                except Exception as e:
                    unreadable_images += 1
                    print("Ảnh không đọc được:", image_path, e)
                    continue

                if width > height:
                    orientation = "landscape"
                elif height > width:
                    orientation = "portrait"
                else:
                    orientation = "square"

                widths.append(width)
                heights.append(height)

                orientations[orientation] += 1
                color_modes[color_mode] += 1

                dimensions.append({
                    "dataset": dataset_name,
                    "split": split,
                    "image": image_path.name,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 4),
                    "format": ext,
                    "color_mode": color_mode,
                    "orientation": orientation
                })

                label_path = label_dir / f"{image_path.stem}.txt"

                object_counter, image_classes, _ = get_label_statistics(
                    label_path
                )

                for cls, count in object_counter.items():
                    class_object_counts[split][cls] += count
                    split_objects += count

                for cls in image_classes:
                    class_image_counts[split][cls] += 1

            total_images += len(images)
            total_labels += len(labels)
            total_objects += split_objects

            split_rows.append({
                "dataset": dataset_name,
                "split": split,
                "images": len(images),
                "labels": len(labels),
                "objects": split_objects,
                "classes_present": len(class_image_counts[split])
            })

            dimension_summaries.append({
                "dataset": dataset_name,
                "split": split,
                "images_readable": len(widths),
                "width_min": min(widths) if widths else 0,
                "width_median": median(widths) if widths else 0,
                "width_mean": round(mean(widths), 2) if widths else 0,
                "width_max": max(widths) if widths else 0,
                "height_min": min(heights) if heights else 0,
                "height_median": median(heights) if heights else 0,
                "height_mean": round(mean(heights), 2) if heights else 0,
                "height_max": max(heights) if heights else 0,
                "landscape": orientations["landscape"],
                "portrait": orientations["portrait"],
                "square": orientations["square"],
                "color_modes": json.dumps(dict(color_modes))
            })

        return {
            "split_rows": split_rows,
            "dimensions": dimensions,
            "dimension_summaries": dimension_summaries,
            "class_image_counts": class_image_counts,
            "class_object_counts": class_object_counts,
            "total_images": total_images,
            "total_labels": total_labels,
            "total_objects": total_objects,
            "unreadable_images": unreadable_images,
            "format_counts": format_counts
        }


    # =====================================================
    # 5. SCAN RAW AND FINAL DATASET
    # =====================================================
    print("\nĐang khảo sát dữ liệu RAW...")
    raw_stats = scan_dataset(RAW, "RAW")

    print("\nĐang khảo sát dữ liệu PROCESSED...")
    final_stats = scan_dataset(FINAL, "PROCESSED")

    # =====================================================
    # 6. EXPORT SPLIT INFORMATION
    # =====================================================
    split_rows = raw_stats["split_rows"] + final_stats["split_rows"]

    for row in split_rows:
        if row["dataset"] == "PROCESSED":
            row["percentage"] = round(
                row["images"] / final_stats["total_images"] * 100, 2
            )
        else:
            row["percentage"] = round(
                row["images"] / raw_stats["total_images"] * 100, 2
            )

    save_csv("dataset_split_information.csv", split_rows)

    # =====================================================
    # 7. EXPORT IMAGE FORMAT DISTRIBUTION
    # =====================================================
    format_counts = (
        raw_stats["format_counts"] + final_stats["format_counts"]
    )

    format_rows = []

    for (dataset, split, ext), count in sorted(format_counts.items()):
        format_rows.append({
            "dataset": dataset,
            "split": split,
            "image_format": ext,
            "image_count": count
        })

    save_csv("image_format_distribution.csv", format_rows)

    # =====================================================
    # 8. EXPORT IMAGE DIMENSION INFORMATION
    # =====================================================
    all_dimensions = (
        raw_stats["dimensions"] + final_stats["dimensions"]
    )

    save_csv("image_dimension_details.csv", all_dimensions)

    dimension_summary = (
        raw_stats["dimension_summaries"]
        + final_stats["dimension_summaries"]
    )

    save_csv("image_dimension_summary.csv", dimension_summary)

    # =====================================================
    # 9. EXPORT CLASS CATALOG (154 CLASSES)
    # =====================================================
    class_rows = []

    for cls in range(NC):
        row = {
            "class_id": cls,
            "class_name": CLASS_NAMES[cls]
        }

        for split in SPLITS:
            row[f"raw_{split}_images"] = (
                raw_stats["class_image_counts"][split][cls]
            )
            row[f"raw_{split}_objects"] = (
                raw_stats["class_object_counts"][split][cls]
            )

            row[f"processed_{split}_images"] = (
                final_stats["class_image_counts"][split][cls]
            )
            row[f"processed_{split}_objects"] = (
                final_stats["class_object_counts"][split][cls]
            )

        row["processed_total_objects"] = sum(
            final_stats["class_object_counts"][s][cls]
            for s in SPLITS
        )

        class_rows.append(row)

    save_csv("dataset_class_catalog.csv", class_rows)

    # =====================================================
    # 10. SOURCE INFORMATION AND LICENSE DOCUMENTATION
    # =====================================================
    source_file = DOCS / "dataset_source_information.txt"

    metadata = [
        "DATASET SOURCE INFORMATION",
        "=" * 60,
        f"Dataset directory: {RAW}",
        "",
        "Dataset ZIP files:"
    ]

    zip_files = sorted(RAW.glob("*.zip"))

    for archive in zip_files:
        metadata.append(
            f"- {archive.name} | "
            f"{archive.stat().st_size / (1024 * 1024):.2f} MB"
        )

    if not zip_files:
        metadata.append("- Không tìm thấy ZIP trực tiếp trong thư mục RAW.")

    for readme_name in ["README.dataset.txt", "README.roboflow.txt"]:
        readme = RAW / readme_name

        metadata += [
            "",
            "=" * 60,
            f"CONTENT FROM {readme_name}",
            "=" * 60
        ]

        if readme.exists():
            metadata.append(
                readme.read_text(
                    encoding="utf-8", errors="replace"
                )
            )
        else:
            metadata.append("Không tìm thấy file README.")

    source_file.write_text(
        "\n".join(metadata),
        encoding="utf-8"
    )

    print("Đã lưu thông tin nguồn:", source_file)

    # =====================================================
    # 11. CREATE DATASET INFORMATION JSON
    # =====================================================
    final_split = {
        row["split"]: row["images"]
        for row in final_stats["split_rows"]
    }

    final_objects = {
        row["split"]: row["objects"]
        for row in final_stats["split_rows"]
    }

    dataset_information = {
        "dataset_name": "Vietnamese Productions Classification",
        "project_name": "SMART_RETAIL_AI",
        "number_of_classes": NC,
        "class_names": CLASS_NAMES,
        "raw": {
            "images": raw_stats["total_images"],
            "labels": raw_stats["total_labels"],
            "objects": raw_stats["total_objects"],
            "unreadable_images": raw_stats["unreadable_images"]
        },
        "processed": {
            "images": final_stats["total_images"],
            "labels": final_stats["total_labels"],
            "objects": final_stats["total_objects"],
            "splits": final_split,
            "objects_by_split": final_objects,
            "percentages": {
                split: round(
                    final_split[split] /
                    final_stats["total_images"] * 100, 2
                )
                for split in SPLITS
            }
        },
        "image_formats": [
            {
                "dataset": dataset,
                "split": split,
                "format": ext,
                "count": count
            }
            for (dataset, split, ext), count
            in sorted(format_counts.items())
        ],
        "dimension_summary": dimension_summary
    }

    json_path = TABLES / "dataset_information.json"

    json_path.write_text(
        json.dumps(
            dataset_information,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    # =====================================================
    # 12. CREATE A REPORT
    # =====================================================
    report = [
        "# DATASET INFORMATION REPORT",
        "",
        "## 1. Dataset source",
        "- Dataset: Vietnamese Productions Classification",
        "- Source directory: dataset/raw/vietnamese_productions",
        "- Detailed source documentation: docs/dataset_source_information.txt",
        "- The original ZIP and README documentation are retained.",
        "",
        "## 2. Dataset overview",
        f"- Number of classes: {NC}",
        f"- Original images: {raw_stats['total_images']}",
        f"- Processed images: {final_stats['total_images']}",
        f"- Processed bounding boxes: {final_stats['total_objects']}",
        "",
        "## 3. Train / Validation / Test distribution",
        "| Split | Images | Objects | Percentage |",
        "|---|---:|---:|---:|"
    ]

    for split in SPLITS:
        percentage = round(
            final_split[split] / final_stats["total_images"] * 100, 2
        )

        report.append(
            f"| {split.capitalize()} | {final_split[split]} "
            f"| {final_objects[split]} | {percentage}% |"
        )

    report += [
        "",
        "## 4. Image format",
        "| Dataset | Split | Format | Number of images |",
        "|---|---|---|---:|"
    ]

    for row in format_rows:
        report.append(
            f"| {row['dataset']} | {row['split']} "
            f"| {row['image_format']} | {row['image_count']} |"
        )

    report += [
        "",
        "## 5. Image dimensions",
        "| Dataset | Split | Width min–max | Height min–max |",
        "|---|---|---|---|"
    ]

    for row in dimension_summary:
        report.append(
            f"| {row['dataset']} | {row['split']} "
            f"| {row['width_min']}–{row['width_max']} "
            f"| {row['height_min']}–{row['height_max']} |"
        )

    report += [
        "",
        "## 6. Image orientation",
        "| Dataset | Split | Landscape | Portrait | Square |",
        "|---|---|---:|---:|---:|"
    ]

    for row in dimension_summary:
        report.append(
            f"| {row['dataset']} | {row['split']} "
            f"| {row['landscape']} | {row['portrait']} "
            f"| {row['square']} |"
        )

    report += [
        "",
        "## 7. Class information",
        f"- There are {NC} class IDs.",
        "- Class IDs and names are preserved from data.yaml.",
        "- Full class catalog: tables/dataset_class_catalog.csv",
        "",
        "## 8. Image size and color mode",
        "- Full image-level dimensions: tables/image_dimension_details.csv",
        "- Dimension summary: tables/image_dimension_summary.csv",
        "",
        "## 9. Reproducibility",
        "- Dataset split and class distribution were exported to CSV/JSON.",
        "- Source ZIP and README files are retained.",
        "- Full data preparation logs are stored in reports/preprocessing/logs.",
        "",
        "## 10. Dataset limitations",
        "- Some classes have very few training samples.",
        "- Class ID 153 (poca) has no Train or Validation sample.",
        "- The original Test split has a different object-count distribution.",
        "- Image dimensions and file formats are reported from actual files."
    ]

    report_path = OUT / "13_dataset_information_report.md"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # =====================================================
    # 13. LOG FILE
    # =====================================================
    log = [
        "DATASET INFORMATION GENERATION LOG",
        f"Raw images: {raw_stats['total_images']}",
        f"Raw objects: {raw_stats['total_objects']}",
        f"Processed images: {final_stats['total_images']}",
        f"Processed objects: {final_stats['total_objects']}",
        f"Number of classes: {NC}",
        f"Raw unreadable images: {raw_stats['unreadable_images']}",
        f"Processed unreadable images: {final_stats['unreadable_images']}",
        "",
        "PROCESSED SPLIT DISTRIBUTION:"
    ]

    for split in SPLITS:
        log.append(
            f"{split}: {final_split[split]} images, "
            f"{final_objects[split]} objects, "
            f"{round(final_split[split] / final_stats['total_images'] * 100, 2)}%"
        )

    (LOGS / "13_dataset_information.log").write_text(
        "\n".join(log),
        encoding="utf-8"
    )

    # =====================================================
    # 14. DISPLAY SUMMARY
    # =====================================================
    print("\n========== DATASET INFORMATION COMPLETED ==========")

    print("\nRAW DATASET")
    print("Images:", raw_stats["total_images"])
    print("Objects:", raw_stats["total_objects"])

    print("\nPROCESSED DATASET")
    print("Images:", final_stats["total_images"])
    print("Labels:", final_stats["total_labels"])
    print("Bounding boxes:", final_stats["total_objects"])
    print("Classes:", NC)

    print("\nSPLIT DISTRIBUTION")

    for split in SPLITS:
        count = final_split[split]
        ratio = count / final_stats["total_images"] * 100

        print(
            f"{split.upper()}: {count} images | "
            f"{final_objects[split]} objects | {ratio:.2f}%"
        )

    print("\nUnreadable images:")
    print("Raw:", raw_stats["unreadable_images"])
    print("Processed:", final_stats["unreadable_images"])

    print("\nMAIN REPORT:", report_path)
    print("CLASS CATALOG:", TABLES / "dataset_class_catalog.csv")
    print("FORMAT CSV:", TABLES / "image_format_distribution.csv")
    print("DIMENSION CSV:", TABLES / "image_dimension_summary.csv")
    print("SOURCE DOCUMENTATION:", source_file)

    print("====================================================")

def run_dataset_visual_evidence():
    """Original script 14: create split samples and the per-class gallery."""
    from pathlib import Path
    from collections import defaultdict
    from PIL import Image, ImageDraw, ImageOps
    import random
    import csv
    import yaml
    import json

    # ==========================================
    # 1. CONFIGURATION
    # ==========================================
    PROJECT = Path(__file__).resolve().parents[1]

    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"
    OUT = PROJECT / "reports/dataset_visual_evidence"

    OUT.mkdir(parents=True, exist_ok=True)

    SEED = 42
    SAMPLES_PER_SPLIT = 12

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rng = random.Random(SEED)

    # ==========================================
    # 2. READ DATASET CONFIGURATION
    # ==========================================
    yaml_path = DATA / "data.yaml"

    with open(yaml_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    NC = int(config["nc"])

    raw_names = config["names"]

    if isinstance(raw_names, dict):
        CLASS_NAMES = {
            int(k): str(v) for k, v in raw_names.items()
        }
    else:
        CLASS_NAMES = {
            i: str(v) for i, v in enumerate(raw_names)
        }

    if len(CLASS_NAMES) != NC:
        raise ValueError("Class names không khớp với nc")

    # ==========================================
    # 3. IMAGE AND LABEL FUNCTIONS
    # ==========================================
    def read_boxes(label_path):
        boxes = []

        content = label_path.read_text(
            encoding="utf-8"
        ).strip()

        for line in content.splitlines():
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Annotation sai: {label_path}")

            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            if not 0 <= cls < NC:
                raise ValueError(f"Class ID sai: {label_path}")

            boxes.append({
                "class_id": cls,
                "cx": cx,
                "cy": cy,
                "width": bw,
                "height": bh
            })

        return boxes


    def draw_annotations(image_path, boxes, target_class=None):
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        width, height = image.size

        for box in boxes:
            cls = box["class_id"]

            if target_class is not None and cls != target_class:
                continue

            cx = box["cx"]
            cy = box["cy"]
            bw = box["width"]
            bh = box["height"]

            x1 = max(0, int((cx - bw / 2) * width))
            y1 = max(0, int((cy - bh / 2) * height))
            x2 = min(width - 1, int((cx + bw / 2) * width))
            y2 = min(height - 1, int((cy + bh / 2) * height))

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=max(2, width // 300)
            )

            class_text = f"ID {cls}: {CLASS_NAMES[cls]}"

            text_y = max(0, y1 - 18)

            draw.text(
                (x1, text_y),
                class_text,
                fill="red",
                stroke_width=1,
                stroke_fill="white"
            )

        return image


    # ==========================================
    # 4. CREATE CONTACT SHEET
    # ==========================================
    def create_contact_sheet(items, output_path, columns,
                             tile_width, tile_height, title):

        header_height = 45
        rows = (len(items) + columns - 1) // columns

        sheet = Image.new(
            "RGB",
            (
                columns * tile_width,
                header_height + rows * tile_height
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)
        draw.text((15, 12), title, fill="black")

        for index, item in enumerate(items):
            col = index % columns
            row = index // columns

            x = col * tile_width
            y = header_height + row * tile_height

            draw.text(
                (x + 7, y + 5),
                item["heading"][:48],
                fill="black"
            )

            draw.text(
                (x + 7, y + 23),
                item["subtitle"][:55],
                fill="gray"
            )

            canvas = item["image"]
            thumb = ImageOps.contain(
                canvas,
                (
                    tile_width - 16,
                    tile_height - 55
                ),
                method=Image.Resampling.LANCZOS
            )

            px = x + (tile_width - thumb.width) // 2
            py = y + 48 + (
                tile_height - 55 - thumb.height
            ) // 2

            sheet.paste(thumb, (px, py))

            draw.rectangle(
                (x, y, x + tile_width - 1, y + tile_height - 1),
                outline="#BBBBBB",
                width=1
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output_path, quality=95)

        print("Đã tạo:", output_path.name)


    # ==========================================
    # 5. GENERATE TRAIN / VALID / TEST EXAMPLES
    # ==========================================
    manifest = []
    all_candidates = {}

    for split in ["train", "valid", "test"]:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"

        candidates = []

        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in EXTENSIONS:
                continue

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            boxes = read_boxes(label_path)

            if not boxes:
                continue

            candidates.append({
                "image_path": image_path,
                "label_path": label_path,
                "boxes": boxes,
                "split": split
            })

        if len(candidates) < SAMPLES_PER_SPLIT:
            raise ValueError(f"Không đủ ảnh minh họa trong {split}")

        selected = sorted(
            rng.sample(candidates, SAMPLES_PER_SPLIT),
            key=lambda item: item["image_path"].name
        )

        all_candidates[split] = candidates

        visual_items = []

        for index, item in enumerate(selected, 1):
            image = draw_annotations(
                item["image_path"],
                item["boxes"]
            )

            name = item["image_path"].name

            visual_items.append({
                "image": image,
                "heading": f"Sample {index:02d} | {split.upper()}",
                "subtitle": (
                    f"{len(item['boxes'])} objects | "
                    f"{name}"
                )
            })

            manifest.append({
                "evidence_type": "split_sample",
                "split": split,
                "class_id": "",
                "class_name": "",
                "image": name,
                "label": item["label_path"].name,
                "objects": len(item["boxes"])
            })

        output_file = OUT / f"{len(manifest):02d}_{split}_samples.png"

        # Đặt tên file cố định
        output_file = OUT / {
            "train": "01_train_samples.png",
            "valid": "02_validation_samples.png",
            "test": "03_test_samples.png"
        }[split]

        create_contact_sheet(
            visual_items,
            output_file,
            columns=3,
            tile_width=440,
            tile_height=350,
            title=f"REAL DATASET EXAMPLES - {split.upper()}"
        )


    # ==========================================
    # 6. BUILD CLASS IMAGE GALLERY
    # ==========================================
    class_candidates = defaultdict(list)

    for split in ["train", "valid", "test"]:
        for item in all_candidates[split]:
            for cls in set(
                box["class_id"] for box in item["boxes"]
            ):
                class_candidates[cls].append(item)

    gallery_items = []
    missing_classes = []

    for cls in range(NC):
        candidates = class_candidates[cls]

        if not candidates:
            missing_classes.append(cls)
            continue

        # Ưu tiên ảnh Train, sau đó Validation, cuối cùng Test
        preferred = []

        for split in ["train", "valid", "test"]:
            preferred = [
                item for item in candidates
                if item["split"] == split
            ]

            if preferred:
                break

        representative = rng.choice(preferred)

        image = draw_annotations(
            representative["image_path"],
            representative["boxes"],
            target_class=cls
        )

        gallery_items.append({
            "class_id": cls,
            "class_name": CLASS_NAMES[cls],
            "split": representative["split"],
            "image_path": representative["image_path"],
            "label_path": representative["label_path"],
            "image": image
        })

        manifest.append({
            "evidence_type": "class_gallery",
            "split": representative["split"],
            "class_id": cls,
            "class_name": CLASS_NAMES[cls],
            "image": representative["image_path"].name,
            "label": representative["label_path"].name,
            "objects": sum(
                1 for box in representative["boxes"]
                if box["class_id"] == cls
            )
        })

    # ==========================================
    # 7. CREATE 4 GALLERY PAGES
    # ==========================================
    page_size = 40

    for page_index, start in enumerate(
        range(0, NC, page_size), 1
    ):
        page_items = gallery_items[start:start + page_size]

        visual_items = []

        for item in page_items:
            visual_items.append({
                "image": item["image"],
                "heading": (
                    f"ID {item['class_id']} | "
                    f"{item['class_name']}"
                ),
                "subtitle": (
                    f"Source split: {item['split']} | "
                    f"{item['image_path'].name}"
                )
            })

        output_path = OUT / (
            f"{page_index + 3:02d}_class_gallery_"
            f"{page_index:02d}.png"
        )

        create_contact_sheet(
            visual_items,
            output_path,
            columns=5,
            tile_width=270,
            tile_height=210,
            title=(
                f"PRODUCT CLASS GALLERY | "
                f"CLASSES {start}–{min(start + page_size - 1, NC - 1)}"
            )
        )


    # ==========================================
    # 8. EXPORT IMAGE EVIDENCE MANIFEST
    # ==========================================
    manifest_path = OUT / "dataset_visual_evidence_manifest.csv"

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(manifest[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest)


    # ==========================================
    # 9. SUMMARY JSON AND REPORT
    # ==========================================
    summary = {
        "dataset": "Vietnamese Productions Classification",
        "number_of_classes": NC,
        "split_sample_images": SAMPLES_PER_SPLIT,
        "split_samples": {
            "train": SAMPLES_PER_SPLIT,
            "valid": SAMPLES_PER_SPLIT,
            "test": SAMPLES_PER_SPLIT
        },
        "class_gallery_images": len(gallery_items),
        "classes_without_image": missing_classes,
        "total_visual_examples": (
            3 * SAMPLES_PER_SPLIT + len(gallery_items)
        ),
        "random_seed": SEED,
        "source": "Actual processed dataset with YOLO annotations"
    }

    (OUT / "dataset_visual_evidence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    report = [
        "# DATASET VISUAL EVIDENCE",
        "",
        "## 1. Dataset source",
        "Các hình minh chứng được tạo trực tiếp từ dataset đã xử lý.",
        "Không sử dụng hình ảnh minh họa bên ngoài.",
        "",
        "## 2. Split samples",
        "- 01_train_samples.png",
        "- 02_validation_samples.png",
        "- 03_test_samples.png",
        "",
        "Mỗi hình gồm 12 ảnh thực tế, có bounding box và class name.",
        "",
        "## 3. Product class gallery"
    ]

    for i in range(1, 5):
        report.append(f"- {i+3:02d}_class_gallery_{i:02d}.png")

    report += [
        "",
        f"## 4. Class coverage",
        f"- Declared classes: {NC}",
        f"- Gallery classes found: {len(gallery_items)}",
        f"- Classes without images: {missing_classes}",
        "",
        "## 5. Reproducibility",
        f"- Random seed: {SEED}",
        "- Image files and annotations are read only.",
        "- Original dataset was not modified.",
        "- Source file list is recorded in dataset_visual_evidence_manifest.csv."
    ]

    (OUT / "dataset_visual_evidence_report.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n===== DATASET VISUAL EVIDENCE COMPLETED =====")
    print("Number of classes:", NC)
    print("Train examples:", SAMPLES_PER_SPLIT)
    print("Validation examples:", SAMPLES_PER_SPLIT)
    print("Test examples:", SAMPLES_PER_SPLIT)
    print("Class gallery:", len(gallery_items))
    print("Classes without images:", missing_classes)
    print("Total visual examples:", summary["total_visual_examples"])
    print("Manifest:", manifest_path)
    print("Report:", OUT / "dataset_visual_evidence_report.md")
    print("Output directory:", OUT)
    print("Original dataset modified: False")
    print("============================================")


def main():
    print("\n========== STAGE 6: DATASET DOCUMENTATION ==========")
    run_dataset_information()
    run_dataset_visual_evidence()
    print("\nStage 6 completed.")


if __name__ == "__main__":
    main()
