"""Consolidated preprocessing stage for SMART_RETAIL_AI.

Original processing logic is retained in isolated functions to avoid
variable collisions between the former standalone scripts.
"""
from pathlib import Path


# STAGE 5 — AUGMENTATION AND ANNOTATION QUALITY CHECK

def run_augmentation_experiment():
    """Original script 11: generate four experimental variants for 12 samples."""
    from pathlib import Path
    from collections import defaultdict
    from PIL import Image, ImageDraw
    import cv2
    import numpy as np
    import random
    import csv
    import json

    # ==========================================
    # 1. CONFIGURATION
    # ==========================================
    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"

    OUT = PROJECT / "reports/preprocessing"
    TABLES = OUT / "tables"
    FIGURES = OUT / "figures/data_augmentation"
    LOGS = OUT / "logs"

    for folder in [TABLES, FIGURES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    SEED = 42
    SAMPLES_PER_GROUP = 4
    rng = random.Random(SEED)

    # ==========================================
    # 2. YOLO LABEL FUNCTIONS
    # ==========================================
    def read_labels(path):
        boxes = []

        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label: {path}")

            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            boxes.append((cls, cx, cy, bw, bh))

        return boxes


    def write_labels(path, boxes):
        with open(path, "w", encoding="utf-8") as f:
            for cls, cx, cy, bw, bh in boxes:
                f.write(
                    f"{cls} {cx:.8f} {cy:.8f} "
                    f"{bw:.8f} {bh:.8f}\n"
                )


    def draw_boxes(image, boxes):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)

        h, w = image.shape[:2]

        for cls, cx, cy, bw, bh in boxes:
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=3
            )
            draw.text(
                (x1, max(0, y1 - 15)),
                f"Class {cls}",
                fill="red"
            )

        return canvas


    # ==========================================
    # 3. AUGMENTATION METHODS
    # ==========================================
    def brightness_contrast(image):
        return cv2.convertScaleAbs(
            image,
            alpha=1.10,
            beta=8
        )


    def hsv_jitter(image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)

        hsv[:, :, 0] = (hsv[:, :, 0] + 3) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.10, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.05, 0, 255)

        return cv2.cvtColor(
            hsv.astype(np.uint8),
            cv2.COLOR_HSV2BGR
        )


    def geometric_transform(image, boxes, angle, scale, tx_ratio, ty_ratio):
        h, w = image.shape[:2]

        matrix = cv2.getRotationMatrix2D(
            (w / 2, h / 2),
            angle,
            scale
        )

        matrix[0, 2] += tx_ratio * w
        matrix[1, 2] += ty_ratio * h

        transformed = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114)
        )

        new_boxes = []

        for cls, cx, cy, bw, bh in boxes:
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h

            corners = np.array([
                [x1, y1, 1],
                [x2, y1, 1],
                [x2, y2, 1],
                [x1, y2, 1]
            ], dtype=np.float32)

            new_corners = corners @ matrix.T

            nx1 = float(np.min(new_corners[:, 0]))
            ny1 = float(np.min(new_corners[:, 1]))
            nx2 = float(np.max(new_corners[:, 0]))
            ny2 = float(np.max(new_corners[:, 1]))

            original_area = max(
                0, nx2 - nx1
            ) * max(0, ny2 - ny1)

            # Clip box vào phạm vi ảnh
            cx1 = max(0.0, nx1)
            cy1 = max(0.0, ny1)
            cx2 = min(float(w), nx2)
            cy2 = min(float(h), ny2)

            clipped_area = max(0, cx2 - cx1) * max(0, cy2 - cy1)

            if original_area <= 0:
                continue

            # Loại box bị cắt quá nhiều
            visibility = clipped_area / original_area

            if clipped_area <= 0 or visibility < 0.50:
                continue

            new_cx = (cx1 + cx2) / 2 / w
            new_cy = (cy1 + cy2) / 2 / h
            new_bw = (cx2 - cx1) / w
            new_bh = (cy2 - cy1) / h

            if new_bw > 0 and new_bh > 0:
                new_boxes.append(
                    (cls, new_cx, new_cy, new_bw, new_bh)
                )

        return transformed, new_boxes


    # ==========================================
    # 4. SELECT 12 IMAGES BY BRIGHTNESS
    # ==========================================
    image_dir = DATA / "train/images"
    label_dir = DATA / "train/labels"

    candidates = []

    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        boxes = read_labels(label_path)

        if not boxes:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        candidates.append({
            "image": image_path,
            "label": label_path,
            "boxes": boxes,
            "brightness": float(np.mean(gray))
        })

    if len(candidates) < 60:
        raise RuntimeError("Không đủ ảnh hợp lệ.")

    candidates.sort(key=lambda x: x["brightness"])

    groups = {
        "low_relative_brightness": candidates[:len(candidates)//3],
        "medium_relative_brightness": candidates[
            len(candidates)//3:2*len(candidates)//3
        ],
        "high_relative_brightness": candidates[
            2*len(candidates)//3:
        ]
    }

    selected = []

    for group, items in groups.items():
        sample = rng.sample(items, SAMPLES_PER_GROUP)

        for item in sample:
            selected.append({
                **item,
                "brightness_group": group
            })

    print("Số ảnh được chọn:", len(selected))

    # ==========================================
    # 5. RUN AUGMENTATION
    # ==========================================
    methods = [
        "original",
        "brightness_contrast",
        "hsv_jitter",
        "rotation_scale_translation"
    ]

    rows = []
    visual_items = defaultdict(list)

    for index, item in enumerate(selected, 1):
        image_path = item["image"]
        source_image = cv2.imread(str(image_path))
        source_boxes = item["boxes"]

        h, w = source_image.shape[:2]

        sample_id = f"sample_{index:02d}"
        output_dir = FIGURES / sample_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Tham số hình học cố định theo seed
        angle = rng.uniform(-5, 5)
        scale = rng.uniform(0.95, 1.05)
        tx = rng.uniform(-0.02, 0.02)
        ty = rng.uniform(-0.02, 0.02)

        transformations = {
            "original": (
                source_image.copy(),
                source_boxes,
                {"angle": 0, "scale": 1, "tx": 0, "ty": 0}
            ),
            "brightness_contrast": (
                brightness_contrast(source_image),
                source_boxes,
                {"alpha": 1.10, "beta": 8}
            ),
            "hsv_jitter": (
                hsv_jitter(source_image),
                source_boxes,
                {"hue_shift": 3, "saturation": 1.10, "value": 1.05}
            ),
            "rotation_scale_translation": geometric_transform(
                source_image,
                source_boxes,
                angle,
                scale,
                tx,
                ty
            ) + ({
                "angle": round(angle, 3),
                "scale": round(scale, 4),
                "tx_ratio": round(tx, 4),
                "ty_ratio": round(ty, 4)
            },)
        }

        for method in methods:
            transformed, boxes, parameters = transformations[method]

            if transformed.shape[:2] != (h, w):
                raise RuntimeError("Kích thước ảnh không được bảo toàn.")

            image_output = output_dir / f"{method}.jpg"
            label_output = output_dir / f"{method}.txt"

            cv2.imwrite(str(image_output), transformed)
            write_labels(label_output, boxes)

            annotated = draw_boxes(transformed, boxes)

            visual_items[item["brightness_group"]].append({
                "sample_id": sample_id,
                "method": method,
                "image": annotated
            })

            rows.append({
                "sample_id": sample_id,
                "source_image": image_path.name,
                "brightness_group": item["brightness_group"],
                "method": method,
                "width": w,
                "height": h,
                "boxes_before": len(source_boxes),
                "boxes_after": len(boxes),
                "parameters": json.dumps(parameters),
                "output_image": str(image_output.relative_to(PROJECT)),
                "output_label": str(label_output.relative_to(PROJECT))
            })

    # ==========================================
    # 6. EXPORT CSV
    # ==========================================
    csv_path = TABLES / "augmentation_experiment.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ==========================================
    # 7. CREATE COMPARISON SHEETS
    # ==========================================
    for group, items in visual_items.items():
        sample_ids = sorted({x["sample_id"] for x in items})

        tile_w = 320
        tile_h = 250
        header_h = 28

        sheet = Image.new(
            "RGB",
            (
                tile_w * 4,
                (tile_h + header_h) * len(sample_ids)
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for row_index, sample_id in enumerate(sample_ids):
            for col_index, method in enumerate(methods):
                item = next(
                    x for x in items
                    if x["sample_id"] == sample_id
                    and x["method"] == method
                )

                x = col_index * tile_w
                y = row_index * (tile_h + header_h)

                draw.text(
                    (x + 5, y + 5),
                    f"{sample_id} | {method}",
                    fill="black"
                )

                thumb = item["image"].copy()
                thumb.thumbnail((tile_w - 10, tile_h - 5))

                px = x + (tile_w - thumb.width) // 2
                py = y + header_h + (tile_h - thumb.height) // 2

                sheet.paste(thumb, (px, py))

        sheet.save(FIGURES / f"{group}_augmentation.png")

    # ==========================================
    # 8. SUMMARY AND REPORT
    # ==========================================
    summary = {
        "sample_count": len(selected),
        "generated_versions": len(rows),
        "methods": methods,
        "samples_per_brightness_group": SAMPLES_PER_GROUP,
        "seed": SEED,
        "annotations_transformed_with_geometry": True,
        "full_dataset_modified": False,
        "original_dataset_modified": False
    }

    json_path = TABLES / "augmentation_summary.json"

    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    report = [
        "# DATA AUGMENTATION EXPERIMENT",
        "",
        "## 1. Experimental design",
        "- 12 images from the cleaned training set.",
        "- 4 images per relative brightness group.",
        "- Fixed random seed: 42.",
        "- 4 versions per source image.",
        "",
        "## 2. Augmentation methods",
        "- Original image.",
        "- Brightness and contrast: alpha=1.10, beta=8.",
        "- HSV jitter: hue +3, saturation x1.10, value x1.05.",
        "- Rotation, scale and translation: rotation ±5 degrees, "
        "scale 0.95–1.05, translation ±2%.",
        "",
        "## 3. Bounding box handling",
        "- Photometric transformations preserve original bounding boxes.",
        "- Geometric transformation maps all four box corners.",
        "- Boxes are clipped to image boundaries.",
        "- Boxes with less than 50% remaining visible area are removed.",
        "",
        "## 4. Results",
        f"- Source images: {len(selected)}",
        f"- Generated versions: {len(rows)}",
        f"- Methods: {len(methods)}",
        "",
        "## 5. Visual comparisons",
        "- low_relative_brightness_augmentation.png",
        "- medium_relative_brightness_augmentation.png",
        "- high_relative_brightness_augmentation.png",
        "",
        "## 6. Limitations",
        "- This is a visual augmentation experiment, not model evaluation.",
        "- The original training dataset is not modified.",
        "- Detection performance must be evaluated separately using YOLO."
    ]

    report_path = OUT / "11_data_augmentation_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    log_path = LOGS / "11_data_augmentation.log"
    log_path.write_text(
        "\n".join([
            "DATA AUGMENTATION LOG",
            f"Samples: {len(selected)}",
            f"Generated versions: {len(rows)}",
            f"Methods: {methods}",
            "Original dataset modified: False",
            "Annotations transformed consistently: True"
        ]),
        encoding="utf-8"
    )

    print("\n===== DATA AUGMENTATION COMPLETED =====")
    print("Source images:", len(selected))
    print("Generated versions:", len(rows))
    print("Methods:", len(methods))
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("Report:", report_path)
    print("Figures:", FIGURES)
    print("Original dataset modified: False")
    print("======================================")

def run_augmentation_validation():
    """Original script 12: verify image readability and YOLO labels."""
    from pathlib import Path
    from collections import Counter
    from PIL import Image
    import csv
    import json
    import yaml

    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"
    OUT = PROJECT / "reports/preprocessing"

    TABLES = OUT / "tables"
    LOGS = OUT / "logs"

    csv_path = TABLES / "augmentation_experiment.csv"

    with open(DATA / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    nc = int(config["nc"])

    with open(csv_path, encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))

    methods = [
        "original",
        "brightness_contrast",
        "hsv_jitter",
        "rotation_scale_translation"
    ]

    results = []
    errors = []
    warnings = []
    summary_by_method = Counter()

    def read_boxes(path):
        boxes = []

        if not path.exists():
            raise FileNotFoundError(path)

        for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Dòng {line_no}: sai định dạng")

            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])

            if not 0 <= cls < nc:
                raise ValueError(f"Dòng {line_no}: class ID sai")

            if not all(0 <= v <= 1 for v in [x, y, w, h]):
                raise ValueError(f"Dòng {line_no}: tọa độ ngoài [0,1]")

            if w <= 0 or h <= 0:
                raise ValueError(f"Dòng {line_no}: box không hợp lệ")

            if (
                x - w/2 < -1e-6 or y - h/2 < -1e-6
                or x + w/2 > 1 + 1e-6
                or y + h/2 > 1 + 1e-6
            ):
                raise ValueError(f"Dòng {line_no}: box vượt khỏi ảnh")

            boxes.append((cls, x, y, w, h))

        return boxes


    for row in records:
        sample_id = row["sample_id"]
        method = row["method"]
        source_name = row["source_image"]

        folder = (
            OUT / "figures/data_augmentation" / sample_id
        )

        image_path = folder / f"{method}.jpg"
        label_path = folder / f"{method}.txt"

        source_image = DATA / "train/images" / source_name
        source_label = DATA / "train/labels" / (
            Path(source_name).stem + ".txt"
        )

        status = "PASS"
        messages = []

        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                width, height = image.size

            with Image.open(source_image) as image:
                source_width, source_height = image.size

            boxes = read_boxes(label_path)
            original_boxes = read_boxes(source_label)

            if (width, height) != (source_width, source_height):
                status = "FAIL"
                messages.append("Image dimensions changed")

            if len(boxes) != int(row["boxes_after"]):
                status = "FAIL"
                messages.append("Box count differs from CSV")

            if len(original_boxes) != int(row["boxes_before"]):
                status = "FAIL"
                messages.append("Original box count mismatch")

            # Photometric transformations must preserve annotation
            if method in ["original", "brightness_contrast", "hsv_jitter"]:
                if len(boxes) != len(original_boxes):
                    status = "FAIL"
                    messages.append("Photometric box count changed")
                else:
                    for old, new in zip(original_boxes, boxes):
                        if old[0] != new[0] or any(
                            abs(a - b) > 1e-7
                            for a, b in zip(old[1:], new[1:])
                        ):
                            status = "FAIL"
                            messages.append(
                                "Photometric transformation changed coordinates"
                            )
                            break

            # Geometry transformation may remove boxes that are mostly cropped
            if method == "rotation_scale_translation":
                old_classes = Counter(b[0] for b in original_boxes)
                new_classes = Counter(b[0] for b in boxes)

                if any(new_classes[c] > old_classes[c] for c in new_classes):
                    status = "FAIL"
                    messages.append("Unexpected class count increase")

                if len(boxes) == 0:
                    warnings.append(
                        f"{sample_id}: all boxes removed after geometric transform"
                    )

                if len(boxes) < len(original_boxes):
                    messages.append(
                        f"Removed {len(original_boxes) - len(boxes)} cropped box(es)"
                    )

        except Exception as e:
            status = "FAIL"
            messages.append(str(e))

        summary_by_method[(method, status)] += 1

        if status == "FAIL":
            errors.append(f"{sample_id}/{method}: {'; '.join(messages)}")

        results.append({
            "sample_id": sample_id,
            "source_image": source_name,
            "method": method,
            "status": status,
            "boxes_before": row["boxes_before"],
            "boxes_after": row["boxes_after"],
            "notes": "; ".join(messages)
        })

    # Verify expected number of output records
    if len(records) != 48:
        errors.append(f"Expected 48 records, found {len(records)}")

    if len({r["sample_id"] for r in records}) != 12:
        errors.append("Expected 12 unique source images")

    # Export detailed QA
    output_csv = TABLES / "augmentation_quality_check.csv"

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Export summary
    summary = {
        "total_versions": len(records),
        "source_images": len(set(r["sample_id"] for r in records)),
        "methods": methods,
        "passed": sum(r["status"] == "PASS" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
        "warnings": warnings,
        "errors": errors,
        "status": "PASS" if not errors else "CHECK_REQUIRED",
        "original_dataset_modified": False
    }

    summary_path = TABLES / "augmentation_quality_summary.json"

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    log = [
        "AUGMENTATION QUALITY VALIDATION",
        f"Total versions: {summary['total_versions']}",
        f"Passed: {summary['passed']}",
        f"Failed: {summary['failed']}",
        f"Status: {summary['status']}",
        "",
        "WARNINGS:",
        *warnings,
        "",
        "ERRORS:",
        *errors
    ]

    (LOGS / "12_augmentation_quality_check.log").write_text(
        "\n".join(log), encoding="utf-8"
    )

    print("\n===== AUGMENTATION QUALITY CHECK =====")
    print("Total image versions:", summary["total_versions"])
    print("Source images:", summary["source_images"])

    for method in methods:
        passed = summary_by_method[(method, "PASS")]
        failed = summary_by_method[(method, "FAIL")]
        print(f"{method}: {passed} PASS | {failed} FAIL")

    print("Warnings:", len(warnings))
    for warning in warnings:
        print("WARNING:", warning)

    print("Errors:", len(errors))
    for error in errors:
        print("ERROR:", error)

    print("\nSTATUS:", summary["status"])
    print("Quality CSV:", output_csv)
    print("Summary JSON:", summary_path)
    print("======================================")


def main():
    print("\n========== STAGE 5: AUGMENTATION ==========")
    run_augmentation_experiment()
    run_augmentation_validation()
    print("\nStage 5 completed. Full training Dataset remains unchanged.")


if __name__ == "__main__":
    main()
