"""Consolidated preprocessing stage for SMART_RETAIL_AI.

Original processing logic is retained in isolated functions to avoid
variable collisions between the former standalone scripts.
"""
from pathlib import Path


# STAGE 3 — CLEAN DATA VALIDATION, SPLIT DIAGNOSTIC, STRATIFIED SPLIT, FINAL VALIDATION

def run_validate_clean_dataset():
    """Original script 06: validate the intermediate cleaned dataset."""
    from pathlib import Path
    from collections import Counter, defaultdict
    from PIL import Image
    import hashlib
    import csv
    import json
    import yaml

    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail"
    OUT = PROJECT / "reports/preprocessing"
    TABLES = OUT / "tables"
    LOGS = OUT / "logs"

    TABLES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    SPLITS = ["train", "valid", "test"]

    # Đọc cấu hình
    with open(DATA / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    nc = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}

    if len(names) != nc:
        raise ValueError("Số tên class không khớp với nc")

    rows = []
    class_counts = Counter()
    split_class_counts = {s: Counter() for s in SPLITS}
    hash_groups = defaultdict(list)
    all_errors = []

    total_images = 0
    total_boxes = 0
    total_empty = 0

    for split in SPLITS:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Thiếu thư mục {split}")

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        labels = list(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing = image_stems - label_stems
        orphan = label_stems - image_stems

        for name in missing:
            all_errors.append(f"{split}: thiếu nhãn cho {name}")

        for name in orphan:
            all_errors.append(f"{split}: nhãn không có ảnh {name}")

        boxes_count = 0
        active_classes = set()
        invalid_count = 0
        empty_count = 0
        unreadable_count = 0

        for img in images:
            total_images += 1

            try:
                with Image.open(img) as im:
                    im.verify()
                with Image.open(img) as im:
                    width, height = im.size

            except Exception as e:
                unreadable_count += 1
                all_errors.append(f"{split}: ảnh lỗi {img.name}: {e}")
                continue

            # Hash theo từng ảnh để phát hiện trùng
            sha = hashlib.sha256()
            with open(img, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    sha.update(chunk)

            hash_groups[sha.hexdigest()].append(f"{split}/{img.name}")

            label = label_dir / f"{img.stem}.txt"

            if not label.exists():
                continue

            content = label.read_text(
                encoding="utf-8", errors="replace"
            ).strip()

            if not content:
                empty_count += 1
                total_empty += 1
                all_errors.append(f"{split}: nhãn rỗng {label.name}")
                continue

            for line_no, line in enumerate(content.splitlines(), 1):
                try:
                    parts = line.split()

                    if len(parts) != 5:
                        raise ValueError("Sai định dạng YOLO")

                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if not 0 <= cls < nc:
                        raise ValueError("Class ID không hợp lệ")

                    if not all(0 <= v <= 1 for v in [x, y, w, h]):
                        raise ValueError("Tọa độ ngoài khoảng 0-1")

                    if w <= 0 or h <= 0:
                        raise ValueError("Bounding box không có kích thước")

                    if (
                        x - w / 2 < -1e-6
                        or y - h / 2 < -1e-6
                        or x + w / 2 > 1 + 1e-6
                        or y + h / 2 > 1 + 1e-6
                    ):
                        raise ValueError("Bounding box vượt khỏi ảnh")

                    boxes_count += 1
                    class_counts[cls] += 1
                    split_class_counts[split][cls] += 1
                    active_classes.add(cls)

                except Exception as e:
                    invalid_count += 1
                    all_errors.append(
                        f"{split}/{label.name}, dòng {line_no}: {e}"
                    )

        total_boxes += boxes_count

        rows.append({
            "split": split,
            "images": len(images),
            "labels": len(labels),
            "missing_labels": len(missing),
            "orphan_labels": len(orphan),
            "empty_labels": empty_count,
            "invalid_annotations": invalid_count,
            "unreadable_images": unreadable_count,
            "valid_objects": boxes_count,
            "classes_present": len(active_classes)
        })

    # Kiểm tra ảnh trùng còn lại
    duplicate_groups = [
        paths for paths in hash_groups.values() if len(paths) > 1
    ]

    for group in duplicate_groups:
        all_errors.append("Ảnh trùng còn lại: " + " | ".join(group))

    # Kiểm tra các đường dẫn trong YAML
    yaml_paths = {}
    root = Path(config.get("path", DATA))
    if not root.is_absolute():
        root = DATA / root

    for key in ["train", "val", "test"]:
        p = root / config[key]
        yaml_paths[key] = {
            "path": str(p),
            "exists": p.exists()
        }

    # Xuất CSV chất lượng
    quality_file = TABLES / "cleaned_dataset_quality.csv"

    with open(quality_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Xuất phân bố class
    class_rows = []

    for cls in range(nc):
        row = {
            "class_id": cls,
            "class_name": names[cls]
        }

        for split in SPLITS:
            row[f"{split}_objects"] = split_class_counts[split][cls]

        row["total_objects"] = class_counts[cls]
        class_rows.append(row)

    class_file = TABLES / "cleaned_class_distribution.csv"

    with open(class_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(class_rows)

    # Tổng hợp JSON
    passed = len(all_errors) == 0 and all(
        p["exists"] for p in yaml_paths.values()
    )

    summary = {
        "validation_status": "PASS" if passed else "CHECK_REQUIRED",
        "total_images": total_images,
        "total_valid_bounding_boxes": total_boxes,
        "total_empty_labels": total_empty,
        "remaining_duplicate_groups": len(duplicate_groups),
        "total_errors": len(all_errors),
        "yaml_paths": yaml_paths,
        "splits": rows
    }

    with open(
        TABLES / "cleaned_quality_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    (LOGS / "06_validate_clean_dataset.log").write_text(
        "\n".join([
            "POST-CLEAN DATASET VALIDATION",
            f"Status: {summary['validation_status']}",
            f"Images: {total_images}",
            f"Bounding boxes: {total_boxes}",
            f"Empty labels: {total_empty}",
            f"Remaining duplicate groups: {len(duplicate_groups)}",
            "",
            *all_errors
        ]),
        encoding="utf-8"
    )

    print("\n===== POST-CLEAN VALIDATION =====")
    print("Images:", total_images)
    print("Valid bounding boxes:", total_boxes)
    print("Empty labels:", total_empty)
    print("Duplicate groups remaining:", len(duplicate_groups))
    print("Total errors:", len(all_errors))

    for r in rows:
        print(
            f"{r['split'].upper()}: "
            f"{r['images']} images | "
            f"{r['valid_objects']} objects | "
            f"{r['classes_present']} classes"
        )

    print("\nYAML PATHS:")
    for key, value in yaml_paths.items():
        print(key, ":", value["exists"], value["path"])

    print("\nVALIDATION STATUS:", summary["validation_status"])
    print("Quality CSV:", quality_file)
    print("Class CSV:", class_file)
    print("================================")

def run_split_diagnostic():
    """Original script 07: diagnose train/validation class coverage."""
    from pathlib import Path
    from collections import Counter
    import csv
    import json
    import yaml

    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail"
    OUT = PROJECT / "reports/preprocessing"
    TABLES = OUT / "tables"
    LOGS = OUT / "logs"

    with open(DATA / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    nc = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}

    splits = ["train", "valid", "test"]
    image_counts = {s: Counter() for s in splits}
    object_counts = {s: Counter() for s in splits}
    image_total = {}

    for split in splits:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"

        images = list(image_dir.glob("*"))
        images = [p for p in images if p.is_file()]

        image_total[split] = len(images)

        for img in images:
            label = label_dir / f"{img.stem}.txt"

            if not label.exists():
                continue

            classes_in_image = set()

            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue

                parts = line.split()
                if len(parts) != 5:
                    continue

                cls = int(parts[0])

                if 0 <= cls < nc:
                    object_counts[split][cls] += 1
                    classes_in_image.add(cls)

            for cls in classes_in_image:
                image_counts[split][cls] += 1

    rows = []

    for cls in range(nc):
        tr = image_counts["train"][cls]
        va = image_counts["valid"][cls]
        te = image_counts["test"][cls]
        combined = tr + va

        if combined == 0:
            status = "NO_TRAIN_VALID_DATA"
        elif combined == 1:
            status = "ONLY_ONE_TRAIN_VALID_IMAGE"
        elif va == 0:
            status = "MISSING_VALIDATION"
        elif tr == 0:
            status = "MISSING_TRAIN"
        else:
            status = "AVAILABLE_BOTH"

        rows.append({
            "class_id": cls,
            "class_name": names[cls],
            "train_images": tr,
            "valid_images": va,
            "test_images": te,
            "train_objects": object_counts["train"][cls],
            "valid_objects": object_counts["valid"][cls],
            "test_objects": object_counts["test"][cls],
            "train_valid_total_images": combined,
            "status": status
        })

    output = TABLES / "split_class_coverage.csv"

    with open(output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Kiểm tra số class và khả năng chia lại
    coverage = {}

    for split in splits:
        coverage[split] = sum(
            1 for cls in range(nc) if image_counts[split][cls] > 0
        )

    pooled_classes = sum(
        1 for cls in range(nc)
        if image_counts["train"][cls] + image_counts["valid"][cls] > 0
    )

    missing_validation = [
        names[cls] for cls in range(nc)
        if image_counts["valid"][cls] == 0
    ]

    low_support = [
        {
            "class_id": cls,
            "class_name": names[cls],
            "train_valid_images": (
                image_counts["train"][cls] + image_counts["valid"][cls]
            )
        }
        for cls in range(nc)
        if 0 < image_counts["train"][cls] + image_counts["valid"][cls] < 5
    ]

    summary = {
        "total_classes": nc,
        "images": image_total,
        "classes_present_by_split": coverage,
        "classes_present_in_train_valid_combined": pooled_classes,
        "classes_missing_validation": len(missing_validation),
        "classes_with_less_than_5_train_valid_images": len(low_support),
        "missing_validation_class_names": missing_validation,
        "low_support_classes": low_support,
        "recommendation": (
            "CONSIDER_STRATIFIED_RESPLIT"
            if coverage["valid"] < pooled_classes
            else "CURRENT_SPLIT_HAS_FULL_CLASS_COVERAGE"
        )
    }

    with open(
        TABLES / "split_diagnostic_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    lines = [
        "TRAIN VALIDATION SPLIT DIAGNOSTIC",
        f"Classes: {nc}",
        f"Images: {image_total}",
        f"Classes Train: {coverage['train']}",
        f"Classes Validation: {coverage['valid']}",
        f"Classes Test: {coverage['test']}",
        f"Classes Train + Validation: {pooled_classes}",
        f"Classes missing Validation: {len(missing_validation)}",
        f"Classes with fewer than 5 images: {len(low_support)}",
        f"Recommendation: {summary['recommendation']}",
        "",
        "MISSING VALIDATION:",
        *missing_validation,
        "",
        "LOW SUPPORT:",
        *[
            f"{r['class_id']} - {r['class_name']}: "
            f"{r['train_valid_images']} images"
            for r in low_support
        ]
    ]

    (LOGS / "07_split_diagnostic.log").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n===== SPLIT DIAGNOSTIC =====")
    print("Số class:", nc)
    print("Số ảnh:", image_total)
    print("Class Train:", coverage["train"])
    print("Class Validation:", coverage["valid"])
    print("Class Test:", coverage["test"])
    print("Class Train + Validation:", pooled_classes)
    print("Class không xuất hiện trong Validation:", len(missing_validation))
    print("Class có dưới 5 ảnh trong Train + Validation:", len(low_support))
    print("Đề xuất:", summary["recommendation"])
    print("\nCSV:", output)
    print("JSON:", TABLES / "split_diagnostic_summary.json")
    print("============================")

def run_stratified_split():
    """Original script 08: greedy multilabel stratification, preserving Test."""
    from pathlib import Path
    from collections import Counter, defaultdict
    from PIL import Image
    import random
    import hashlib
    import shutil
    import csv
    import json
    import yaml
    import matplotlib.pyplot as plt

    # ==========================================
    # 1. CONFIGURATION
    # ==========================================
    PROJECT = Path(__file__).resolve().parents[1]
    SOURCE = PROJECT / "dataset/processed/vietnamese_retail"

    TARGET = PROJECT / "dataset/processed/vietnamese_retail_stratified"

    TABLES = PROJECT / "reports/preprocessing/tables"
    FIGURES = PROJECT / "reports/preprocessing/figures"
    LOGS = PROJECT / "reports/preprocessing/logs"

    for folder in [TABLES, FIGURES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    SEED = 42
    VAL_RATIO = 0.20
    SPLITS = ["train", "valid", "test"]
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if TARGET.exists():
        if any(TARGET.rglob("*")):
            raise RuntimeError(
                f"Thư mục đích đã có dữ liệu: {TARGET}\n"
                "Không ghi đè để tránh mất dữ liệu."
            )

    # ==========================================
    # 2. READ DATA.YAML
    # ==========================================
    with open(SOURCE / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    NC = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}

    if len(names) != NC:
        raise ValueError("Tên class không khớp nc")

    # ==========================================
    # 3. HASH FUNCTION
    # ==========================================
    def sha256_file(path):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    # ==========================================
    # 4. LOAD TRAIN + VALID
    # ==========================================
    records = []
    hash_seen = {}

    for old_split in ["train", "valid"]:
        image_dir = SOURCE / old_split / "images"
        label_dir = SOURCE / old_split / "labels"

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        for image in images:
            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                raise FileNotFoundError(label)

            content = label.read_text(encoding="utf-8").strip()

            if not content:
                raise ValueError(f"Nhãn rỗng: {label}")

            classes = set()
            object_count = 0

            for line in content.splitlines():
                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(f"Sai định dạng: {label}")

                cls = int(parts[0])

                if not 0 <= cls < NC:
                    raise ValueError(f"Class ID không hợp lệ: {label}")

                classes.add(cls)
                object_count += 1

            digest = sha256_file(image)

            if digest in hash_seen:
                raise ValueError(
                    f"Ảnh trùng trong Train+Validation: "
                    f"{hash_seen[digest]} và {image}"
                )

            hash_seen[digest] = image

            records.append({
                "image": image,
                "label": label,
                "old_split": old_split,
                "classes": classes,
                "object_count": object_count,
                "sha256": digest
            })

    # ==========================================
    # 5. CALCULATE CLASS SUPPORT
    # ==========================================
    class_image_counts = Counter()

    for item in records:
        for cls in item["classes"]:
            class_image_counts[cls] += 1

    total_pool = len(records)
    target_valid = round(total_pool * VAL_RATIO)

    # Class có ít nhất 2 ảnh: cố gắng đưa vào cả Train và Validation.
    # Class chỉ có 1 ảnh: giữ ở Train.
    desired_valid = {}

    for cls in range(NC):
        count = class_image_counts[cls]

        if count >= 2:
            desired_valid[cls] = min(
                count - 1,
                max(1, round(count * VAL_RATIO))
            )
        else:
            desired_valid[cls] = 0

    # ==========================================
    # 6. GREEDY MULTILABEL STRATIFICATION
    # ==========================================
    rng = random.Random(SEED)
    candidates = records.copy()
    rng.shuffle(candidates)

    selected = []
    valid_counts = Counter()

    while len(selected) < target_valid:
        best_item = None
        best_score = -1

        for item in candidates:
            deficits = [
                cls for cls in item["classes"]
                if valid_counts[cls] < desired_valid[cls]
            ]

            if not deficits:
                continue

            score = sum(
                (desired_valid[cls] - valid_counts[cls])
                / max(desired_valid[cls], 1)
                / (class_image_counts[cls] ** 0.5)
                for cls in deficits
            )

            score += rng.random() * 1e-9

            if score > best_score:
                best_score = score
                best_item = item

        if best_item is None:
            break

        selected.append(best_item)
        candidates.remove(best_item)

        for cls in best_item["classes"]:
            valid_counts[cls] += 1

    # Điền đủ số ảnh Validation bằng lựa chọn ngẫu nhiên có seed.
    rng.shuffle(candidates)

    while len(selected) < target_valid:
        item = candidates.pop()
        selected.append(item)

    valid_keys = {
        (item["old_split"], item["image"].name)
        for item in selected
    }

    # ==========================================
    # 7. CREATE NEW DATASET
    # ==========================================
    for split in SPLITS:
        for kind in ["images", "labels"]:
            (TARGET / split / kind).mkdir(
                parents=True, exist_ok=True
            )

    assignment_rows = []

    for item in records:
        key = (item["old_split"], item["image"].name)
        new_split = "valid" if key in valid_keys else "train"

        destination_image = TARGET / new_split / "images" / item["image"].name
        destination_label = TARGET / new_split / "labels" / item["label"].name

        shutil.copy2(item["image"], destination_image)
        shutil.copy2(item["label"], destination_label)

        assignment_rows.append({
            "image": item["image"].name,
            "label": item["label"].name,
            "original_split": item["old_split"],
            "new_split": new_split,
            "classes": ",".join(map(str, sorted(item["classes"]))),
            "object_count": item["object_count"],
            "sha256": item["sha256"]
        })

    # Copy Test without modifying its split
    test_images = sorted(
        p for p in (SOURCE / "test/images").iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    for image in test_images:
        label = SOURCE / "test/labels" / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(label)

        shutil.copy2(
            image,
            TARGET / "test/images" / image.name
        )
        shutil.copy2(
            label,
            TARGET / "test/labels" / label.name
        )

        assignment_rows.append({
            "image": image.name,
            "label": label.name,
            "original_split": "test",
            "new_split": "test",
            "classes": "",
            "object_count": len(
                label.read_text(encoding="utf-8").strip().splitlines()
            ),
            "sha256": sha256_file(image)
        })

    # ==========================================
    # 8. WRITE DATA.YAML
    # ==========================================
    config["path"] = "."
    config["train"] = "train/images"
    config["val"] = "valid/images"
    config["test"] = "test/images"

    with open(TARGET / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            config,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    # ==========================================
    # 9. VERIFY OUTPUT AND CROSS-SPLIT DUPLICATES
    # ==========================================
    split_images = {}
    split_objects = {}
    split_classes = {}
    hash_groups = defaultdict(list)

    for split in SPLITS:
        image_dir = TARGET / split / "images"
        label_dir = TARGET / split / "labels"

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        labels = list(label_dir.glob("*.txt"))

        if len(images) != len(labels):
            raise RuntimeError(f"{split}: ảnh và nhãn không khớp")

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        if image_stems != label_stems:
            raise RuntimeError(f"{split}: có ảnh thiếu nhãn hoặc ngược lại")

        object_counter = Counter()
        image_counter = Counter()

        for image in images:
            label = label_dir / f"{image.stem}.txt"
            digest = sha256_file(image)
            hash_groups[digest].append(f"{split}/{image.name}")

            classes_in_image = set()

            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls = int(line.split()[0])
                object_counter[cls] += 1
                classes_in_image.add(cls)

            for cls in classes_in_image:
                image_counter[cls] += 1

        split_images[split] = len(images)
        split_objects[split] = sum(object_counter.values())
        split_classes[split] = image_counter

    duplicate_groups = [
        group for group in hash_groups.values() if len(group) > 1
    ]

    if duplicate_groups:
        raise RuntimeError(
            f"Phát hiện {len(duplicate_groups)} nhóm ảnh trùng sau chia."
        )

    # ==========================================
    # 10. EXPORT ASSIGNMENT CSV
    # ==========================================
    assignment_file = TABLES / "split_assignment.csv"

    with open(assignment_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(assignment_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(assignment_rows)

    # ==========================================
    # 11. EXPORT CLASS DISTRIBUTION
    # ==========================================
    class_rows = []

    for cls in range(NC):
        row = {
            "class_id": cls,
            "class_name": names[cls]
        }

        for split in SPLITS:
            row[f"{split}_images"] = split_classes[split][cls]
            row[f"{split}_objects"] = split_objects[split] if False else (
                sum(
                    1 for item in (
                        [r for r in records if
                         ((r["old_split"], r["image"].name) in valid_keys)
                         == (split == "valid")]
                        if split in ["train", "valid"] else []
                    )
                    if cls in item["classes"]
                )
                if split in ["train", "valid"]
                else sum(
                    1 for image in test_images
                    if cls in {
                        int(line.split()[0])
                        for line in (
                            (TARGET / "test/labels" / f"{image.stem}.txt")
                            .read_text(encoding="utf-8").splitlines()
                        )
                        if line.strip()
                    }
                )
            )

        row["total_images"] = sum(
            row[f"{s}_images"] for s in SPLITS
        )

        class_rows.append(row)

    class_file = TABLES / "stratified_class_distribution.csv"

    with open(class_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(class_rows)

    # ==========================================
    # 12. EXPORT SPLIT SUMMARY
    # ==========================================
    summary_rows = []

    for split in SPLITS:
        summary_rows.append({
            "split": split,
            "images": split_images[split],
            "objects": split_objects[split],
            "classes_present": len(split_classes[split])
        })

    with open(
        TABLES / "stratified_split_summary.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # ==========================================
    # 13. PLOT SPLIT DISTRIBUTION
    # ==========================================
    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Train", "Validation", "Test"],
        [split_images[s] for s in SPLITS]
    )

    ax.set_title("Dataset Distribution After Stratified Split")
    ax.set_ylabel("Number of images")
    ax.grid(axis="y", alpha=0.25)

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(int(bar.get_height())),
            ha="center",
            va="bottom"
        )

    fig.tight_layout()
    fig.savefig(FIGURES / "stratified_split_distribution.png", dpi=200)
    plt.close(fig)

    # ==========================================
    # 14. REPORT CLASS COVERAGE
    # ==========================================
    coverage_rows = []

    for cls in range(NC):
        coverage_rows.append({
            "class_id": cls,
            "class_name": names[cls],
            "train_images": split_classes["train"][cls],
            "valid_images": split_classes["valid"][cls],
            "test_images": split_classes["test"][cls],
            "in_train": split_classes["train"][cls] > 0,
            "in_valid": split_classes["valid"][cls] > 0,
            "in_test": split_classes["test"][cls] > 0
        })

    coverage_file = TABLES / "stratified_class_coverage.csv"

    with open(coverage_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(coverage_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(coverage_rows)

    # ==========================================
    # 15. JSON + LOG
    # ==========================================
    summary = {
        "method": "Greedy multilabel stratification heuristic",
        "seed": SEED,
        "target_validation_ratio": VAL_RATIO,
        "train_validation_pool": total_pool,
        "splits": summary_rows,
        "duplicate_groups_after_split": len(duplicate_groups),
        "class_103_train_images": split_classes["train"][103],
        "class_103_valid_images": split_classes["valid"][103],
        "class_106_train_images": split_classes["train"][106],
        "class_106_valid_images": split_classes["valid"][106],
        "class_153_train_images": split_classes["train"][153],
        "class_153_valid_images": split_classes["valid"][153],
        "class_153_test_images": split_classes["test"][153],
        "test_preserved": True
    }

    with open(
        TABLES / "stratified_split_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    log_lines = [
        "STRATIFIED SPLIT LOG",
        f"Method: {summary['method']}",
        f"Seed: {SEED}",
        f"Train + Validation pool: {total_pool}",
        f"Target validation ratio: {VAL_RATIO}",
        "",
        "SPLIT RESULTS:"
    ]

    for row in summary_rows:
        log_lines.append(str(row))

    log_lines += [
        "",
        f"Duplicate groups after split: {len(duplicate_groups)}",
        f"Class 103 train/valid: "
        f"{split_classes['train'][103]}/{split_classes['valid'][103]}",
        f"Class 106 train/valid: "
        f"{split_classes['train'][106]}/{split_classes['valid'][106]}",
        f"Class 153 train/valid/test: "
        f"{split_classes['train'][153]}/"
        f"{split_classes['valid'][153]}/"
        f"{split_classes['test'][153]}",
        "Test set copied without resplitting."
    ]

    (LOGS / "08_stratified_split.log").write_text(
        "\n".join(log_lines),
        encoding="utf-8"
    )

    print("\n===== STRATIFIED SPLIT COMPLETED =====")
    print("Method:", summary["method"])
    print("Seed:", SEED)

    for row in summary_rows:
        print(
            f"{row['split'].upper()}: "
            f"{row['images']} images | "
            f"{row['objects']} objects | "
            f"{row['classes_present']} classes"
        )

    print("\nClass 3: Train/Valid =",
          split_classes["train"][3], "/", split_classes["valid"][3])
    print("Class 103: Train/Valid =",
          split_classes["train"][103], "/", split_classes["valid"][103])
    print("Class 106: Train/Valid =",
          split_classes["train"][106], "/", split_classes["valid"][106])
    print("Class 153: Train/Valid/Test =",
          split_classes["train"][153], "/",
          split_classes["valid"][153], "/",
          split_classes["test"][153])

    print("\nDuplicate groups after split:", len(duplicate_groups))
    print("Assignment CSV:", assignment_file)
    print("Class distribution:", class_file)
    print("Summary:", TABLES / "stratified_split_summary.json")
    print("New dataset:", TARGET)
    print("=======================================")

def run_validate_stratified_dataset():
    """Original script 09: final integrity, annotation, duplicate, and Test-preservation checks."""
    from pathlib import Path
    from collections import Counter, defaultdict
    from PIL import Image
    import hashlib
    import csv
    import json
    import yaml

    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"
    SOURCE = PROJECT / "dataset/processed/vietnamese_retail"

    TABLES = PROJECT / "reports/preprocessing/tables"
    LOGS = PROJECT / "reports/preprocessing/logs"

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    SPLITS = ["train", "valid", "test"]

    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    # 1. Đọc cấu hình
    with open(DATA / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    nc = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}

    root = Path(config["path"])
    if not root.is_absolute():
        root = DATA / root

    image_counts = {s: Counter() for s in SPLITS}
    object_counts = {s: Counter() for s in SPLITS}
    split_summary = []
    hash_map = defaultdict(list)
    errors = []
    total_images = 0

    # 2. Kiểm tra ảnh, nhãn, annotation và hash
    for split in SPLITS:
        image_dir = root / config[
            "train" if split == "train"
            else "val" if split == "valid"
            else "test"
        ]
        label_dir = root / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            errors.append(f"Missing directory: {split}")
            continue

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        labels = list(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing_labels = image_stems - label_stems
        orphan_labels = label_stems - image_stems

        for name in missing_labels:
            errors.append(f"{split}: missing label {name}")

        for name in orphan_labels:
            errors.append(f"{split}: orphan label {name}")

        boxes_total = 0
        invalid = 0
        empty = 0
        unreadable = 0

        for image in images:
            total_images += 1

            try:
                with Image.open(image) as im:
                    im.verify()
            except Exception as e:
                unreadable += 1
                errors.append(f"{split}: unreadable image {image.name}: {e}")
                continue

            digest = sha256(image)
            hash_map[digest].append(f"{split}/{image.name}")

            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                continue

            content = label.read_text(encoding="utf-8").strip()

            if not content:
                empty += 1
                errors.append(f"{split}: empty label {label.name}")
                continue

            classes_in_image = set()

            for line_no, line in enumerate(content.splitlines(), 1):
                try:
                    parts = line.split()
                    if len(parts) != 5:
                        raise ValueError("YOLO annotation must have 5 values")

                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if not 0 <= cls < nc:
                        raise ValueError("Invalid class ID")

                    if not all(0 <= v <= 1 for v in [x, y, w, h]):
                        raise ValueError("Coordinate outside [0,1]")

                    if w <= 0 or h <= 0:
                        raise ValueError("Non-positive box size")

                    if (x-w/2 < -1e-6 or y-h/2 < -1e-6
                            or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6):
                        raise ValueError("Bounding box outside image")

                    object_counts[split][cls] += 1
                    classes_in_image.add(cls)
                    boxes_total += 1

                except Exception as e:
                    invalid += 1
                    errors.append(
                        f"{split}/{label.name}, line {line_no}: {e}"
                    )

            for cls in classes_in_image:
                image_counts[split][cls] += 1

        split_summary.append({
            "split": split,
            "images": len(images),
            "labels": len(labels),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "empty_labels": empty,
            "invalid_annotations": invalid,
            "unreadable_images": unreadable,
            "objects": boxes_total,
            "classes_present": len(image_counts[split])
        })

    # 3. Kiểm tra trùng chính xác trên cả ba tập
    duplicates = [
        files for files in hash_map.values() if len(files) > 1
    ]

    for group in duplicates:
        errors.append("Duplicate images: " + " | ".join(group))

    # 4. Kiểm tra Test có được giữ nguyên từ dataset sạch trước đó
    test_source = SOURCE / "test/images"
    test_target = root / config["test"]

    source_hashes = {
        sha256(p) for p in test_source.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }
    target_hashes = {
        sha256(p) for p in test_target.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }

    test_preserved = source_hashes == target_hashes
    if not test_preserved:
        errors.append("Test image set differs from the previous clean dataset")

    # 5. Xuất bảng class distribution chính xác
    class_rows = []

    for cls in range(nc):
        row = {
            "class_id": cls,
            "class_name": names[cls]
        }

        for split in SPLITS:
            row[f"{split}_images"] = image_counts[split][cls]
            row[f"{split}_objects"] = object_counts[split][cls]

        row["total_images"] = sum(
            image_counts[s][cls] for s in SPLITS
        )
        row["total_objects"] = sum(
            object_counts[s][cls] for s in SPLITS
        )

        class_rows.append(row)

    class_csv = TABLES / "stratified_class_distribution.csv"

    with open(class_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(class_rows)

    # 6. Xuất bảng kiểm định
    quality_csv = TABLES / "stratified_quality_validation.csv"

    with open(quality_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(split_summary[0].keys()))
        writer.writeheader()
        writer.writerows(split_summary)

    # 7. Tổng hợp kết quả
    passed = len(errors) == 0

    summary = {
        "status": "PASS" if passed else "CHECK_REQUIRED",
        "total_images": total_images,
        "total_objects": sum(
            sum(object_counts[s].values()) for s in SPLITS
        ),
        "class_coverage": {
            s: len(image_counts[s]) for s in SPLITS
        },
        "duplicate_groups": len(duplicates),
        "test_preserved": test_preserved,
        "splits": split_summary,
        "errors": errors
    }

    summary_json = TABLES / "stratified_quality_summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    (LOGS / "09_stratified_validation.log").write_text(
        "\n".join([
            "STRATIFIED DATASET VALIDATION",
            f"Status: {summary['status']}",
            f"Images: {total_images}",
            f"Objects: {summary['total_objects']}",
            f"Duplicate groups: {len(duplicates)}",
            f"Test preserved: {test_preserved}",
            "",
            *[str(row) for row in split_summary],
            "",
            "ERRORS:",
            *errors
        ]),
        encoding="utf-8"
    )

    print("\n===== STRATIFIED DATASET VALIDATION =====")

    for row in split_summary:
        print(
            f"{row['split'].upper()}: "
            f"{row['images']} images | "
            f"{row['labels']} labels | "
            f"{row['objects']} objects | "
            f"{row['classes_present']} classes"
        )

    print("\nTotal images:", total_images)
    print("Total objects:", summary["total_objects"])
    print("Duplicate groups:", len(duplicates))
    print("Test preserved:", test_preserved)
    print("Errors:", len(errors))
    print("STATUS:", summary["status"])
    print("Corrected class CSV:", class_csv)
    print("Validation CSV:", quality_csv)
    print("========================================")


def main():
    print("\n========== STAGE 3: SPLIT AND VALIDATE ==========")
    run_validate_clean_dataset()
    run_split_diagnostic()
    project = Path(__file__).resolve().parents[1]
    target = project / "dataset/processed/vietnamese_retail_stratified"
    if target.exists() and any(item.is_file() for item in target.rglob("*")):
        print("Đã có Dataset stratified tại:", target)
        print("Bỏ qua chia tập lại để giữ nguyên kết quả đã có.")
    else:
        run_stratified_split()
    run_validate_stratified_dataset()
    print("\nStage 3 completed.")


if __name__ == "__main__":
    main()
