from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import yaml
import csv
import json
import hashlib
import math

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset/raw/do_an_thi_giac_may_3"
OUTPUT = ROOT / "reports/tables"

SPLITS = ["train", "valid", "test"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_yaml():
    path = DATASET / "data.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = config["names"]

    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]

    if len(names) != config["nc"]:
        raise ValueError("nc does not match the number of class names")

    return names


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def polygon_area(points):
    area = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2


def audit():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    names = read_yaml()
    nc = len(names)

    summary = {
        "dataset": DATASET.name,
        "num_classes": nc,
        "class_names": names,
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "total_empty_labels": 0,
        "total_invalid_annotations": 0,
        "exact_duplicate_groups": 0,
    }

    class_rows = []
    image_rows = []
    empty_rows = []
    issue_rows = []
    hash_map = defaultdict(list)

    total_objects = Counter()
    split_objects = defaultdict(Counter)
    split_class_images = defaultdict(lambda: Counter())

    for split in SPLITS:
        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Missing images/labels folder: {split}")

        images = sorted(
            p for p in image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXT
        )
        labels = sorted(label_dir.rglob("*.txt"))

        image_index = defaultdict(list)
        label_index = defaultdict(list)

        for p in images:
            image_index[p.stem].append(p)

        for p in labels:
            label_index[p.stem].append(p)

        missing_labels = []
        extra_labels = []
        duplicate_stems = []

        for stem, paths in image_index.items():
            if stem not in label_index:
                missing_labels.extend(paths)
            if len(paths) > 1:
                duplicate_stems.append(stem)

        for stem, paths in label_index.items():
            if stem not in image_index:
                extra_labels.extend(paths)
            if len(paths) > 1:
                duplicate_stems.append(stem)

        object_count = 0
        empty_count = 0
        invalid_count = 0
        format_count = Counter()
        split_class_objects = Counter()
        split_class_image_count = Counter()
        dimensions = Counter()
        modes = Counter()
        formats = Counter()

        for image_path in images:
            # Kiểm tra ảnh
            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    width, height = img.size
                    mode = img.mode
                    fmt = img.format

            except Exception as exc:
                issue_rows.append({
                    "split": split,
                    "file": str(image_path.relative_to(ROOT)),
                    "line": "",
                    "class_id": "",
                    "issue": "CORRUPTED_IMAGE",
                    "detail": str(exc)
                })
                continue

            dimensions[f"{width}x{height}"] += 1
            modes[mode] += 1
            formats[str(fmt)] += 1

            digest = sha256_file(image_path)
            hash_map[digest].append({
                "split": split,
                "path": str(image_path.relative_to(ROOT))
            })

            image_rows.append({
                "split": split,
                "image": image_path.name,
                "width": width,
                "height": height,
                "mode": mode,
                "format": fmt,
                "size_kb": round(image_path.stat().st_size / 1024, 2)
            })

            matches = label_index.get(image_path.stem, [])

            if len(matches) != 1:
                continue

            label_path = matches[0]
            lines = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            valid_lines = [line.strip() for line in lines if line.strip()]

            if not valid_lines:
                empty_count += 1
                empty_rows.append({
                    "split": split,
                    "image": str(image_path.relative_to(ROOT)),
                    "label": str(label_path.relative_to(ROOT)),
                    "image_width": width,
                    "image_height": height
                })
                continue

            classes_in_image = set()

            for line_no, line in enumerate(lines, 1):
                parts = line.split()

                if not parts:
                    continue

                class_id = ""

                try:
                    values = [float(x) for x in parts]

                    if not values or not values[0].is_integer():
                        raise ValueError("Invalid class ID")

                    class_id = int(values[0])

                    if not 0 <= class_id < nc:
                        raise ValueError("Class ID outside data.yaml")

                    coords = values[1:]

                    if not all(math.isfinite(x) for x in coords):
                        raise ValueError("Non-finite coordinate")

                    if len(coords) == 4:
                        xc, yc, bw, bh = coords

                        if not (0 <= xc <= 1 and 0 <= yc <= 1):
                            raise ValueError("Invalid bbox center")

                        if not (0 < bw <= 1 and 0 < bh <= 1):
                            raise ValueError("Invalid bbox size")

                        if (xc - bw / 2 < 0 or xc + bw / 2 > 1 or
                                yc - bh / 2 < 0 or yc + bh / 2 > 1):
                            raise ValueError("Bbox outside image")

                        format_count["bbox"] += 1

                    elif len(coords) >= 6 and len(coords) % 2 == 0:
                        points = list(zip(coords[::2], coords[1::2]))

                        if len(set(points)) < 3:
                            raise ValueError("Polygon has fewer than 3 unique points")

                        if any(not 0 <= x <= 1 or not 0 <= y <= 1
                               for x, y in points):
                            raise ValueError("Polygon coordinate outside 0-1")

                        area = polygon_area(points)
                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]

                        box_w = max(xs) - min(xs)
                        box_h = max(ys) - min(ys)

                        polygon_pixels = area * width * height
                        box_w_pixels = box_w * width
                        box_h_pixels = box_h * height

                        format_count["polygon"] += 1

                        if (polygon_pixels < 1 or
                                box_w_pixels < 1 or
                                box_h_pixels < 1):
                            issue_rows.append({
                                "split": split,
                                "file": str(label_path.relative_to(ROOT)),
                                "line": line_no,
                                "class_id": class_id,
                                "issue": "TINY_POLYGON",
                                "detail": (
                                    f"Area={polygon_pixels:.4f}px2; "
                                    f"BBox={box_w_pixels:.4f}x"
                                    f"{box_h_pixels:.4f}px"
                                )
                            })
                    else:
                        raise ValueError("Invalid YOLO bbox/polygon format")

                    object_count += 1
                    split_class_objects[class_id] += 1
                    total_objects[class_id] += 1
                    classes_in_image.add(class_id)

                except Exception as exc:
                    invalid_count += 1
                    issue_rows.append({
                        "split": split,
                        "file": str(label_path.relative_to(ROOT)),
                        "line": line_no,
                        "class_id": class_id,
                        "issue": "INVALID_ANNOTATION",
                        "detail": str(exc)
                    })

            for cid in classes_in_image:
                split_class_image_count[cid] += 1
                split_class_images[split][cid] += 1

        for p in missing_labels:
            issue_rows.append({
                "split": split,
                "file": str(p.relative_to(ROOT)),
                "line": "",
                "class_id": "",
                "issue": "MISSING_LABEL",
                "detail": "Image has no matching label"
            })

        for p in extra_labels:
            issue_rows.append({
                "split": split,
                "file": str(p.relative_to(ROOT)),
                "line": "",
                "class_id": "",
                "issue": "LABEL_WITHOUT_IMAGE",
                "detail": "Label has no matching image"
            })

        summary["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "objects": object_count,
            "empty_labels": empty_count,
            "missing_labels": len(missing_labels),
            "extra_labels": len(extra_labels),
            "duplicate_stems": len(set(duplicate_stems)),
            "invalid_annotations": invalid_count,
            "annotation_formats": dict(format_count),
            "dimensions": dict(dimensions),
            "color_modes": dict(modes),
            "image_formats": dict(formats),
            "class_objects": dict(split_class_objects),
        }

        summary["total_images"] += len(images)
        summary["total_objects"] += object_count
        summary["total_empty_labels"] += empty_count
        summary["total_invalid_annotations"] += invalid_count

        print(f"\n===== {split.upper()} =====")
        print("Images:", len(images))
        print("Labels:", len(labels))
        print("Objects:", object_count)
        print("Empty labels:", empty_count)
        print("Missing labels:", len(missing_labels))
        print("Extra labels:", len(extra_labels))
        print("Invalid annotations:", invalid_count)
        print("Annotation formats:", dict(format_count))
        print("Dimensions:", dict(dimensions))
        print("Color modes:", dict(modes))
        print("Image formats:", dict(formats))

    # Thống kê tất cả class
    for cid, name in enumerate(names):
        class_rows.append({
            "class_id": cid,
            "class_name": name,
            "total_objects": total_objects[cid],
            "train_objects": split_objects["train"][cid],
            "valid_objects": split_objects["valid"][cid],
            "test_objects": split_objects["test"][cid],
            "train_images": split_class_images["train"][cid],
            "valid_images": split_class_images["valid"][cid],
            "test_images": split_class_images["test"][cid],
        })

    # Sử dụng số liệu thực tế cho từng split
    for row in class_rows:
        cid = row["class_id"]
        row["train_objects"] = summary["splits"]["train"]["class_objects"].get(cid, 0)
        row["valid_objects"] = summary["splits"]["valid"]["class_objects"].get(cid, 0)
        row["test_objects"] = summary["splits"]["test"]["class_objects"].get(cid, 0)

    # Ảnh trùng chính xác
    duplicate_rows = []
    for digest, files in hash_map.items():
        if len(files) > 1:
            summary["exact_duplicate_groups"] += 1
            for item in files:
                duplicate_rows.append({
                    "sha256": digest,
                    "split": item["split"],
                    "path": item["path"],
                    "group_size": len(files)
                })

    # Ghi báo cáo
    write_csv(
        OUTPUT / "class_distribution.csv",
        class_rows,
        [
            "class_id", "class_name", "total_objects",
            "train_objects", "valid_objects", "test_objects",
            "train_images", "valid_images", "test_images"
        ]
    )

    write_csv(
        OUTPUT / "image_properties.csv",
        image_rows,
        ["split", "image", "width", "height", "mode", "format", "size_kb"]
    )

    write_csv(
        OUTPUT / "empty_label_manifest.csv",
        empty_rows,
        ["split", "image", "label", "image_width", "image_height"]
    )

    write_csv(
        OUTPUT / "annotation_issues.csv",
        issue_rows,
        ["split", "file", "line", "class_id", "issue", "detail"]
    )

    write_csv(
        OUTPUT / "duplicate_images.csv",
        duplicate_rows,
        ["sha256", "split", "path", "group_size"]
    )

    summary_path = OUTPUT / "dataset_audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== FINAL SUMMARY ==========")
    print("Total images:", summary["total_images"])
    print("Total objects:", summary["total_objects"])
    print("Empty labels:", summary["total_empty_labels"])
    print("Invalid annotations:", summary["total_invalid_annotations"])
    print("Exact duplicate groups:", summary["exact_duplicate_groups"])
    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    audit()
