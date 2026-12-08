from pathlib import Path
from collections import Counter
import csv
import json
import math
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "dataset/raw/do_an_thi_giac_may_3"
OUT = ROOT / "dataset/processed/vietnamese_retail"

EXCLUSION_FILE = ROOT / "reports/tables/tiny_polygon_exclusions.csv"
REPORT_DIR = ROOT / "reports/tables"

SPLITS = ["train", "valid", "test"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_classes():
    config = yaml.safe_load(
        (RAW / "data.yaml").read_text(encoding="utf-8")
    )

    names = config["names"]

    if isinstance(names, dict):
        names = [
            names[k]
            for k in sorted(names, key=lambda x: int(x))
        ]

    if len(names) != config["nc"]:
        raise ValueError("Class count does not match data.yaml")

    return names


def load_exclusions():
    if not EXCLUSION_FILE.exists():
        raise FileNotFoundError(EXCLUSION_FILE)

    with EXCLUSION_FILE.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    excluded = set()

    for row in rows:
        key = (row["split"], row["image"])
        if key in excluded:
            raise ValueError(f"Duplicate exclusion: {key}")
        excluded.add(key)

    if len(excluded) != 5:
        raise ValueError(
            f"Expected 5 exclusions, found {len(excluded)}"
        )

    return excluded, rows


def polygon_to_bbox(line, class_count):
    values = [float(x) for x in line.split()]

    if not values or not math.isfinite(values[0]):
        raise ValueError("Invalid class ID")

    class_id = int(values[0])

    if values[0] != class_id or not 0 <= class_id < class_count:
        raise ValueError(f"Invalid class ID: {values[0]}")

    coords = values[1:]

    if any(not math.isfinite(x) for x in coords):
        raise ValueError("Non-finite coordinate")

    # Trường hợp bbox YOLO có sẵn
    if len(coords) == 4:
        xc, yc, width, height = coords

        if not (
            0 <= xc <= 1 and
            0 <= yc <= 1 and
            0 < width <= 1 and
            0 < height <= 1 and
            xc - width / 2 >= 0 and
            xc + width / 2 <= 1 and
            yc - height / 2 >= 0 and
            yc + height / 2 <= 1
        ):
            raise ValueError("Invalid YOLO bounding box")

    # Chuyển polygon thành bounding box
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]

        if any(not 0 <= x <= 1 for x in xs + ys):
            raise ValueError("Polygon coordinate outside 0-1")

        if len(set(zip(xs, ys))) < 3:
            raise ValueError("Polygon has fewer than 3 unique points")

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        width = xmax - xmin
        height = ymax - ymin

        if width * 640 < 1 or height * 640 < 1:
            raise ValueError("Extremely small polygon")

        # Kiểm tra diện tích polygon
        area = 0.0
        points = list(zip(xs, ys))

        for i in range(len(points)):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % len(points)]
            area += x1 * y2 - x2 * y1

        if abs(area) / 2 * 640 * 640 < 1:
            raise ValueError("Extremely small polygon area")

        xc = (xmin + xmax) / 2
        yc = (ymin + ymax) / 2

    else:
        raise ValueError("Unsupported YOLO annotation format")

    return (
        f"{class_id} "
        f"{xc:.8f} {yc:.8f} "
        f"{width:.8f} {height:.8f}"
    )


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_detection_config(names):
    """Return portable Ultralytics paths relative to this data.yaml file."""
    return {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names
    }


def main():
    if not RAW.exists():
        raise FileNotFoundError(RAW)

    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(
            "OUTPUT folder is not empty. "
            "Inspect it before running again."
        )

    names = read_classes()
    excluded, exclusion_rows = load_exclusions()

    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset": "DO AN THI GIAC MAY 3",
        "task": "YOLO Object Detection",
        "num_classes": len(names),
        "class_names": names,
        "excluded_images": len(excluded),
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "total_negative_images": 0,
    }

    manifest = []

    for split in SPLITS:
        src_images = RAW / split / "images"
        src_labels = RAW / split / "labels"

        dst_images = OUT / split / "images"
        dst_labels = OUT / split / "labels"

        if not src_images.exists() or not src_labels.exists():
            raise FileNotFoundError(f"Missing folders: {split}")

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        images = sorted(
            p for p in src_images.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXT
        )
        labels = sorted(src_labels.rglob("*.txt"))

        image_map = {}
        label_map = {}

        for p in images:
            if p.stem in image_map:
                raise ValueError(f"Duplicate image stem: {p.stem}")
            image_map[p.stem] = p

        for p in labels:
            if p.stem in label_map:
                raise ValueError(f"Duplicate label stem: {p.stem}")
            label_map[p.stem] = p

        if set(image_map) != set(label_map):
            raise ValueError(
                f"Image/label mismatch in {split}: "
                f"missing labels={len(set(image_map)-set(label_map))}, "
                f"extra labels={len(set(label_map)-set(image_map))}"
            )

        counts = Counter()
        class_objects = Counter()

        for stem, image_path in image_map.items():
            image_name = image_path.name

            if (split, image_name) in excluded:
                counts["excluded_images"] += 1
                continue

            label_path = label_map[stem]

            # Chuyển annotation
            source_lines = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            output_lines = []

            for line in source_lines:
                line = line.strip()

                if not line:
                    continue

                converted = polygon_to_bbox(line, len(names))
                output_lines.append(converted)

                class_id = int(converted.split()[0])
                class_objects[class_id] += 1

            # Copy ảnh; không thay đổi pixel
            target_image = dst_images / image_name
            target_label = dst_labels / f"{stem}.txt"

            if target_image.exists() or target_label.exists():
                raise FileExistsError(stem)

            shutil.copy2(image_path, target_image)

            target_label.write_text(
                "\n".join(output_lines) + ("\n" if output_lines else ""),
                encoding="utf-8"
            )

            counts["images"] += 1
            counts["objects"] += len(output_lines)

            if output_lines:
                counts["positive_images"] += 1
            else:
                counts["negative_images"] += 1

            manifest.append({
                "split": split,
                "image": image_name,
                "label": target_label.name,
                "objects": len(output_lines),
                "negative_image": len(output_lines) == 0,
                "source": str(image_path.relative_to(ROOT))
            })

        summary["splits"][split] = {
            "images": counts["images"],
            "objects": counts["objects"],
            "positive_images": counts["positive_images"],
            "negative_images": counts["negative_images"],
            "excluded_images": counts["excluded_images"],
            "class_objects": {
                str(k): v for k, v in sorted(class_objects.items())
            }
        }

        summary["total_images"] += counts["images"]
        summary["total_objects"] += counts["objects"]
        summary["total_negative_images"] += counts["negative_images"]

        print(f"\n===== {split.upper()} =====")
        for key, value in counts.items():
            print(f"{key}: {value}")

    # Tạo data.yaml riêng cho Detection
    config = build_detection_config(names)

    (OUT / "data.yaml").write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
            allow_unicode=True
        ),
        encoding="utf-8"
    )

    write_csv(
        REPORT_DIR / "detection_conversion_manifest.csv",
        manifest,
        [
            "split", "image", "label",
            "objects", "negative_image", "source"
        ]
    )

    write_csv(
        REPORT_DIR / "excluded_images.csv",
        exclusion_rows,
        list(exclusion_rows[0].keys())
    )

    (REPORT_DIR / "detection_conversion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== CONVERSION COMPLETE ==========")
    print("Total images:", summary["total_images"])
    print("Total objects:", summary["total_objects"])
    print("Negative images:", summary["total_negative_images"])
    print("Excluded images:", len(excluded))
    print("Classes:", len(names))
    print("Output:", OUT.resolve())
    print("Original RAW dataset modified: NO")


if __name__ == "__main__":
    main()
