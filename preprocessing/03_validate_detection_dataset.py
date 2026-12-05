from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageDraw, ImageOps
import yaml
import csv
import json
import hashlib
import random
import math

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/processed/vietnamese_retail"
REPORT = ROOT / "reports/tables"
VIS = ROOT / "reports/visualization/detection_validation"

SPLITS = ["train", "valid", "test"]
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
random.seed(42)


def load_names():
    config = yaml.safe_load((DATA / "data.yaml").read_text())
    names = config["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    return names


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_key(path):
    # Gom các phiên bản Roboflow cùng ảnh nguồn
    return path.stem.split(".rf.")[0]


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_preview(split, records, names):
    positive = [r for r in records if r["objects"] > 0]
    negative = [r for r in records if r["objects"] == 0]

    selected_pos = random.sample(
        positive, min(12, len(positive))
    )
    selected_neg = random.sample(
        negative, min(8, len(negative))
    )

    def create_sheet(items, filename, cols=4):
        if not items:
            return

        cw, ch = 280, 300
        rows = math.ceil(len(items) / cols)
        sheet = Image.new("RGB", (cols * cw, rows * ch), "white")
        draw = ImageDraw.Draw(sheet)

        for i, record in enumerate(items):
            img = Image.open(record["image"]).convert("RGB")
            W, H = img.size
            thumb = ImageOps.contain(img, (260, 260))

            col, row = i % cols, i // cols
            x, y = col * cw, row * ch
            ox = x + (260 - thumb.width) // 2
            oy = y + 25 + (260 - thumb.height) // 2

            sheet.paste(thumb, (ox, oy))

            sx = thumb.width / W
            sy = thumb.height / H

            for bbox in record["boxes"]:
                cid, xc, yc, bw, bh = bbox

                x1 = ox + (xc - bw / 2) * W * sx
                y1 = oy + (yc - bh / 2) * H * sy
                x2 = ox + (xc + bw / 2) * W * sx
                y2 = oy + (yc + bh / 2) * H * sy

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline="red",
                    width=3
                )
                draw.text(
                    (x1, max(y + 1, y1 - 13)),
                    f"ID {cid}: {names[cid]}",
                    fill="red"
                )

            title = record["image"].name[:38]
            draw.text((x + 5, y + 5), title, fill="black")

        sheet.save(VIS / filename, quality=95)

    create_sheet(
        selected_pos,
        f"{split}_positive_preview.jpg"
    )
    create_sheet(
        selected_neg,
        f"{split}_negative_preview.jpg"
    )


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)

    names = load_names()
    nc = len(names)

    summary = {
        "num_classes": nc,
        "class_names": names,
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "total_negative_images": 0,
        "exact_duplicate_groups": 0,
        "cross_split_exact_duplicates": 0,
        "cross_split_source_groups": 0,
        "invalid_annotations": 0,
        "corrupted_images": 0,
    }

    class_rows = []
    issue_rows = []
    duplicate_rows = []
    source_groups = defaultdict(set)
    hash_groups = defaultdict(list)
    total_class_objects = Counter()
    total_class_images = Counter()

    for split in SPLITS:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"

        images = sorted(
            p for p in image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in EXT
        )
        labels = list(label_dir.rglob("*.txt"))

        image_map = {p.stem: p for p in images}
        label_map = {p.stem: p for p in labels}

        missing = set(image_map) - set(label_map)
        extra = set(label_map) - set(image_map)

        for stem in missing:
            issue_rows.append({
                "split": split,
                "file": stem,
                "issue": "MISSING_LABEL",
                "detail": ""
            })

        for stem in extra:
            issue_rows.append({
                "split": split,
                "file": stem,
                "issue": "LABEL_WITHOUT_IMAGE",
                "detail": ""
            })

        objects = 0
        empty = 0
        invalid = 0
        tiny_boxes = 0
        class_counts = Counter()
        class_images = Counter()
        records = []

        for stem, image_path in image_map.items():
            label_path = label_map.get(stem)
            if label_path is None:
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()
                with Image.open(image_path) as img:
                    W, H = img.size
            except Exception as exc:
                summary["corrupted_images"] += 1
                issue_rows.append({
                    "split": split,
                    "file": image_path.name,
                    "issue": "CORRUPTED_IMAGE",
                    "detail": str(exc)
                })
                continue

            hash_groups[sha256(image_path)].append(
                (split, str(image_path.relative_to(ROOT)))
            )
            source_groups[source_key(image_path)].add(split)

            lines = [
                x.strip()
                for x in label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()
                if x.strip()
            ]

            boxes = []
            image_classes = set()

            if not lines:
                empty += 1

            for line_no, line in enumerate(lines, 1):
                try:
                    values = [float(v) for v in line.split()]

                    if len(values) != 5:
                        raise ValueError("Expected 5 YOLO bbox values")

                    cls, xc, yc, bw, bh = values

                    if not cls.is_integer() or not 0 <= int(cls) < nc:
                        raise ValueError("Invalid class ID")

                    if not all(math.isfinite(v) for v in values):
                        raise ValueError("Non-finite value")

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
                        raise ValueError("Bounding box outside image")

                    cid = int(cls)
                    boxes.append((cid, xc, yc, bw, bh))
                    class_counts[cid] += 1
                    image_classes.add(cid)
                    objects += 1

                    if bw * W < 1 or bh * H < 1:
                        tiny_boxes += 1
                        issue_rows.append({
                            "split": split,
                            "file": label_path.name,
                            "issue": "TINY_BBOX",
                            "detail": f"line {line_no}, class {cid}"
                        })

                except Exception as exc:
                    invalid += 1
                    issue_rows.append({
                        "split": split,
                        "file": label_path.name,
                        "issue": "INVALID_BBOX",
                        "detail": f"line {line_no}: {exc}"
                    })

            for cid in image_classes:
                class_images[cid] += 1

            records.append({
                "image": image_path,
                "objects": len(boxes),
                "boxes": boxes
            })

        for cid, count in class_counts.items():
            total_class_objects[cid] += count

        for cid, count in class_images.items():
            total_class_images[(split, cid)] += count

        summary["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "objects": objects,
            "negative_images": empty,
            "missing_labels": len(missing),
            "extra_labels": len(extra),
            "invalid_annotations": invalid,
            "tiny_boxes": tiny_boxes,
        }

        summary["total_images"] += len(images)
        summary["total_objects"] += objects
        summary["total_negative_images"] += empty
        summary["invalid_annotations"] += invalid

        print(f"\n===== {split.upper()} =====")
        for key, value in summary["splits"][split].items():
            print(f"{key}: {value}")

        make_preview(split, records, names)

    for cid, name in enumerate(names):
        class_rows.append({
            "class_id": cid,
            "class_name": name,
            "total_objects": total_class_objects[cid],
            "train_objects": summary["splits"]["train"]["objects"],
            "valid_objects": summary["splits"]["valid"]["objects"],
            "test_objects": summary["splits"]["test"]["objects"],
            "train_images": total_class_images[("train", cid)],
            "valid_images": total_class_images[("valid", cid)],
            "test_images": total_class_images[("test", cid)],
        })

    # Tính số object theo class và split
    for row in class_rows:
        cid = row["class_id"]
        for split in SPLITS:
            label_dir = DATA / split / "labels"
            count = 0

            for p in label_dir.glob("*.txt"):
                for line in p.read_text().splitlines():
                    parts = line.split()
                    if parts and int(float(parts[0])) == cid:
                        count += 1

            row[f"{split}_objects"] = count

    for digest, files in hash_groups.items():
        if len(files) > 1:
            summary["exact_duplicate_groups"] += 1
            splits = {item[0] for item in files}

            if len(splits) > 1:
                summary["cross_split_exact_duplicates"] += 1

            for split, path in files:
                duplicate_rows.append({
                    "sha256": digest,
                    "split": split,
                    "path": path
                })

    for key, splits in source_groups.items():
        if len(splits) > 1:
            summary["cross_split_source_groups"] += 1

    write_csv(
        REPORT / "detection_class_distribution.csv",
        class_rows,
        [
            "class_id", "class_name", "total_objects",
            "train_objects", "valid_objects", "test_objects",
            "train_images", "valid_images", "test_images"
        ]
    )

    write_csv(
        REPORT / "detection_validation_issues.csv",
        issue_rows,
        ["split", "file", "issue", "detail"]
    )

    write_csv(
        REPORT / "detection_exact_duplicates.csv",
        duplicate_rows,
        ["sha256", "split", "path"]
    )

    (REPORT / "detection_validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== FINAL VALIDATION ==========")
    print("Total images:", summary["total_images"])
    print("Total objects:", summary["total_objects"])
    print("Negative images:", summary["total_negative_images"])
    print("Invalid annotations:", summary["invalid_annotations"])
    print("Exact duplicate groups:", summary["exact_duplicate_groups"])
    print("Cross-split exact duplicates:",
          summary["cross_split_exact_duplicates"])
    print("Cross-split source groups:",
          summary["cross_split_source_groups"])
    print("Reports:", REPORT)
    print("Previews:", VIS)


if __name__ == "__main__":
    main()
