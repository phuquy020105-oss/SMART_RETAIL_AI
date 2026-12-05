from pathlib import Path
from collections import defaultdict
import random
import csv
import yaml
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "dataset/processed/vietnamese_retail"
OUTPUT = ROOT / "reports/visualization/augmentation_experiments"
REPORT = ROOT / "reports/tables/augmentation_experiment_manifest.csv"

SAMPLE_SIZE = 8
SEED = 42
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

random.seed(SEED)


def load_classes():
    config = yaml.safe_load((DATA / "data.yaml").read_text())
    names = config["names"]

    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]

    return names


def read_labels(path):
    boxes = []

    for line in path.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, values)
        boxes.append((int(cls), xc, yc, bw, bh))

    return boxes


def affine_transform(image, boxes, angle=0, scale=1.0):
    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2), angle, scale
    )

    transformed = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    new_boxes = []

    for cls, xc, yc, bw, bh in boxes:
        x1 = (xc - bw / 2) * w
        y1 = (yc - bh / 2) * h
        x2 = (xc + bw / 2) * w
        y2 = (yc + bh / 2) * h

        corners = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ], dtype=np.float32)

        points = corners @ matrix[:, :2].T + matrix[:, 2]

        nx1 = max(0, float(points[:, 0].min()))
        ny1 = max(0, float(points[:, 1].min()))
        nx2 = min(w, float(points[:, 0].max()))
        ny2 = min(h, float(points[:, 1].max()))

        if nx2 - nx1 < 1 or ny2 - ny1 < 1:
            continue

        new_boxes.append((
            cls,
            ((nx1 + nx2) / 2) / w,
            ((ny1 + ny2) / 2) / h,
            (nx2 - nx1) / w,
            (ny2 - ny1) / h
        ))

    return transformed, new_boxes


def horizontal_flip(image, boxes):
    result = cv2.flip(image, 1)

    new_boxes = [
        (cls, 1 - xc, yc, bw, bh)
        for cls, xc, yc, bw, bh in boxes
    ]

    return result, new_boxes


def brightness(image):
    return cv2.convertScaleAbs(
        image, alpha=1.0, beta=0.15 * 255
    )


def contrast(image):
    return cv2.convertScaleAbs(
        image, alpha=1.15, beta=-0.15 * 127.5
    )


def draw_boxes(image, boxes, names):
    result = image.copy()
    h, w = result.shape[:2]

    for cls, xc, yc, bw, bh in boxes:
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        cv2.rectangle(
            result, (x1, y1), (x2, y2), (0, 0, 255), 2
        )

        cv2.putText(
            result,
            names[cls],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 255),
            1
        )

    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def select_samples():
    image_dir = DATA / "train/images"
    label_dir = DATA / "train/labels"

    groups = defaultdict(list)

    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXT:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        boxes = read_labels(label_path)

        if not boxes:
            continue

        # Gom các phiên bản augmentation cùng ảnh nguồn
        source_id = image_path.stem.split(".rf.")[0]

        groups[source_id].append(image_path)

    keys = sorted(groups)

    if len(keys) < SAMPLE_SIZE:
        raise RuntimeError("Không đủ ảnh nguồn độc lập.")

    random.shuffle(keys)

    return [
        sorted(groups[key])[0]
        for key in keys[:SAMPLE_SIZE]
    ]


def run():
    names = load_classes()
    samples = select_samples()

    records = []

    for sample_id, image_path in enumerate(samples, 1):
        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read:", image_path)
            continue

        label_path = DATA / "train/labels" / f"{image_path.stem}.txt"
        boxes = read_labels(label_path)

        variants = [
            ("Original", image, boxes),
            ("Horizontal Flip", *horizontal_flip(image, boxes)),
            ("Rotate +10", *affine_transform(image, boxes, angle=10)),
            ("Rotate -10", *affine_transform(image, boxes, angle=-10)),
            ("Scale 0.9", *affine_transform(image, boxes, scale=0.9)),
            ("Scale 1.1", *affine_transform(image, boxes, scale=1.1)),
            ("Brightness +15%", brightness(image), boxes),
            ("Contrast +15%", contrast(image), boxes)
        ]

        fig, axes = plt.subplots(2, 4, figsize=(16, 9))
        axes = axes.flatten()

        for ax, (method, variant_image, variant_boxes) in zip(
            axes, variants
        ):
            preview = draw_boxes(
                variant_image, variant_boxes, names
            )

            ax.imshow(preview)
            ax.set_title(method, fontsize=10)
            ax.axis("off")

            records.append({
                "sample": sample_id,
                "source_image": image_path.name,
                "method": method,
                "objects_before": len(boxes),
                "objects_after": len(variant_boxes)
            })

        fig.suptitle(
            f"Augmentation Experiment - Sample {sample_id}"
        )

        fig.tight_layout()

        output_file = OUTPUT / f"augmentation_{sample_id:02d}.jpg"

        fig.savefig(
            output_file,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_file)

    with REPORT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample", "source_image", "method",
                "objects_before", "objects_after"
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n========== AUGMENTATION EXPERIMENT ==========")
    print("Samples:", len(samples))
    print("Methods: 8 including Original")
    print("Manifest:", REPORT)
    print("Images:", OUTPUT)
    print("Training dataset modified: NO")


if __name__ == "__main__":
    run()
