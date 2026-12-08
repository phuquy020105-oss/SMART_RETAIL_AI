"""Create a CLAHE copy of the processed dataset while preserving YOLO labels."""
import argparse
import shutil
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset/processed/vietnamese_retail"
TARGET = ROOT / "dataset/derived/vietnamese_retail_clahe"


def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def build(source=SOURCE, target=TARGET):
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Target is not empty: {target}")
    for split in ("train", "valid", "test"):
        image_out = target / split / "images"
        label_out = target / split / "labels"
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for image_path in sorted((source / split / "images").iterdir()):
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Unreadable image: {image_path}")
            if not cv2.imwrite(str(image_out / image_path.name), apply_clahe(image)):
                raise OSError(f"Cannot write: {image_path.name}")
        for label_path in (source / split / "labels").glob("*.txt"):
            shutil.copy2(label_path, label_out / label_path.name)
    shutil.copy2(source / "data.yaml", target / "data.yaml")
    print(f"CLAHE dataset created: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args()
    build(args.source, args.target)
