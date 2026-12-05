from pathlib import Path
from collections import defaultdict
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/processed/vietnamese_retail"
OUT = ROOT / "reports/tables"

splits = ["train", "valid", "test"]
groups = defaultdict(set)
image_counts = {}

for split in splits:
    image_dir = DATA / split / "images"

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in
        {".jpg", ".jpeg", ".png", ".webp"}
    ]

    image_counts[split] = len(images)

    for image in images:
        source_id = image.stem.split(".rf.")[0]
        groups[split].add(source_id)

total_sources = sum(len(groups[s]) for s in splits)

rows = []

for split in splits:
    source_count = len(groups[split])

    rows.append({
        "split": split,
        "exported_images": image_counts[split],
        "unique_source_images": source_count,
        "source_percentage": round(
            source_count / total_sources * 100, 2
        ) if total_sources else 0
    })

report = {
    "total_exported_images": sum(image_counts.values()),
    "total_unique_source_images": total_sources,
    "splits": rows
}

OUT.mkdir(parents=True, exist_ok=True)

with (OUT / "source_split_distribution.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

(OUT / "source_split_distribution.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("========== SOURCE SPLIT AUDIT ==========")

for row in rows:
    print(
        f"{row['split'].upper()}: "
        f"{row['exported_images']} exported images | "
        f"{row['unique_source_images']} source images | "
        f"{row['source_percentage']}%"
    )

print("Total exported images:", report["total_exported_images"])
print("Total unique sources:", total_sources)
print("CSV:", OUT / "source_split_distribution.csv")
print("JSON:", OUT / "source_split_distribution.json")
