"""Consolidated preprocessing stage for SMART_RETAIL_AI.

Original processing logic is retained in isolated functions to avoid
variable collisions between the former standalone scripts.
"""
from pathlib import Path


# STAGE 2 — HUMAN-REVIEWED CLEANING DECISIONS AND CLEAN DATASET BUILD

def run_create_cleaning_decisions():
    """Original script 04: validate and export the reviewed KEEP/QUARANTINE decisions."""
    from pathlib import Path
    import csv

    PROJECT = Path(__file__).resolve().parents[1]
    RAW = PROJECT / "dataset/raw/vietnamese_productions"
    OUT = PROJECT / "reports/preprocessing/tables"
    OUT.mkdir(parents=True, exist_ok=True)

    # Các quyết định dự kiến sau khi kiểm tra ảnh và bounding box
    decisions = [
        {
            "group_id": "DUP_001",
            "class_id": 20,
            "keep_split": "train",
            "keep": "3920440f0c8d98a849af051ea12b5a00_tn_jpg.rf.7f5188e28fab7923f0a9ef4fb8fd0824.jpg",
            "remove_split": "train",
            "remove": "data26_jpg.rf.6b3e734e6c76beb7b798d37a660faa83.jpg",
            "reason": "Hai bounding box gần tương đương; giữ bản đại diện bên trái."
        },
        {
            "group_id": "DUP_002",
            "class_id": 21,
            "keep_split": "train",
            "keep": "data17_jpg.rf.32e6c76e6003b8f471c0614e7f8875fc.jpg",
            "remove_split": "train",
            "remove": "58a0fa8ac74a4ace5d050ab113987230_jpg.rf.23f8b5f33d264646f8f9c6dc4c78593b.jpg",
            "reason": "Giữ bounding box bên phải, có vẻ gọn quanh sản phẩm."
        },
        {
            "group_id": "DUP_003",
            "class_id": 23,
            "keep_split": "train",
            "keep": "5b2e0d21fbe3f1a1ab6ca5ffa3c7b6b9_jpg.rf.b2f41ceb53c35320a8f8b36347318eb9.jpg",
            "remove_split": "train",
            "remove": "data6_jpg.rf.bd76244cb595af577175d4a323c8f76a.jpg",
            "reason": "Hai bounding box gần tương đương; giữ bản đại diện bên trái."
        },
        {
            "group_id": "DUP_004",
            "class_id": 22,
            "keep_split": "train",
            "keep": "7fdf48013331d3e9b54c3d2dbe719f24_jpg.rf.4943bee896f93deaab5cd312ac7a85a7.jpg",
            "remove_split": "train",
            "remove": "data11_jpg.rf.76a9a6635ba35d2c1711bd25d9314e20.jpg",
            "reason": "Giữ bounding box bên trái, có vẻ sát phạm vi sản phẩm hơn."
        },
        {
            "group_id": "DUP_005",
            "class_id": 54,
            "keep_split": "train",
            "keep": "data14_jpg.rf.ce7c17001d9dbc535ecf766ede8f1ddc.jpg",
            "remove_split": "train",
            "remove": "9yxxg0_jpg.rf.1d4f26676c83ab6312d89deca98af32c.jpg",
            "reason": "Giữ bounding box bên phải, có vẻ bao phủ sản phẩm đầy đủ."
        },
        {
            "group_id": "DUP_006",
            "class_id": 19,
            "keep_split": "train",
            "keep": "data34_jpg.rf.b671d198b71e66803a8f6966e6322177.jpg",
            "remove_split": "train",
            "remove": "c4284602037cfa484a70daa9fc22f5a0_jpg.rf.5a24b609894889984e4108e50ca071c0.jpg",
            "reason": "Giữ bounding box bên phải, có vẻ bao phủ mép sản phẩm tốt hơn."
        },
        {
            "group_id": "DUP_007",
            "class_id": 36,
            "keep_split": "train",
            "keep": "data42_jpg.rf.84771b98c684af7c928090f616731ebf.jpg",
            "remove_split": "train",
            "remove": "images-4-_jpg.rf.0425702811301f0b4e94f0e938ad8dea.jpg",
            "reason": "Giữ bounding box bên trái, có vẻ bao phủ sản phẩm đầy đủ hơn."
        },
        {
            "group_id": "DUP_008",
            "class_id": 40,
            "keep_split": "train",
            "keep": "data54_jpg.rf.632d9ad6bc27a31fc6306c86ba7cacc8.jpg",
            "remove_split": "train",
            "remove": "product13-635621013780365056_jpg.rf.e4fc0b3401913ca58c7a2c3bea68fc07.jpg",
            "reason": "Hai box gần tương đương; giữ bản bên trái làm đại diện."
        },
        {
            "group_id": "DUP_009",
            "class_id": 33,
            "keep_split": "valid",
            "keep": "cafe_bich_huukhanh_dacbiet_3_jpg.rf.7c2c856b1f11d59d0f02777e8b72276c.jpg",
            "remove_split": "train",
            "remove": "data70_jpg.rf.86d31d001d6d35a265b27ee39d6b3235.jpg",
            "reason": "Giữ bản Validation để tránh ảnh trùng xuất hiện đồng thời trong Train và Validation."
        }
    ]

    rows = []

    for item in decisions:
        for action, split_key, image_key, reason in [
            ("KEEP", "keep_split", "keep", "Ảnh đại diện được chọn."),
            ("QUARANTINE", "remove_split", "remove",
             "Ảnh trùng được cách ly, không xóa vĩnh viễn.")
        ]:
            split = item[split_key]
            image_name = item[image_key]
            label_name = Path(image_name).stem + ".txt"

            image_path = RAW / split / "images" / image_name
            label_path = RAW / split / "labels" / label_name

            if not image_path.exists():
                raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

            if not label_path.exists():
                raise FileNotFoundError(f"Không tìm thấy nhãn: {label_path}")

            content = label_path.read_text(encoding="utf-8").strip()
            if not content:
                raise ValueError(f"Nhãn rỗng: {label_path}")

            class_ids = {
                int(line.split()[0])
                for line in content.splitlines()
                if line.strip()
            }

            if class_ids != {item["class_id"]}:
                raise ValueError(
                    f"Class ID không khớp tại {label_name}: {class_ids}"
                )

            rows.append({
                "group_id": item["group_id"],
                "class_id": item["class_id"],
                "action": action,
                "source_split": split,
                "image": image_name,
                "label": label_name,
                "reason": item["reason"] if action == "KEEP" else reason,
                "status": "PROPOSED_REVIEWED"
            })

    output = OUT / "cleaning_decisions.csv"

    with open(output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("===== CLEANING DECISIONS =====")
    print("Số nhóm:", len(decisions))
    print("Số ảnh giữ:", sum(r["action"] == "KEEP" for r in rows))
    print("Số ảnh cách ly dự kiến:", sum(r["action"] == "QUARANTINE" for r in rows))
    print("Đã kiểm tra tồn tại ảnh và nhãn:", len(rows), "cặp")
    print("CSV:", output)
    print("Dữ liệu Raw đã thay đổi: Không")

def run_build_clean_dataset():
    """Original script 05: copy clean data and quarantine duplicate/empty-label files."""
    from pathlib import Path
    from collections import defaultdict
    import csv
    import json
    import shutil
    import hashlib
    import yaml

    # ==================================================
    # 1. PATH
    # ==================================================
    PROJECT = Path(__file__).resolve().parents[1]
    RAW = PROJECT / "dataset/raw/vietnamese_productions"
    TARGET = PROJECT / "dataset/processed/vietnamese_retail"

    TABLES = PROJECT / "reports/preprocessing/tables"
    LOGS = PROJECT / "reports/preprocessing/logs"

    TABLES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    SPLITS = ["train", "valid", "test"]
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Chỉ chạy khi Processed mới chưa có dữ liệu.
    if any(p.is_file() for p in TARGET.rglob("*")):
        raise RuntimeError(
            f"Processed không trống: {TARGET}\n"
            "Dừng để tránh ghi đè dữ liệu."
        )

    # ==================================================
    # 2. ĐỌC QUYẾT ĐỊNH LÀM SẠCH
    # ==================================================
    decision_file = TABLES / "cleaning_decisions.csv"

    with open(decision_file, encoding="utf-8-sig") as f:
        decisions = list(csv.DictReader(f))

    quarantine_duplicates = {
        (r["source_split"], r["image"]): r
        for r in decisions if r["action"] == "QUARANTINE"
    }

    keep_records = [
        r for r in decisions if r["action"] == "KEEP"
    ]

    if len(keep_records) != 9 or len(quarantine_duplicates) != 9:
        raise ValueError("Số quyết định ảnh trùng không đúng 9 KEEP / 9 QUARANTINE")

    # ==================================================
    # 3. KIỂM TRA NGUỒN TRƯỚC KHI SAO CHÉP
    # ==================================================
    source_pairs = {}

    for split in SPLITS:
        image_dir = RAW / split / "images"
        label_dir = RAW / split / "labels"

        images = [
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        labels = list(label_dir.glob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        if image_stems != label_stems:
            raise RuntimeError(
                f"{split}: ảnh và nhãn không khớp."
            )

        for img in images:
            key = (split, img.name)
            label = label_dir / f"{img.stem}.txt"

            if key in source_pairs:
                raise RuntimeError(f"Trùng tên nguồn: {key}")

            source_pairs[key] = (img, label)

    # Kiểm tra các quyết định có thực sự tồn tại
    for record in decisions:
        key = (record["source_split"], record["image"])

        if key not in source_pairs:
            raise FileNotFoundError(f"Không tìm thấy ảnh theo quyết định: {key}")

    # Kiểm tra mỗi nhóm chỉ có một KEEP và một QUARANTINE
    group_actions = defaultdict(list)

    for record in decisions:
        group_actions[record["group_id"]].append(record["action"])

    for group_id, actions in group_actions.items():
        if sorted(actions) != ["KEEP", "QUARANTINE"]:
            raise ValueError(f"Quyết định không hợp lệ: {group_id}")

    # ==================================================
    # 4. TẠO THƯ MỤC VÀ SAO CHÉP DỮ LIỆU
    # ==================================================
    for split in SPLITS:
        for kind in ["images", "labels"]:
            (TARGET / split / kind).mkdir(parents=True, exist_ok=True)

    duplicate_backup = TARGET / "_quarantine" / "duplicates"
    empty_backup = TARGET / "_quarantine" / "empty_labels"

    manifest = []
    summary = {}

    for split in SPLITS:
        kept_images = 0
        kept_objects = 0
        duplicate_count = 0
        empty_count = 0

        for key, (img, label) in source_pairs.items():
            source_split, image_name = key

            if source_split != split:
                continue

            label_content = label.read_text(
                encoding="utf-8", errors="replace"
            ).strip()

            # ------------------------------------------
            # 4.1. Ảnh trùng đã có quyết định cách ly
            # ------------------------------------------
            if key in quarantine_duplicates:
                record = quarantine_duplicates[key]

                dest_img_dir = duplicate_backup / split / "images"
                dest_label_dir = duplicate_backup / split / "labels"

                dest_img_dir.mkdir(parents=True, exist_ok=True)
                dest_label_dir.mkdir(parents=True, exist_ok=True)

                shutil.copy2(img, dest_img_dir / img.name)
                shutil.copy2(label, dest_label_dir / label.name)

                duplicate_count += 1

                manifest.append({
                    "split": split,
                    "image": img.name,
                    "label": label.name,
                    "status": "QUARANTINED_DUPLICATE",
                    "reason": record["reason"]
                })
                continue

            # ------------------------------------------
            # 4.2. Nhãn rỗng: giữ riêng để gán nhãn sau
            # ------------------------------------------
            if not label_content:
                dest_img_dir = empty_backup / split / "images"
                dest_label_dir = empty_backup / split / "labels"

                dest_img_dir.mkdir(parents=True, exist_ok=True)
                dest_label_dir.mkdir(parents=True, exist_ok=True)

                shutil.copy2(img, dest_img_dir / img.name)
                shutil.copy2(label, dest_label_dir / label.name)

                empty_count += 1

                manifest.append({
                    "split": split,
                    "image": img.name,
                    "label": label.name,
                    "status": "QUARANTINED_EMPTY_LABEL",
                    "reason": "Chưa có bounding box; cần kiểm tra và gán nhãn thủ công."
                })
                continue

            # ------------------------------------------
            # 4.3. Dữ liệu hợp lệ: sao chép vào Processed
            # ------------------------------------------
            dest_img = TARGET / split / "images" / img.name
            dest_label = TARGET / split / "labels" / label.name

            shutil.copy2(img, dest_img)
            shutil.copy2(label, dest_label)

            kept_images += 1
            kept_objects += len(label_content.splitlines())

            manifest.append({
                "split": split,
                "image": img.name,
                "label": label.name,
                "status": "KEPT",
                "reason": "Ảnh và nhãn hợp lệ."
            })

        summary[split] = {
            "raw_images": sum(
                1 for k in source_pairs if k[0] == split
            ),
            "processed_images": kept_images,
            "duplicate_quarantined": duplicate_count,
            "empty_label_quarantined": empty_count,
            "processed_objects": kept_objects
        }

    # ==================================================
    # 5. TẠO DATA.YAML CHO DATASET MỚI
    # ==================================================
    with open(RAW / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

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

    # ==================================================
    # 6. KIỂM TRA SAU KHI SAO CHÉP
    # ==================================================
    post_hashes = defaultdict(list)

    for split in SPLITS:
        image_dir = TARGET / split / "images"
        label_dir = TARGET / split / "labels"

        images = list(image_dir.iterdir())
        labels = list(label_dir.glob("*.txt"))

        if len(images) != len(labels):
            raise RuntimeError(f"{split}: số ảnh và nhãn không khớp")

        label_stems = {p.stem for p in labels}
        image_stems = {p.stem for p in images}

        if label_stems != image_stems:
            raise RuntimeError(f"{split}: phát hiện ảnh thiếu nhãn hoặc ngược lại")

        for img in images:
            digest = hashlib.sha256(img.read_bytes()).hexdigest()
            post_hashes[digest].append(f"{split}/{img.name}")

    remaining_duplicates = [
        files for files in post_hashes.values() if len(files) > 1
    ]

    if remaining_duplicates:
        raise RuntimeError(
            f"Vẫn còn {len(remaining_duplicates)} nhóm ảnh trùng trong Processed"
        )

    # ==================================================
    # 7. XUẤT MANIFEST VÀ BẢNG TRƯỚC / SAU
    # ==================================================
    manifest_path = TABLES / "processed_manifest.csv"

    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "image", "label", "status", "reason"]
        )
        writer.writeheader()
        writer.writerows(manifest)

    summary_rows = []

    for split, values in summary.items():
        summary_rows.append({
            "split": split,
            **values,
            "image_label_pairs_validated": values["processed_images"]
        })

    with open(
        TABLES / "cleaning_before_after.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    report = {
        "raw_images": len(source_pairs),
        "processed_images": sum(
            v["processed_images"] for v in summary.values()
        ),
        "duplicate_quarantined": sum(
            v["duplicate_quarantined"] for v in summary.values()
        ),
        "empty_label_quarantined": sum(
            v["empty_label_quarantined"] for v in summary.values()
        ),
        "remaining_duplicate_groups": 0,
        "raw_modified": False,
        "splits": summary
    }

    with open(
        TABLES / "processed_build_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    log_lines = [
        "CLEAN DATASET BUILD LOG",
        "Raw data modified: False",
        f"Total raw images: {len(source_pairs)}",
        f"Total retained: {report['processed_images']}",
        f"Duplicate quarantined: {report['duplicate_quarantined']}",
        f"Empty-label quarantined: {report['empty_label_quarantined']}",
        "Remaining exact duplicate groups: 0",
        ""
    ]

    for split, values in summary.items():
        log_lines.append(f"{split}: {values}")

    (LOGS / "05_build_clean_dataset.log").write_text(
        "\n".join(log_lines),
        encoding="utf-8"
    )

    print("\n===== CLEAN DATASET BUILD COMPLETED =====")

    for split, values in summary.items():
        print(
            f"{split.upper()}: "
            f"Raw={values['raw_images']} | "
            f"Kept={values['processed_images']} | "
            f"Duplicate backup={values['duplicate_quarantined']} | "
            f"Empty backup={values['empty_label_quarantined']}"
        )

    print("\nTổng ảnh Raw:", report["raw_images"])
    print("Ảnh giữ trong Processed:", report["processed_images"])
    print("Ảnh trùng cách ly:", report["duplicate_quarantined"])
    print("Ảnh nhãn rỗng cách ly:", report["empty_label_quarantined"])
    print("Nhóm trùng còn lại:", report["remaining_duplicate_groups"])
    print("Manifest:", manifest_path)
    print("Data YAML:", TARGET / "data.yaml")
    print("Raw data modified:", report["raw_modified"])
    print("=========================================")


def main():
    print("\n========== STAGE 2: BUILD CLEAN DATASET ==========")
    run_create_cleaning_decisions()
    project = Path(__file__).resolve().parents[1]
    target = project / "dataset/processed/vietnamese_retail"
    if target.exists() and any(item.is_file() for item in target.rglob("*")):
        print("Đã có dữ liệu tại:", target)
        print("Bỏ qua bước tạo lại để tránh ghi đè Dataset hiện có.")
    else:
        run_build_clean_dataset()
    print("\nStage 2 completed.")


if __name__ == "__main__":
    main()
