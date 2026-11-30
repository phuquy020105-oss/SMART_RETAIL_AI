"""Consolidated preprocessing stage for SMART_RETAIL_AI.

Original processing logic is retained in isolated functions to avoid
variable collisions between the former standalone scripts.
"""
from pathlib import Path


# STAGE 4 — IMAGE ENHANCEMENT EXPERIMENTS AND RESIZE/NORMALIZE DEMO

def run_image_experiment_12():
    """Original script 10: initial 12-image experiment."""
    from pathlib import Path
    from collections import defaultdict
    from PIL import Image, ImageDraw
    import cv2
    import numpy as np
    import csv
    import json
    import random

    # ==================================================
    # 1. CONFIGURATION
    # ==================================================
    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"

    OUT = PROJECT / "reports/preprocessing"
    FIGURES = OUT / "figures/image_enhancement"
    TABLES = OUT / "tables"
    LOGS = OUT / "logs"

    for folder in [FIGURES, TABLES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    SEED = 42
    SAMPLE_PER_GROUP = 4

    # ==================================================
    # 2. IMAGE PROCESSING METHODS
    # ==================================================
    def gamma_correction(image, gamma=0.7):
        """Điều chỉnh độ sáng bằng phép biến đổi Gamma."""
        lut = np.array([
            min(255, int(((i / 255.0) ** gamma) * 255))
            for i in range(256)
        ], dtype=np.uint8)

        return cv2.LUT(image, lut)


    def apply_clahe(image):
        """Tăng tương phản cục bộ trên kênh sáng LAB."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced_l = clahe.apply(l_channel)

        result = cv2.merge([
            enhanced_l, a_channel, b_channel
        ])

        return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


    def median_denoising(image):
        """Khử nhiễu bằng bộ lọc trung vị 3x3."""
        return cv2.medianBlur(image, 3)


    # ==================================================
    # 3. IMAGE QUALITY DESCRIPTORS
    # ==================================================
    def calculate_metrics(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        mean_brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        sharpness = float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        )

        histogram = cv2.calcHist(
            [gray], [0], None, [256], [0, 256]
        ).flatten()

        probabilities = histogram / histogram.sum()
        probabilities = probabilities[probabilities > 0]

        entropy = float(
            -np.sum(probabilities * np.log2(probabilities))
        )

        return {
            "brightness_mean": round(mean_brightness, 3),
            "contrast_std": round(contrast, 3),
            "sharpness_laplacian_var": round(sharpness, 3),
            "entropy": round(entropy, 3)
        }


    # ==================================================
    # 4. COLLECT TRAIN IMAGES
    # ==================================================
    image_dir = DATA / "train/images"

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    image_files = sorted([
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    ])

    if len(image_files) < SAMPLE_PER_GROUP * 3:
        raise ValueError("Không đủ ảnh để tạo mẫu thực nghiệm.")

    records = []

    print("Đang khảo sát độ sáng ảnh Train...")

    for path in image_files:
        image = cv2.imread(str(path))

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        records.append({
            "path": path,
            "brightness": float(np.mean(gray))
        })

    if len(records) < SAMPLE_PER_GROUP * 3:
        raise ValueError("Không đủ ảnh đọc được.")

    records.sort(key=lambda r: r["brightness"])

    # ==================================================
    # 5. SELECT REPRESENTATIVE SAMPLES
    # ==================================================
    dark_samples = records[:SAMPLE_PER_GROUP]

    median_value = np.median([
        r["brightness"] for r in records
    ])

    median_candidates = sorted(
        records,
        key=lambda r: abs(r["brightness"] - median_value)
    )

    selected = list(dark_samples)
    selected_paths = {r["path"] for r in selected}

    for item in median_candidates:
        if item["path"] not in selected_paths:
            selected.append(item)
            selected_paths.add(item["path"])

        if len(selected) == SAMPLE_PER_GROUP * 2:
            break

    bright_candidates = list(reversed(records))

    for item in bright_candidates:
        if item["path"] not in selected_paths:
            selected.append(item)
            selected_paths.add(item["path"])

        if len(selected) == SAMPLE_PER_GROUP * 3:
            break

    sample_groups = {}

    for index, item in enumerate(selected):
        if index < SAMPLE_PER_GROUP:
            group = "dark"
        elif index < SAMPLE_PER_GROUP * 2:
            group = "median"
        else:
            group = "bright"

        sample_groups[item["path"]] = group

    # ==================================================
    # 6. RUN EXPERIMENTS
    # ==================================================
    metrics_rows = []
    montage_items = []
    log_lines = [
        "IMAGE PREPROCESSING EXPERIMENT LOG",
        f"Dataset: {DATA}",
        f"Random seed: {SEED}",
        f"Selected images: {len(selected)}",
        ""
    ]

    methods = {
        "original": lambda x: x.copy(),
        "gamma_0.7": lambda x: gamma_correction(x, 0.7),
        "clahe": apply_clahe,
        "median_3x3": median_denoising
    }

    for index, item in enumerate(selected, 1):
        image_path = item["path"]
        group = sample_groups[image_path]

        original = cv2.imread(str(image_path))

        if original is None:
            continue

        height, width = original.shape[:2]

        sample_name = f"sample_{index:02d}"
        sample_output = FIGURES / sample_name
        sample_output.mkdir(parents=True, exist_ok=True)

        log_lines.append(
            f"{sample_name}: {image_path.name} | "
            f"group={group} | brightness={item['brightness']:.3f}"
        )

        for method_name, method in methods.items():
            result = method(original)

            result_h, result_w = result.shape[:2]

            if (result_h, result_w) != (height, width):
                raise RuntimeError(
                    f"{method_name} làm thay đổi kích thước ảnh."
                )

            output_path = sample_output / f"{method_name}.png"

            if not cv2.imwrite(str(output_path), result):
                raise RuntimeError(f"Không thể lưu ảnh: {output_path}")

            metrics = calculate_metrics(result)

            metrics_rows.append({
                "sample_id": sample_name,
                "source_image": image_path.name,
                "brightness_group": group,
                "method": method_name,
                "width": result_w,
                "height": result_h,
                **metrics
            })

            # Tạo ảnh dùng cho bảng so sánh
            rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)

            montage_items.append({
                "sample": sample_name,
                "method": method_name,
                "image": pil_image
            })

    # ==================================================
    # 7. EXPORT METRICS CSV
    # ==================================================
    metrics_file = TABLES / "image_enhancement_metrics.csv"

    with open(
        metrics_file, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(metrics_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(metrics_rows)

    # ==================================================
    # 8. CREATE COMPARISON CONTACT SHEET
    # ==================================================
    tile_w = 300
    tile_h = 245
    header_h = 28

    columns = 4
    total_rows = len(selected)

    sheet = Image.new(
        "RGB",
        (tile_w * columns, (tile_h + header_h) * total_rows),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, sample in enumerate(selected, 1):
        sample_id = f"sample_{index:02d}"
        current_items = [
            x for x in montage_items
            if x["sample"] == sample_id
        ]

        for col, item in enumerate(current_items):
            x = col * tile_w
            y = (index - 1) * (tile_h + header_h)

            title = item["method"]
            draw.text(
                (x + 8, y + 7),
                f"{sample_id} | {title}",
                fill="black"
            )

            thumb = item["image"].copy()
            thumb.thumbnail((tile_w - 12, tile_h - 8))

            px = x + (tile_w - thumb.width) // 2
            py = y + header_h + (tile_h - thumb.height) // 2

            sheet.paste(thumb, (px, py))

    montage_path = FIGURES / "image_enhancement_comparison.png"
    sheet.save(montage_path)

    # ==================================================
    # 9. SUMMARIZE METRICS
    # ==================================================
    method_summary = defaultdict(list)

    for row in metrics_rows:
        method_summary[row["method"]].append(row)

    summary = {}

    for method, values in method_summary.items():
        summary[method] = {
            key: round(
                float(np.mean([r[key] for r in values])), 3
            )
            for key in [
                "brightness_mean",
                "contrast_std",
                "sharpness_laplacian_var",
                "entropy"
            ]
        }

    summary_data = {
        "dataset": "Vietnamese Retail Stratified",
        "sample_count": len(selected),
        "sample_selection": {
            "dark": SAMPLE_PER_GROUP,
            "median": SAMPLE_PER_GROUP,
            "bright": SAMPLE_PER_GROUP
        },
        "methods": [
            "original",
            "gamma_0.7",
            "clahe",
            "median_3x3"
        ],
        "method_metrics_average": summary,
        "geometry_preserved": True,
        "annotations_modified": False,
        "full_dataset_modified": False,
        "note": (
            "This is an exploratory sample experiment. "
            "Image statistics do not prove improved object detection."
        )
    }

    json_path = TABLES / "image_enhancement_summary.json"

    json_path.write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    # ==================================================
    # 10. CREATE MARKDOWN REPORT
    # ==================================================
    report = [
        "# IMAGE PREPROCESSING EXPERIMENT",
        "",
        "## 1. Objective",
        "Khảo sát tác động của một số phương pháp xử lý ảnh "
        "trên các mẫu đại diện từ tập Train.",
        "",
        "## 2. Sample selection",
        f"- Total samples: {len(selected)}",
        f"- Dark images: {SAMPLE_PER_GROUP}",
        f"- Median-brightness images: {SAMPLE_PER_GROUP}",
        f"- Bright images: {SAMPLE_PER_GROUP}",
        "",
        "## 3. Processing methods",
        "- Original: ảnh gốc.",
        "- Gamma Correction (gamma=0.7): tăng độ sáng.",
        "- CLAHE (clipLimit=2.0, tileGridSize=8x8): "
        "tăng tương phản cục bộ.",
        "- Median Filtering (3x3): khử nhiễu bằng lọc trung vị.",
        "",
        "## 4. Evaluation descriptors",
        "- Brightness mean: độ sáng trung bình.",
        "- Contrast standard deviation: độ phân tán cường độ sáng.",
        "- Laplacian variance: chỉ số tham khảo về độ sắc nét.",
        "- Entropy: độ đa dạng thông tin cường độ ảnh.",
        "",
        "Các chỉ số trên là thống kê ảnh không có ảnh tham chiếu, "
        "không phải bằng chứng trực tiếp rằng mô hình nhận diện tốt hơn.",
        "",
        "## 5. Results",
        "| Method | Brightness | Contrast | Sharpness | Entropy |",
        "|---|---:|---:|---:|---:|"
    ]

    for method, values in summary.items():
        report.append(
            f"| {method} | {values['brightness_mean']} "
            f"| {values['contrast_std']} "
            f"| {values['sharpness_laplacian_var']} "
            f"| {values['entropy']} |"
        )

    report += [
        "",
        "## 6. Generated visual evidence",
        "- figures/image_enhancement_comparison.png",
        "- figures/image_enhancement/sample_XX/",
        "",
        "## 7. Notes",
        "- Ảnh gốc trong dataset không bị sửa đổi.",
        "- Kích thước và hình học của ảnh được giữ nguyên.",
        "- Annotation không bị thay đổi.",
        "- Chưa áp dụng phương pháp nào lên toàn bộ dataset.",
        "- Cần thực nghiệm YOLO để xác định phương pháp nào thực sự cải thiện nhận diện."
    ]

    report_path = OUT / "10_image_preprocessing_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # ==================================================
    # 11. LOG
    # ==================================================
    log_lines.append("")
    log_lines.append(f"Metrics CSV: {metrics_file}")
    log_lines.append(f"Comparison image: {montage_path}")
    log_lines.append("Full dataset modified: False")
    log_lines.append("Annotations modified: False")

    (LOGS / "10_image_preprocessing_experiments.log").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )

    # ==================================================
    # 12. PRINT RESULT
    # ==================================================
    print("\n===== IMAGE PREPROCESSING EXPERIMENT =====")
    print("Samples:", len(selected))

    for group in ["dark", "median", "bright"]:
        count = sum(
            value == group for value in sample_groups.values()
        )
        print(f"{group.capitalize()} samples:", count)

    print("\nMETHOD METRICS:")
    for method, values in summary.items():
        print(f"\n{method}:")
        for key, value in values.items():
            print(f"  {key}: {value}")

    print("\nMetrics CSV:", metrics_file)
    print("Comparison PNG:", montage_path)
    print("Summary JSON:", json_path)
    print("Report:", report_path)
    print("Full dataset modified: False")
    print("==========================================")

def run_image_experiment_60():
    """Original script 10-60: expanded 60-image experiment."""
    from pathlib import Path
    from collections import defaultdict
    from PIL import Image, ImageDraw
    import cv2
    import numpy as np
    import csv
    import json
    import random

    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"
    OUT = PROJECT / "reports/preprocessing"

    TABLES = OUT / "tables"
    FIGURES = OUT / "figures/image_enhancement_60"
    LOGS = OUT / "logs"

    for folder in [TABLES, FIGURES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    SEED = 42
    SAMPLES_PER_GROUP = 20
    rng = random.Random(SEED)

    # 1. Các phương pháp xử lý ảnh
    def gamma_correction(image, gamma=0.7):
        lut = np.array([
            min(255, int(((i / 255.0) ** gamma) * 255))
            for i in range(256)
        ], dtype=np.uint8)
        return cv2.LUT(image, lut)


    def apply_clahe(image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        result = cv2.merge([clahe.apply(l), a, b])
        return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


    def median_filter(image):
        return cv2.medianBlur(image, 3)


    methods = {
        "original": lambda x: x.copy(),
        "gamma_0.7": lambda x: gamma_correction(x, 0.7),
        "clahe": apply_clahe,
        "median_3x3": median_filter
    }

    # 2. Chọn ảnh từ Train
    image_dir = DATA / "train/images"

    files = sorted([
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    ])

    brightness_data = []

    print("Đang phân tích độ sáng của ảnh Train...")

    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness_data.append({
            "path": path,
            "brightness": float(np.mean(gray))
        })

    if len(brightness_data) < 60:
        raise RuntimeError("Không đủ ảnh hợp lệ để thực nghiệm.")

    values = [r["brightness"] for r in brightness_data]
    q33, q67 = np.quantile(values, [1/3, 2/3])

    groups = {
        "dark": [],
        "medium": [],
        "bright": []
    }

    for item in brightness_data:
        b = item["brightness"]

        if b <= q33:
            groups["dark"].append(item)
        elif b <= q67:
            groups["medium"].append(item)
        else:
            groups["bright"].append(item)

    # 3. Lấy mẫu ngẫu nhiên có seed cố định
    selected = []

    for group_name, items in groups.items():
        if len(items) < SAMPLES_PER_GROUP:
            raise RuntimeError(
                f"Nhóm {group_name} chỉ có {len(items)} ảnh."
            )

        sample = rng.sample(items, SAMPLES_PER_GROUP)

        for item in sample:
            selected.append({
                **item,
                "group": group_name
            })

    print("\n===== SAMPLE SELECTION =====")
    print("Dark:", len(groups["dark"]), "ảnh khả dụng")
    print("Medium:", len(groups["medium"]), "ảnh khả dụng")
    print("Bright:", len(groups["bright"]), "ảnh khả dụng")
    print("Ảnh được chọn:", len(selected))

    # 4. Hàm tính thông số ảnh
    def image_metrics(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        hist = cv2.calcHist(
            [gray], [0], None, [256], [0, 256]
        ).flatten()

        prob = hist / hist.sum()
        prob = prob[prob > 0]

        entropy = -np.sum(prob * np.log2(prob))

        return {
            "brightness_mean": float(np.mean(gray)),
            "contrast_std": float(np.std(gray)),
            "sharpness": float(
                cv2.Laplacian(gray, cv2.CV_64F).var()
            ),
            "entropy": float(entropy)
        }

    # 5. Thực nghiệm 240 phiên bản ảnh
    rows = []
    comparison_data = defaultdict(list)
    log_lines = [
        "60-IMAGE PREPROCESSING EXPERIMENT",
        f"Seed: {SEED}",
        f"Quantile 33%: {q33:.3f}",
        f"Quantile 67%: {q67:.3f}",
        ""
    ]

    for index, item in enumerate(selected, 1):
        source = item["path"]
        group = item["group"]

        original = cv2.imread(str(source))
        h, w = original.shape[:2]

        sample_id = f"{group}_{index:02d}"
        sample_dir = FIGURES / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        for method_name, method in methods.items():
            result = method(original)

            if result.shape[:2] != (h, w):
                raise RuntimeError(
                    f"Kích thước bị thay đổi: {sample_id}/{method_name}"
                )

            output = sample_dir / f"{method_name}.png"

            if not cv2.imwrite(str(output), result):
                raise RuntimeError(f"Không lưu được {output}")

            metrics = image_metrics(result)

            rows.append({
                "sample_id": sample_id,
                "source_image": source.name,
                "brightness_group": group,
                "method": method_name,
                "width": w,
                "height": h,
                **{
                    key: round(value, 4)
                    for key, value in metrics.items()
                }
            })

            rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            comparison_data[group].append({
                "sample_id": sample_id,
                "method": method_name,
                "image": Image.fromarray(rgb)
            })

        log_lines.append(
            f"{sample_id} | {source.name} | {group} | "
            f"brightness={item['brightness']:.3f}"
        )

    # 6. Xuất dữ liệu CSV chi tiết
    detail_csv = TABLES / "image_enhancement_60_metrics.csv"

    with open(detail_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 7. Tổng hợp trung bình theo nhóm độ sáng và phương pháp
    summary_rows = []

    for group in ["dark", "medium", "bright"]:
        for method_name in methods:
            subset = [
                r for r in rows
                if r["brightness_group"] == group
                and r["method"] == method_name
            ]

            summary_rows.append({
                "brightness_group": group,
                "method": method_name,
                "sample_count": len(subset),
                **{
                    metric: round(
                        float(np.mean([r[metric] for r in subset])), 4
                    )
                    for metric in [
                        "brightness_mean",
                        "contrast_std",
                        "sharpness",
                        "entropy"
                    ]
                }
            })

    summary_csv = TABLES / "image_enhancement_60_summary.csv"

    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # 8. Tạo contact sheet riêng cho từng nhóm
    tile_w = 220
    tile_h = 155
    header_h = 24
    methods_order = list(methods.keys())

    for group in ["dark", "medium", "bright"]:
        group_items = [
            item for item in comparison_data[group]
            if item["method"] == "original"
        ]

        group_items.sort(key=lambda x: x["sample_id"])

        height = len(group_items) * (tile_h + header_h)

        sheet = Image.new(
            "RGB", (tile_w * 4, height), "white"
        )
        draw = ImageDraw.Draw(sheet)

        for i, item in enumerate(group_items):
            sample_id = item["sample_id"]
            y = i * (tile_h + header_h)

            for j, method_name in enumerate(methods_order):
                source_item = next(
                    x for x in comparison_data[group]
                    if x["sample_id"] == sample_id
                    and x["method"] == method_name
                )

                x = j * tile_w
                draw.text(
                    (x + 5, y + 5),
                    f"{sample_id} | {method_name}",
                    fill="black"
                )

                thumb = source_item["image"].copy()
                thumb.thumbnail((tile_w - 8, tile_h - 5))

                px = x + (tile_w - thumb.width) // 2
                py = y + header_h + (tile_h - thumb.height) // 2

                sheet.paste(thumb, (px, py))

        sheet.save(FIGURES / f"{group}_comparison.png")

    # 9. Báo cáo Markdown
    report = [
        "# IMAGE PREPROCESSING EXPERIMENT - 60 SAMPLES",
        "",
        "## 1. Experimental design",
        "- Total samples: 60",
        "- Dark: 20 images",
        "- Medium: 20 images",
        "- Bright: 20 images",
        "- Sampling: random sampling with fixed seed 42",
        "- Images are selected from the cleaned Train set.",
        "",
        "## 2. Image enhancement methods",
        "- Original",
        "- Gamma Correction: gamma = 0.7",
        "- CLAHE: clipLimit = 2.0, grid = 8x8",
        "- Median Filtering: kernel = 3x3",
        "",
        "## 3. Results by brightness group",
        "| Group | Method | Brightness | Contrast | Sharpness | Entropy |",
        "|---|---|---:|---:|---:|---:|"
    ]

    for r in summary_rows:
        report.append(
            f"| {r['brightness_group']} | {r['method']} "
            f"| {r['brightness_mean']} "
            f"| {r['contrast_std']} "
            f"| {r['sharpness']} "
            f"| {r['entropy']} |"
        )

    report += [
        "",
        "## 4. Visual comparison",
        "- dark_comparison.png",
        "- medium_comparison.png",
        "- bright_comparison.png",
        "",
        "## 5. Limitations",
        "- This experiment measures image statistics, not detection accuracy.",
        "- Object detection performance must be evaluated using YOLO metrics.",
        "- No original image, annotation, or processed training dataset was modified."
    ]

    report_path = OUT / "10_image_preprocessing_report_60.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # 10. JSON và log
    json_path = TABLES / "image_enhancement_60_summary.json"

    json_path.write_text(
        json.dumps({
            "seed": SEED,
            "sample_count": len(selected),
            "groups": {
                "dark": 20,
                "medium": 20,
                "bright": 20
            },
            "quantile_thresholds": {
                "q33": float(q33),
                "q67": float(q67)
            },
            "methods": list(methods.keys()),
            "results": summary_rows,
            "full_dataset_modified": False,
            "annotations_modified": False
        }, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    log_lines += [
        "",
        f"Detailed metrics: {detail_csv}",
        f"Summary CSV: {summary_csv}",
        f"Report: {report_path}",
        "Full training dataset modified: False",
        "Annotations modified: False"
    ]

    (LOGS / "10_image_preprocessing_60.log").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )

    print("\n===== 60 IMAGE EXPERIMENT COMPLETED =====")
    print("Total samples:", len(selected))
    print("Total image versions:", len(rows))
    print("Methods:", len(methods))
    print("Detail CSV:", detail_csv)
    print("Summary CSV:", summary_csv)
    print("JSON:", json_path)
    print("Report:", report_path)
    print("Figures:", FIGURES)
    print("Training dataset modified: False")
    print("========================================")

def run_resize_normalize_demo():
    """Original script 15: 1-image-per-split Letterbox and normalization demonstration."""
    from pathlib import Path
    from PIL import Image, ImageDraw
    import cv2
    import numpy as np
    import random
    import csv
    import json
    import yaml

    # ==========================================
    # 1. CONFIGURATION
    # ==========================================
    PROJECT = Path(__file__).resolve().parents[1]
    DATA = PROJECT / "dataset/processed/vietnamese_retail_stratified"
    OUT = PROJECT / "reports/preprocessing"

    FIGURES = OUT / "figures/resize_normalize"
    TABLES = OUT / "tables"
    LOGS = OUT / "logs"

    for folder in [FIGURES, TABLES, LOGS]:
        folder.mkdir(parents=True, exist_ok=True)

    TARGET_SIZE = 640
    SEED = 42
    rng = random.Random(SEED)

    # ==========================================
    # 2. READ DATA.YAML
    # ==========================================
    with open(DATA / "data.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    NC = int(config["nc"])
    raw_names = config["names"]

    if isinstance(raw_names, dict):
        CLASS_NAMES = {int(k): str(v) for k, v in raw_names.items()}
    else:
        CLASS_NAMES = {i: str(v) for i, v in enumerate(raw_names)}

    # ==========================================
    # 3. READ YOLO LABELS
    # ==========================================
    def read_boxes(path):
        boxes = []

        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Label sai định dạng: {path}")

            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            boxes.append((cls, cx, cy, bw, bh))

        return boxes


    # ==========================================
    # 4. LETTERBOX RESIZE
    # ==========================================
    def letterbox(image, boxes, target=640):
        h, w = image.shape[:2]

        scale = min(target / w, target / h)

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )

        pad_w = target - new_w
        pad_h = target - new_h

        left = int(round(pad_w / 2 - 0.1))
        right = int(round(pad_w / 2 + 0.1))
        top = int(round(pad_h / 2 - 0.1))
        bottom = int(round(pad_h / 2 + 0.1))

        output = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        new_boxes = []

        for cls, cx, cy, bw, bh in boxes:
            # Chuyển box từ tọa độ chuẩn hóa sang pixel
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h

            # Resize và cộng phần padding
            x1 = x1 * scale + left
            x2 = x2 * scale + left
            y1 = y1 * scale + top
            y2 = y2 * scale + top

            new_cx = (x1 + x2) / 2 / target
            new_cy = (y1 + y2) / 2 / target
            new_bw = (x2 - x1) / target
            new_bh = (y2 - y1) / target

            new_boxes.append(
                (cls, new_cx, new_cy, new_bw, new_bh)
            )

        return output, new_boxes, {
            "scale": scale,
            "pad_left": left,
            "pad_top": top,
            "resized_width": new_w,
            "resized_height": new_h
        }


    # ==========================================
    # 5. NORMALIZATION
    # ==========================================
    def normalize_image(image):
        # Chuyển uint8 [0,255] thành float32 [0,1]
        return image.astype(np.float32) / 255.0


    # ==========================================
    # 6. DRAW BOUNDING BOX
    # ==========================================
    def draw_boxes(image, boxes):
        canvas = Image.fromarray(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )

        draw = ImageDraw.Draw(canvas)
        w, h = canvas.size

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
                (x1, max(0, y1 - 16)),
                f"ID {cls}: {CLASS_NAMES[cls]}",
                fill="red",
                stroke_width=1,
                stroke_fill="white"
            )

        return canvas


    # ==========================================
    # 7. CONTACT SHEET
    # ==========================================
    def create_comparison(items, path):
        columns = 3
        tile_w = 420
        tile_h = 360
        header_h = 35

        rows = len(items)

        sheet = Image.new(
            "RGB",
            (
                columns * tile_w,
                rows * (tile_h + header_h)
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for i, item in enumerate(items):
            y = i * (tile_h + header_h)

            for j, method in enumerate(
                ["original", "letterbox", "normalized"]
            ):
                x = j * tile_w

                draw.text(
                    (x + 10, y + 8),
                    f"{item['split'].upper()} | {method}",
                    fill="black"
                )

                image = item[method].copy()
                image.thumbnail((tile_w - 15, tile_h - 10))

                px = x + (tile_w - image.width) // 2
                py = y + header_h + (
                    tile_h - image.height
                ) // 2

                sheet.paste(image, (px, py))

                draw.rectangle(
                    (x, y, x + tile_w - 1, y + tile_h + header_h - 1),
                    outline="#BBBBBB"
                )

        sheet.save(path)


    # ==========================================
    # 8. PROCESS 1 IMAGE PER SPLIT
    # ==========================================
    rows = []
    visual_items = []

    for split in ["train", "valid", "test"]:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"

        candidates = []

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }:
                continue

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            if not label_path.read_text(encoding="utf-8").strip():
                continue

            candidates.append((image_path, label_path))

        if not candidates:
            raise RuntimeError(f"Không có ảnh phù hợp trong {split}")

        image_path, label_path = rng.choice(candidates)

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Không đọc được: {image_path}")

        h, w = image.shape[:2]
        boxes = read_boxes(label_path)

        # Ảnh gốc
        original_visual = draw_boxes(image, boxes)

        # Resize và cập nhật bounding box
        resized, resized_boxes, parameters = letterbox(
            image,
            boxes,
            TARGET_SIZE
        )

        resized_visual = draw_boxes(resized, resized_boxes)

        # Chuẩn hóa pixel
        normalized = normalize_image(resized)

        # Kiểm tra khoảng giá trị
        norm_min = float(normalized.min())
        norm_max = float(normalized.max())
        norm_mean = float(normalized.mean())

        # Khôi phục để minh họa trực quan
        restored = np.clip(
            normalized * 255.0, 0, 255
        ).astype(np.uint8)

        normalized_visual = draw_boxes(
            restored,
            resized_boxes
        )

        # Kiểm tra tọa độ bounding box
        for box in resized_boxes:
            cls, cx, cy, bw, bh = box

            if not (
                0 <= cx <= 1
                and 0 <= cy <= 1
                and 0 < bw <= 1
                and 0 < bh <= 1
            ):
                raise ValueError(
                    f"Bounding box không hợp lệ sau resize: {image_path.name}"
                )

        sample_dir = FIGURES / split
        sample_dir.mkdir(parents=True, exist_ok=True)

        original_visual.save(sample_dir / "original.png")
        resized_visual.save(sample_dir / "letterbox_640.png")
        normalized_visual.save(sample_dir / "normalized_preview.png")

        rows.append({
            "split": split,
            "source_image": image_path.name,
            "original_width": w,
            "original_height": h,
            "output_width": TARGET_SIZE,
            "output_height": TARGET_SIZE,
            "original_pixel_min": int(image.min()),
            "original_pixel_max": int(image.max()),
            "normalized_pixel_min": norm_min,
            "normalized_pixel_max": norm_max,
            "normalized_pixel_mean": round(norm_mean, 6),
            "normalized_dtype": str(normalized.dtype),
            "scale": round(parameters["scale"], 6),
            "pad_left": parameters["pad_left"],
            "pad_top": parameters["pad_top"],
            "boxes_before": len(boxes),
            "boxes_after": len(resized_boxes)
        })

        visual_items.append({
            "split": split,
            "original": original_visual,
            "letterbox": resized_visual,
            "normalized": normalized_visual
        })

        print(
            f"{split.upper()}: {w}x{h} -> "
            f"{TARGET_SIZE}x{TARGET_SIZE} | "
            f"Pixel normalized: {norm_min:.3f}–{norm_max:.3f}"
        )


    # ==========================================
    # 9. EXPORT CSV AND JSON
    # ==========================================
    csv_path = TABLES / "resize_normalize_metrics.csv"

    with open(
        csv_path, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "target_size": TARGET_SIZE,
        "resize_method": "Letterbox",
        "normalization": "pixel / 255.0",
        "output_dtype": "float32",
        "sample_count": len(rows),
        "samples_by_split": {
            row["split"]: row["source_image"] for row in rows
        },
        "boxes_preserved": all(
            row["boxes_before"] == row["boxes_after"]
            for row in rows
        ),
        "normalized_range_valid": all(
            0 <= row["normalized_pixel_min"]
            <= row["normalized_pixel_max"] <= 1
            for row in rows
        ),
        "full_dataset_modified": False
    }

    json_path = TABLES / "resize_normalize_summary.json"

    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    # ==========================================
    # 10. COMPARISON IMAGE
    # ==========================================
    comparison_path = FIGURES / "resize_normalize_comparison.png"

    create_comparison(visual_items, comparison_path)

    # ==========================================
    # 11. MARKDOWN REPORT
    # ==========================================
    report = [
        "# RESIZE AND NORMALIZATION EXPERIMENT",
        "",
        "## 1. Resize",
        f"- Target size: {TARGET_SIZE} x {TARGET_SIZE}",
        "- Method: Letterbox.",
        "- Aspect ratio is preserved.",
        "- Padding value: 114.",
        "- Bounding boxes are transformed together with image geometry.",
        "",
        "## 2. Normalization",
        "- Original pixel range: [0,255].",
        "- Output pixel range: [0,1].",
        "- Data type: float32.",
        "",
        "Formula:",
        "",
        "I_normalized = I / 255.0",
        "",
        "## 3. Experimental samples",
        "- 1 actual image from Train.",
        "- 1 actual image from Validation.",
        "- 1 actual image from Test.",
        "",
        "## 4. Results",
        "| Split | Original size | Output size | Boxes before | Boxes after |",
        "|---|---|---|---:|---:|"
    ]

    for row in rows:
        report.append(
            f"| {row['split']} | "
            f"{row['original_width']}x{row['original_height']} | "
            f"{row['output_width']}x{row['output_height']} | "
            f"{row['boxes_before']} | {row['boxes_after']} |"
        )

    report += [
        "",
        "## 5. Visual evidence",
        "- figures/resize_normalize/resize_normalize_comparison.png",
        "",
        "## 6. Notes",
        "- The full dataset is not overwritten.",
        "- The demonstration preserves aspect ratio using Letterbox.",
        "- YOLO performs image resizing and normalization in its data pipeline during training.",
        "- This experiment is for preprocessing documentation and visual verification."
    ]

    report_path = OUT / "15_resize_normalize_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # ==========================================
    # 12. LOG
    # ==========================================
    log = [
        "RESIZE AND NORMALIZATION LOG",
        f"Target size: {TARGET_SIZE}x{TARGET_SIZE}",
        "Method: Letterbox",
        "Normalization: pixel / 255.0",
        f"Samples: {len(rows)}",
        f"Boxes preserved: {summary['boxes_preserved']}",
        f"Normalized range valid: {summary['normalized_range_valid']}",
        "Full dataset modified: False"
    ]

    (LOGS / "15_resize_normalize.log").write_text(
        "\n".join(log),
        encoding="utf-8"
    )

    print("\n===== RESIZE & NORMALIZATION COMPLETED =====")
    print("Samples:", len(rows))
    print("Target:", TARGET_SIZE, "x", TARGET_SIZE)
    print("Boxes preserved:", summary["boxes_preserved"])
    print("Normalized range valid:", summary["normalized_range_valid"])
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("Comparison:", comparison_path)
    print("Report:", report_path)
    print("Full dataset modified: False")
    print("============================================")


def main():
    print("\n========== STAGE 4: IMAGE PREPROCESSING EXPERIMENTS ==========")
    run_image_experiment_12()
    run_image_experiment_60()
    run_resize_normalize_demo()
    print("\nStage 4 completed. Experiments do not modify the full Dataset.")


if __name__ == "__main__":
    main()
