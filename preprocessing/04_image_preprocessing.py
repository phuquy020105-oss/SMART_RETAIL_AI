from pathlib import Path
from collections import defaultdict
import random
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset/raw/do_an_thi_giac_may_3/train/images"
LABEL_DIR = ROOT / "dataset/raw/do_an_thi_giac_may_3/train/labels"

OUTPUT_DIR = ROOT / "reports/visualization/image_preprocessing"
METRICS_FILE = ROOT / "reports/tables/image_preprocessing_metrics.csv"
REPORT_FILE = ROOT / "reports/tables/image_preprocessing_report.md"

RANDOM_SEED = 42
SAMPLE_SIZE = 8

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------------------------------------
# 1. Các hàm tiền xử lý
# --------------------------------------------------

def histogram_equalization(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    l = cv2.equalizeHist(l)

    result = cv2.merge((l, a, b))
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    result = cv2.merge((l, a, b))
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


def gamma_correction(image, gamma):
    table = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(image, table)


def median_filter(image):
    return cv2.medianBlur(image, 3)


def gaussian_filter(image):
    return cv2.GaussianBlur(image, (3, 3), 0)


def bilateral_filter(image):
    return cv2.bilateralFilter(
        image,
        d=7,
        sigmaColor=50,
        sigmaSpace=50
    )


# --------------------------------------------------
# 2. Các chỉ số đánh giá
# --------------------------------------------------

def calculate_ssim(original, processed):
    a = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY).astype(np.float64)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)

    mu_a2 = mu_a ** 2
    mu_b2 = mu_b ** 2
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    numerator = (
        (2 * mu_ab + c1) *
        (2 * sigma_ab + c2)
    )

    denominator = (
        (mu_a2 + mu_b2 + c1) *
        (sigma_a2 + sigma_b2 + c2)
    )

    return float(np.mean(numerator / denominator))


def calculate_metrics(original, processed):
    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

    return {
        "brightness_mean": float(np.mean(gray)),
        "contrast_std": float(np.std(gray)),
        "sharpness_laplacian": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
        "psnr_vs_original": float(
            cv2.PSNR(original, processed)
        ),
        "ssim_vs_original": calculate_ssim(original, processed)
    }


# --------------------------------------------------
# 3. Chọn ảnh Train, một ảnh cho mỗi nhóm nguồn
# --------------------------------------------------

def select_images():
    groups = defaultdict(list)

    for image_path in sorted(IMAGE_DIR.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXT:
            continue

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        if not label_path.read_text(encoding="utf-8").strip():
            continue

        # Gom các phiên bản augmentation cùng nguồn
        source_id = image_path.stem.split(".rf.")[0]
        groups[source_id].append(image_path)

    keys = sorted(groups.keys())

    if not keys:
        raise RuntimeError("Không tìm thấy ảnh Train có annotation.")

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(keys)

    selected = []

    for source_id in keys[:SAMPLE_SIZE]:
        image_path = sorted(groups[source_id])[0]
        selected.append(image_path)

    print("Unique source groups:", len(groups))
    print("Selected samples:", len(selected))

    return selected


# --------------------------------------------------
# 4. Thực nghiệm và lưu kết quả
# --------------------------------------------------

def run_experiments():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    samples = select_images()
    metric_rows = []

    report = [
        "# IMAGE PREPROCESSING EXPERIMENT REPORT",
        "",
        "## 1. Mục tiêu",
        "",
        "Đánh giá các kỹ thuật tăng cường và khử nhiễu hình ảnh "
        "trên tập ảnh sản phẩm bán lẻ.",
        "",
        "## 2. Phương pháp thực nghiệm",
        "",
        "- Lấy mẫu từ Train, mỗi nhóm ảnh nguồn chỉ chọn một ảnh.",
        "- Kích thước ảnh gốc: 640x640.",
        "- Không sửa ảnh và label trong dataset gốc.",
        "- Mỗi kỹ thuật được thử nghiệm độc lập.",
        "",
        "## 3. Các kỹ thuật",
        "",
        "| Kỹ thuật | Tham số |",
        "|---|---|",
        "| Histogram Equalization | LAB, L channel |",
        "| CLAHE | clipLimit=2.0, grid=8x8 |",
        "| Gamma brighten | gamma=1.2 |",
        "| Gamma darken | gamma=0.8 |",
        "| Median Filter | 3x3 |",
        "| Gaussian Filter | 3x3 |",
        "| Bilateral Filter | d=7, sigma=50 |",
        "",
        "## 4. Kết quả",
        "",
        "Xem bảng image_preprocessing_metrics.csv và ảnh so sánh "
        "trong thư mục image_preprocessing.",
        "",
        "## 5. Lưu ý đánh giá",
        "",
        "PSNR và SSIM được tính so với ảnh gốc để đo mức độ thay đổi, "
        "không phải bằng chứng độc lập rằng ảnh đã được cải thiện.",
        "Laplacian variance đo độ sắc nét nhưng có thể tăng cả khi "
        "ảnh chứa nhiễu. Cần kết hợp quan sát trực quan.",
        "",
        "Thí nghiệm không thay đổi dataset gốc hoặc dataset processed.",
        ""
    ]

    for index, image_path in enumerate(samples, 1):
        original = cv2.imread(str(image_path))

        if original is None:
            print("Cannot read:", image_path)
            continue

        variants = {
            "Original": original,
            "Histogram Equalization": histogram_equalization(original),
            "CLAHE": apply_clahe(original),
            "Gamma 1.2": gamma_correction(original, 1.2),
            "Gamma 0.8": gamma_correction(original, 0.8),
            "Median 3x3": median_filter(original),
            "Gaussian 3x3": gaussian_filter(original),
            "Bilateral": bilateral_filter(original)
        }

        fig, axes = plt.subplots(2, 4, figsize=(16, 9))
        axes = axes.flatten()

        for ax, (method, image) in zip(axes, variants.items()):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(method, fontsize=10)
            ax.axis("off")

            metrics = calculate_metrics(original, image)

            metric_rows.append({
                "sample": image_path.name,
                "method": method,
                **metrics
            })

        fig.suptitle(
            f"Preprocessing comparison - Sample {index}",
            fontsize=14
        )

        fig.tight_layout()

        output_file = OUTPUT_DIR / f"sample_{index:02d}.png"

        fig.savefig(
            output_file,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_file)

    fields = [
        "sample",
        "method",
        "brightness_mean",
        "contrast_std",
        "sharpness_laplacian",
        "psnr_vs_original",
        "ssim_vs_original"
    ]

    with METRICS_FILE.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metric_rows)

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n========== EXPERIMENT COMPLETE ==========")
    print("Samples:", len(samples))
    print("Metrics:", METRICS_FILE)
    print("Report:", REPORT_FILE)
    print("Visualizations:", OUTPUT_DIR)
    print("Original dataset modified: NO")


if __name__ == "__main__":
    run_experiments()
