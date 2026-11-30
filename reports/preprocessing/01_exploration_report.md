# DATA EXPLORATION REPORT

## 1. Dataset overview
- Dataset: Vietnamese Productions Classification
- Number of classes: 154
- Total images: 3330
- Valid bounding boxes: 5793
- Classes with objects: 154

## 2. Statistics by split

| Split | Images | Label files | Objects | Classes |
|---|---:|---:|---:|---:|
| train | 2339 | 2339 | 2385 | 147 |
| valid | 661 | 661 | 659 | 41 |
| test | 330 | 330 | 2749 | 134 |

## 3. Data quality observations
- Missing labels: 0
- Orphan labels: 0
- Empty labels: 3
- Invalid annotation lines: 0
- Annotation issues recorded: 3

## 4. Generated figures
- split_distribution.png
- class_distribution_top30.png
- image_dimensions.png
- image_orientation.png

## 5. Notes
- This report describes the original dataset before cleaning.
- Empty labels are flagged for manual inspection; they are not automatically deleted.
- Class names and class IDs are preserved from data.yaml.
- Bounding box validation checks format and normalized coordinates, not visual correctness.