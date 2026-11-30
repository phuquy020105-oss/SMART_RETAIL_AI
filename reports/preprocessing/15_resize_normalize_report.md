# RESIZE AND NORMALIZATION EXPERIMENT

## 1. Resize
- Target size: 640 x 640
- Method: Letterbox.
- Aspect ratio is preserved.
- Padding value: 114.
- Bounding boxes are transformed together with image geometry.

## 2. Normalization
- Original pixel range: [0,255].
- Output pixel range: [0,1].
- Data type: float32.

Formula:

I_normalized = I / 255.0

## 3. Experimental samples
- 1 actual image from Train.
- 1 actual image from Validation.
- 1 actual image from Test.

## 4. Results
| Split | Original size | Output size | Boxes before | Boxes after |
|---|---|---|---:|---:|
| train | 4000x3000 | 640x640 | 1 | 1 |
| valid | 4032x3024 | 640x640 | 1 | 1 |
| test | 1500x1500 | 640x640 | 9 | 9 |

## 5. Visual evidence
- figures/resize_normalize/resize_normalize_comparison.png

## 6. Notes
- The full dataset is not overwritten.
- The demonstration preserves aspect ratio using Letterbox.
- YOLO performs image resizing and normalization in its data pipeline during training.
- This experiment is for preprocessing documentation and visual verification.