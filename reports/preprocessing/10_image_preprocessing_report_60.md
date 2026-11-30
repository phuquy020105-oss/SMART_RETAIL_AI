# IMAGE PREPROCESSING EXPERIMENT - 60 SAMPLES

## 1. Experimental design
- Total samples: 60
- Dark: 20 images
- Medium: 20 images
- Bright: 20 images
- Sampling: random sampling with fixed seed 42
- Images are selected from the cleaned Train set.

## 2. Image enhancement methods
- Original
- Gamma Correction: gamma = 0.7
- CLAHE: clipLimit = 2.0, grid = 8x8
- Median Filtering: kernel = 3x3

## 3. Results by brightness group
| Group | Method | Brightness | Contrast | Sharpness | Entropy |
|---|---|---:|---:|---:|---:|
| dark | original | 125.948 | 60.328 | 190.5947 | 7.641 |
| dark | gamma_0.7 | 149.525 | 54.5057 | 179.8766 | 7.5148 |
| dark | clahe | 127.1547 | 62.9198 | 379.5216 | 7.751 |
| dark | median_3x3 | 125.9232 | 60.1472 | 88.4949 | 7.6283 |
| medium | original | 154.3949 | 58.5185 | 202.5663 | 7.4292 |
| medium | gamma_0.7 | 174.9227 | 50.8303 | 170.0007 | 7.1793 |
| medium | clahe | 148.3317 | 61.5135 | 404.65 | 7.6093 |
| medium | median_3x3 | 154.4336 | 58.3503 | 99.9659 | 7.4121 |
| bright | original | 176.7383 | 45.5861 | 194.4357 | 6.9541 |
| bright | gamma_0.7 | 194.549 | 38.3572 | 137.6229 | 6.6278 |
| bright | clahe | 168.0424 | 51.0511 | 401.2728 | 7.1587 |
| bright | median_3x3 | 176.7981 | 45.3164 | 55.4267 | 6.9337 |

## 4. Visual comparison
- dark_comparison.png
- medium_comparison.png
- bright_comparison.png

## 5. Limitations
- This experiment measures image statistics, not detection accuracy.
- Object detection performance must be evaluated using YOLO metrics.
- No original image, annotation, or processed training dataset was modified.