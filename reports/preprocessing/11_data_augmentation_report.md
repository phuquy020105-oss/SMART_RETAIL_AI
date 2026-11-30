# DATA AUGMENTATION EXPERIMENT

## 1. Experimental design
- 12 images from the cleaned training set.
- 4 images per relative brightness group.
- Fixed random seed: 42.
- 4 versions per source image.

## 2. Augmentation methods
- Original image.
- Brightness and contrast: alpha=1.10, beta=8.
- HSV jitter: hue +3, saturation x1.10, value x1.05.
- Rotation, scale and translation: rotation ±5 degrees, scale 0.95–1.05, translation ±2%.

## 3. Bounding box handling
- Photometric transformations preserve original bounding boxes.
- Geometric transformation maps all four box corners.
- Boxes are clipped to image boundaries.
- Boxes with less than 50% remaining visible area are removed.

## 4. Results
- Source images: 12
- Generated versions: 48
- Methods: 4

## 5. Visual comparisons
- low_relative_brightness_augmentation.png
- medium_relative_brightness_augmentation.png
- high_relative_brightness_augmentation.png

## 6. Limitations
- This is a visual augmentation experiment, not model evaluation.
- The original training dataset is not modified.
- Detection performance must be evaluated separately using YOLO.