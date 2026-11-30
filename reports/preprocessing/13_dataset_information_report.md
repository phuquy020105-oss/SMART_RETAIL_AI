# DATASET INFORMATION REPORT

## 1. Dataset source
- Dataset: Vietnamese Productions Classification
- Source directory: dataset/raw/vietnamese_productions
- Detailed source documentation: docs/dataset_source_information.txt
- The original ZIP and README documentation are retained.

## 2. Dataset overview
- Number of classes: 154
- Original images: 3330
- Processed images: 3318
- Processed bounding boxes: 5784

## 3. Train / Validation / Test distribution
| Split | Images | Objects | Percentage |
|---|---:|---:|---:|
| Train | 2390 | 2408 | 72.03% |
| Valid | 598 | 627 | 18.02% |
| Test | 330 | 2749 | 9.95% |

## 4. Image format
| Dataset | Split | Format | Number of images |
|---|---|---|---:|
| PROCESSED | test | .jpg | 330 |
| PROCESSED | train | .jpg | 2390 |
| PROCESSED | valid | .jpg | 598 |
| RAW | test | .jpg | 330 |
| RAW | train | .jpg | 2339 |
| RAW | valid | .jpg | 661 |

## 5. Image dimensions
| Dataset | Split | Width min–max | Height min–max |
|---|---|---|---|
| RAW | train | 168–4608 | 180–4608 |
| RAW | valid | 1015–4608 | 1015–4608 |
| RAW | test | 456–4608 | 470–3024 |
| PROCESSED | train | 168–4608 | 180–4608 |
| PROCESSED | valid | 194–4608 | 225–4608 |
| PROCESSED | test | 456–4608 | 470–3024 |

## 6. Image orientation
| Dataset | Split | Landscape | Portrait | Square |
|---|---|---:|---:|---:|
| RAW | train | 1433 | 764 | 142 |
| RAW | valid | 416 | 245 | 0 |
| RAW | test | 56 | 9 | 265 |
| PROCESSED | train | 1473 | 810 | 107 |
| PROCESSED | valid | 374 | 195 | 29 |
| PROCESSED | test | 56 | 9 | 265 |

## 7. Class information
- There are 154 class IDs.
- Class IDs and names are preserved from data.yaml.
- Full class catalog: tables/dataset_class_catalog.csv

## 8. Image size and color mode
- Full image-level dimensions: tables/image_dimension_details.csv
- Dimension summary: tables/image_dimension_summary.csv

## 9. Reproducibility
- Dataset split and class distribution were exported to CSV/JSON.
- Source ZIP and README files are retained.
- Full data preparation logs are stored in reports/preprocessing/logs.

## 10. Dataset limitations
- Some classes have very few training samples.
- Class ID 153 (poca) has no Train or Validation sample.
- The original Test split has a different object-count distribution.
- Image dimensions and file formats are reported from actual files.