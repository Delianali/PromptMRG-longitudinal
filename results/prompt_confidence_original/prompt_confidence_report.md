# PromptMRG Baseline (MIMIC-CXR Test, N=3858)

- Total studies: **3858** | Total `(study, condition)` pairs: **54012**
- Classifier predicted class counts: `BLA`=37786, `POS`=8926, `NEG`=7195, `UNC`=105

## Subset A: All Predictions (4-Class, includes [BLA]) (n=54012)

- Overall Cls Acc: **74.19%** | Prompt Follow: **96.30%** | Visual Correction (on 13942 errs): **4.45%** | Blind-Follow Err: **93.33%** | Report Acc: **73.36%**
- ECE (10 bins): **0.0087** | Error-Detection AUROC (Max-Prob): **0.7728** | AUROC (Top1-Top2 Margin): **0.7666**

### Grouped by Max-Prob Quartiles

| Confidence | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | [0.260, 0.593] | 13503 | 48.85% | 92.85% | 5.15% (6907) | 91.65% | 48.60% |
| Medium-Low | [0.593, 0.755] | 13503 | 68.27% | 94.92% | 4.88% (4284) | 93.56% | 66.79% |
| Medium-High | [0.755, 0.893] | 13503 | 83.98% | 98.31% | 1.99% (2163) | 97.18% | 83.06% |
| High | [0.893, 1.000] | 13503 | 95.65% | 99.14% | 2.04% (588) | 97.28% | 94.99% |

### Grouped by Top1-Top2 Margin Quartiles

| Margin Group | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | [0.000, 0.280] | 13503 | 49.60% | 91.96% | 5.99% (6806) | 90.76% | 49.23% |
| Medium-Low | [0.280, 0.572] | 13503 | 67.95% | 95.60% | 3.86% (4328) | 94.57% | 66.53% |
| Medium-High | [0.572, 0.808] | 13503 | 83.77% | 98.46% | 1.73% (2191) | 97.49% | 82.92% |
| High | [0.808, 1.000] | 13503 | 95.43% | 99.20% | 1.13% (617) | 98.22% | 94.76% |

## Subset B: Non-[BLA] Predictions (y_cls != [BLA]) (n=16226)

- Overall Cls Acc: **60.11%** | Prompt Follow: **93.30%** | Visual Correction (on 6473 errs): **6.57%** | Blind-Follow Err: **90.72%** | Report Acc: **59.73%**
- ECE (10 bins): **0.0691** | Error-Detection AUROC (Max-Prob): **0.7145** | AUROC (Top1-Top2 Margin): **0.7088**

### Grouped by Max-Prob Quartiles

| Confidence | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | [0.260, 0.536] | 4057 | 38.80% | 91.67% | 5.11% (2483) | 90.25% | 39.56% |
| Medium-Low | [0.536, 0.659] | 4057 | 51.71% | 90.68% | 9.95% (1959) | 88.36% | 52.82% |
| Medium-High | [0.659, 0.812] | 4056 | 65.01% | 93.81% | 5.99% (1419) | 92.95% | 63.39% |
| High | [0.812, 1.000] | 4056 | 84.91% | 97.04% | 2.94% (612) | 94.93% | 83.16% |

### Grouped by Top1-Top2 Margin Quartiles

| Margin Group | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | [0.000, 0.156] | 4057 | 38.97% | 90.26% | 7.43% (2476) | 88.33% | 40.89% |
| Medium-Low | [0.156, 0.388] | 4057 | 51.05% | 90.93% | 8.46% (1986) | 89.58% | 51.22% |
| Medium-High | [0.388, 0.666] | 4056 | 65.83% | 94.80% | 4.18% (1386) | 94.52% | 63.93% |
| High | [0.666, 0.999] | 4056 | 84.59% | 97.21% | 2.40% (625) | 95.36% | 82.89% |

## Subset C: Positive Predictions Only (y_cls == [POS]) (n=8926)

- Overall Cls Acc: **57.97%** | Prompt Follow: **88.53%** | Visual Correction (on 3752 errs): **10.93%** | Blind-Follow Err: **84.94%** | Report Acc: **57.42%**
- ECE (10 bins): **0.1056** | Error-Detection AUROC (Max-Prob): **0.7335** | AUROC (Top1-Top2 Margin): **0.7297**

### Grouped by Max-Prob Quartiles

| Confidence | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | [0.260, 0.547] | 2232 | 34.23% | 85.17% | 9.47% (1468) | 83.58% | 36.42% |
| Medium-Low | [0.547, 0.668] | 2232 | 48.70% | 84.41% | 15.46% (1145) | 82.18% | 50.18% |
| Medium-High | [0.668, 0.829] | 2231 | 62.89% | 89.38% | 9.54% (828) | 88.53% | 60.06% |
| High | [0.829, 1.000] | 2231 | 86.06% | 95.16% | 4.82% (311) | 91.96% | 83.01% |

### Grouped by Top1-Top2 Margin Quartiles

| Margin Group | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | [0.000, 0.179] | 2232 | 34.36% | 82.44% | 13.04% (1465) | 80.48% | 38.17% |
| Medium-Low | [0.179, 0.403] | 2232 | 48.57% | 85.04% | 13.41% (1148) | 83.80% | 48.84% |
| Medium-High | [0.403, 0.702] | 2231 | 63.20% | 91.04% | 6.58% (821) | 91.60% | 59.75% |
| High | [0.702, 0.999] | 2231 | 85.75% | 95.61% | 3.46% (318) | 92.45% | 82.92% |
