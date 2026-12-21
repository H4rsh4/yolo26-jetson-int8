Final results. VisDrone 30-epoch weights, 1024 x 576 input, engines rebuilt at 612 MHz (_r612, fresh timing cache), sessions FS2 FS3 FS4 (GPU window medians 610-611 MHz). P50 and P99 are medians across sessions. Each range is the maximum minus the minimum. Energy excludes idle power. Validation accuracy is the mean over available seeds on all 548 images. A dash in the seed range column indicates one seed. The td columns cover the 1,062 held-out test-dev images.

| Row | Configuration | mAP50-95 (%) | AP_S (%) | seed range (pts) | td mAP (%) | td AP_S (%) | td range (pts) | P50 (ms) | P50 range (ms) | P99 (ms) | P99 range (ms) | mJ/frame | range (mJ) | GPU MHz | INT8 layers % | P99 / B | Sessions | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | yolo26m FP16 | 34.0 | 24.8 | 0.1 | 26.6 | 16.2 | 0.3 | 31.0 | 0.15 | 31.4 | 0.15 | 221 | 0.7 | 610 | 0 | 1.00 | 3 | 2 |
| B-FT | yolo26m FP16, 5-epoch fine-tune | 34.3 | 25.0 | 0.2 | 26.8 | 16.4 | 0.2 | 31.0 | 0.06 | 31.3 | 0.08 | 221 | 1.4 | 610 | 0 | 1.00 | 3 | 2 |
| B-Q | yolo26m INT8 (all convolutions) | 30.6 | 23.5 | 1.7 | 23.9 | 15.6 | 1.2 | 21.6 | 0.13 | 21.9 | 0.24 | 125 | 0.2 | 611 | 84 | 0.70 | 3 | 2 |
| B-Q-C | yolo26m INT8, class branch FP16 | 33.0 | 24.2 | 0.4 | 25.6 | 16.0 | 0.1 | 23.4 | 0.07 | 23.9 | 0.10 | 139 | 0.1 | 611 | 70 | 0.76 | 3 | 2 |
| B-QAT | yolo26m QAT INT8, class branch FP16 | 34.0 | 24.7 | 0.3 | 26.6 | 16.3 | 0.3 | 23.4 | 0.10 | 23.8 | 0.22 | 139 | 0.3 | 610 | 70 | 0.76 | 3 | 2 |
| M0 | yolo26l FP16 | 35.2 | 25.9 | 0.3 | 27.3 | 16.7 | 0.2 | 39.2 | 0.10 | 39.6 | 0.11 | 277 | 1.6 | 610 | 0 | 1.26 | 3 | 2 |
| M0-FT | yolo26l FP16, 5-epoch fine-tune | 35.4 | 26.1 | 0.2 | 27.6 | 16.9 | 0.2 | 39.1 | 0.03 | 39.6 | 0.02 | 276 | 1.4 | 610 | 0 | 1.26 | 3 | 2 |
| M1 | yolo26l INT8 (all convolutions) | 27.4 | 20.3 | 0.6 | 21.1 | 13.7 | 0.3 | 26.7 | 0.19 | 27.0 | 0.19 | 153 | 0.3 | 610 | 85 | 0.86 | 3 | 2 |
| M1-C | yolo26l INT8, class branch FP16 | 33.7 | 24.6 | 0.3 | 26.2 | 16.3 | 0.1 | 28.5 | 0.16 | 28.8 | 0.15 | 167 | 0.8 | 610 | 74 | 0.92 | 3 | 2 |
| M1-S8 | yolo26l INT8, stride-8 branch FP16 | 33.5 | 24.7 | 0.0 | 26.0 | 16.4 | 0.2 | 28.2 | 0.05 | 28.5 | 0.07 | 165 | 0.5 | 611 | 81 | 0.91 | 3 | 2 |
| M1-C19 | yolo26l INT8, class branch and module 19 FP16 | 34.3 | 24.6 | 0.1 | 26.8 | 16.3 | 0.2 | 29.5 | 0.12 | 29.8 | 0.12 | 176 | 0.5 | 610 | 67 | 0.95 | 3 | 2 |
| M1-QAT | yolo26l QAT INT8, class branch FP16 | 34.9 | 25.6 | 0.2 | 27.3 | 16.8 | 0.1 | 28.5 | 0.17 | 28.9 | 0.13 | 167 | 0.4 | 611 | 74 | 0.92 | 3 | 2 |
| S | yolo26s FP16 | 29.2 | 19.9 | - | 22.7 | 12.9 | - | 18.0 | 0.05 | 18.4 | 0.01 | 108 | 0.2 | 610 | 0 | 0.59 | 3 | 1 |
| N | yolo26n FP16 | 21.5 | 12.2 | - | 17.8 | 8.8 | - | 12.0 | 0.10 | 12.3 | 0.09 | 60 | 0.2 | 610 | 0 | 0.39 | 3 | 1 |

The COCO yolo26m FP16 canary had a median P99 of 31.2 ms (range 0.10 ms) at 610 MHz over 4 sessions. The first measurement of this engine was 31.3 ms at 611 MHz.

Both builds used the same graphs and weights and ran at 612 MHz. The earlier builds used the original cache and ran in FS1 FS2 FS3 FS4. The rebuilds used a fresh cache and ran in FS2 FS3 FS4. The paired value is the median difference across sessions that timed both builds. A single session is descriptive.

| Row | P99 old (ms) | P99 r612 (ms) | old - r612 (ms) | paired (sessions) | mJ old | mJ r612 | val mAP old | val mAP r612 | r612 - old mAP | Sessions old |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 33.8 | 31.4 | 2.38 | 2.39 (3) | 233 | 221 | 34.0 | 34.0 | -0.01 | 4 |
| B-FT | 33.9 | 31.3 | 2.59 | - | 234 | 221 | 34.3 | 34.3 | -0.01 | 1 |
| B-Q | 22.4 | 21.9 | 0.50 | - | 127 | 125 | 30.6 | 30.6 | 0.01 | 1 |
| B-Q-C | 24.3 | 23.9 | 0.43 | - | 143 | 139 | 32.9 | 33.0 | 0.04 | 1 |
| B-QAT | 24.3 | 23.8 | 0.43 | - | 142 | 139 | 33.9 | 34.0 | 0.06 | 1 |
| M0 | 42.6 | 39.6 | 2.97 | - | 291 | 277 | 35.2 | 35.2 | -0.01 | 1 |
| M0-FT | 42.5 | 39.6 | 2.97 | - | 291 | 276 | 35.4 | 35.4 | 0.00 | 1 |
| M1 | 27.5 | 27.0 | 0.44 | - | 157 | 153 | 27.4 | 27.4 | -0.00 | 1 |
| M1-C | 29.5 | 28.8 | 0.64 | - | 172 | 167 | 33.7 | 33.7 | 0.03 | 1 |
| M1-S8 | 29.1 | 28.5 | 0.59 | - | 169 | 165 | 33.5 | 33.5 | 0.01 | 1 |
| M1-C19 | 30.3 | 29.8 | 0.45 | - | 180 | 176 | 34.3 | 34.3 | 0.01 | 1 |
| M1-QAT | 29.5 | 28.9 | 0.55 | 0.55 (3) | 172 | 167 | 34.9 | 34.9 | -0.00 | 4 |
| S | 18.9 | 18.4 | 0.54 | - | 110 | 108 | 29.2 | 29.2 | -0.00 | 1 |
| N | 12.2 | 12.3 | -0.13 | - | 60 | 60 | 21.5 | 21.5 | -0.01 | 1 |

The same engines ran earlier at boost clocks (M2S1 M2S2 M2NS, GPU 1006-1011 MHz) and at the 15 W cap (FS1 FS2 FS3 FS4).

| Row | P99 boost (ms) | P99 612 MHz (ms) | ratio | mJ boost | mJ 612 MHz | ratio | GPU MHz boost | GPU MHz 612 |
|---|---|---|---|---|---|---|---|---|
| B | 20.0 | 33.8 | 1.69 | 303 | 233 | 0.77 | 1007 | 610 |
| B-Q | 13.6 | 22.4 | 1.65 | 164 | 127 | 0.77 | 1008 | 611 |
| B-Q-C | 14.7 | 24.3 | 1.66 | 184 | 143 | 0.78 | 1007 | 611 |
| M0 | 24.1 | 42.6 | 1.77 | 376 | 291 | 0.77 | 1007 | 610 |
| M1 | 16.6 | 27.5 | 1.66 | 202 | 157 | 0.78 | 1008 | 610 |
| M1-C | 17.6 | 29.5 | 1.67 | 221 | 172 | 0.78 | 1007 | 610 |
| M1-S8 | 17.4 | 29.1 | 1.67 | 219 | 169 | 0.77 | 1007 | 610 |
| S | 10.9 | 18.9 | 1.74 | 141 | 110 | 0.78 | 1006 | 610 |
| N | 7.9 | 12.2 | 1.55 | 77 | 60 | 0.78 | 1011 | 610 |

Paired bootstrap over the 548 val images (A - B, mean over seeds, 95% percentile interval).

| Comparison | mAP50-95 diff | 95 % CI | P(A > B) | AP_S diff | 95 % CI | Resamples |
|---|---|---|---|---|---|---|
| lc19-b | 0.26 | [-0.08, 0.60] | 0.931 | -0.22 | [-0.71, 0.26] | 2000 |
| lft-mft | 1.10 | [0.76, 1.46] | 1.000 | 1.10 | [0.67, 1.53] | 2000 |
| lint8cls-b | -0.29 | [-0.64, 0.05] | 0.048 | -0.21 | [-0.71, 0.27] | 2000 |
| lqat-b | 0.93 | [0.60, 1.27] | 1.000 | 0.79 | [0.34, 1.18] | 2000 |
| lqat-lft | -0.44 | [-0.61, -0.29] | 0.000 | -0.53 | [-0.80, -0.32] | 2000 |
| lqat-lint8cls | 1.22 | [1.00, 1.45] | 1.000 | 1.00 | [0.69, 1.29] | 2000 |
| lqat-mft | 0.67 | [0.33, 0.99] | 1.000 | 0.56 | [0.11, 0.97] | 2000 |
| mqat-b | -0.01 | [-0.17, 0.14] | 0.426 | -0.06 | [-0.27, 0.15] | 2000 |

Paired bootstrap over the 1,062 held-out test-dev images (A - B, mean over seeds, 95% percentile interval).

| Comparison | mAP50-95 diff | 95 % CI | P(A > B) | AP_S diff | 95 % CI | Resamples |
|---|---|---|---|---|---|---|
| td-lc19-b | 0.23 | [-0.12, 0.58] | 0.907 | 0.10 | [-0.32, 0.48] | 2000 |
| td-lft-mft | 0.75 | [0.43, 1.08] | 1.000 | 0.57 | [0.22, 0.93] | 2000 |
| td-lint8cls-b | -0.40 | [-0.74, -0.03] | 0.015 | 0.10 | [-0.31, 0.48] | 2000 |
| td-lqat-b | 0.74 | [0.43, 1.10] | 1.000 | 0.63 | [0.25, 1.02] | 2000 |
| td-lqat-lft | -0.28 | [-0.40, -0.14] | 0.000 | -0.11 | [-0.26, 0.02] | 2000 |
| td-lqat-lint8cls | 1.14 | [0.96, 1.36] | 1.000 | 0.53 | [0.32, 0.75] | 2000 |
| td-lqat-mft | 0.47 | [0.18, 0.79] | 1.000 | 0.46 | [0.09, 0.82] | 2000 |
| td-mqat-b | 0.04 | [-0.12, 0.19] | 0.676 | 0.04 | [-0.15, 0.22] | 2000 |
