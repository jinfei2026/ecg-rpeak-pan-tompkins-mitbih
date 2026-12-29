# ECG R-Peak Detection on MIT-BIH (Pan-Tompkins)

## Overview
Reproduction and engineering evaluation of the classic Pan-Tompkins QRS detection algorithm on the MIT-BIH Arrhythmia Database (48 records, 360 Hz, MLII channel). Includes preprocessing, R-peak detection, AAMI beat mapping, batch evaluation, and failure-case analysis.

## Pipeline
1. Data loading: local WFDB files with PhysioNet cloud fallback.
2. Preprocessing: 0.5–40 Hz Butterworth bandpass + 60 Hz notch filter.
3. Pan-Tompkins chain:
   - 5–15 Hz QRS bandpass
   - 5-point derivative
   - Squaring
   - 150 ms moving-window integration
   - Adaptive SPKI/NPKI threshold with search-back
   - R-peak refinement on the bandpass signal
4. Evaluation: ±150 ms matching against expert annotations; AAMI 5-class mapping (N/S/V/F/Q).

## Results
- Record 100 (clean sinus rhythm): Se = 100.00%, +P = 100.00%, F1 = 100.00% (pipeline verification).
- Full 48-record batch: see `mitdb_batch_results.csv` and `mitdb_batch_f1_bar.png`.
- Global micro-average (fill from CSV run): Se = XX.XX%, +P = XX.XX%, F1 = XX.XX%.

## Failure Case Analysis
- **Record 104 (paced rhythm)**: Se = 95.92%, +P = 99.95%, F1 = 97.89% (FP=1, FN=91). High-amplitude early beats raise the adaptive threshold; later lower-amplitude beats fall below threshold → consecutive missed detections. Mitigation: faster threshold decay / local MAD / pacing-spike suppression / RR search-back.
- **Record 108 (severe noise)**: Se = 99.55%, +P = 92.22%, F1 = 95.74% (FP=148, FN=8). Motion artifact and baseline drift create false MWI peaks. Mitigation: signal quality index (SQI) gating, median filter baseline removal, RR-interval constraints.

## Engineering Perspective
Background in 15 years of semiconductor test / quality / failure analysis (FA, 8D). Focus is not only average accuracy, but robustness under real noise, amplitude variation, and hardware constraints.

## Repository Files
- `ecg_pt.py`: single-record pipeline + plots + metrics
- `ecg_batch_failure.py`: 48-record batch evaluation + 104/108 failure plots
- `mitdb_batch_results.csv`: per-record metrics
- Figures: `fig01_record100_raw_annotation.png`, `fig02_preprocessing_compare.png`, `fig03_record100_rpeak_detection.png`, `fig04_batch_f1.png`, `fig05_failure_104.png`, `fig06_failure_108.png`


Overview：在 MIT-BIH 48 条记录上复现经典 Pan-Tompkins 心跳检测，含预处理、检测、AAMI 映射、全库评估、失败案例分析。

Pipeline：读数据 → 0.5–40Hz 带通+60Hz 陷波 → 5–15Hz、微分、平方、150ms 积分、自适应阈值、回溯、精修 → ±150ms 对齐算 Se/+P/F1。

Results：100 号干净记录 100% 验证链路；全库看 CSV 和柱状图；全局指标填 CSV 跑出来的数。

Failure Analysis：104 起搏记录漏检多，原因是阈值被前段大峰抬高；108 噪声记录误检多，原因是运动伪影。各自写了改进方向。

