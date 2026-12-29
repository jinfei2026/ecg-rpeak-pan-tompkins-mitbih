# -*- coding: utf-8 -*-
"""
MIT-BIH Arrhythmia Database
Preprocessing + Pan-Tompkins R-peak detection + AAMI mapping + metrics
Target record: 100 (MLII channel)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 远程无桌面环境，保存图片
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, iirnotch, find_peaks
import wfdb

# =========================================================
# 1. 配置
# =========================================================
RECORD_ID = "100"
PN_DIR = "mitdb/1.0.0"
LOCAL_DIR = "/mnt/workspace/physionet.org/files/mitdb/1.0.0"
OUT_DIR = "/mnt/workspace"

# 整条记录约 650,000 点（30分钟）。若想快速测试，可改为 3600（前10秒）
# 注意：整条记录指标更有说服力；10秒只有约12个心拍
SAMPTO = None

# AAMI 五分类映射
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

# =========================================================
# 2. 加载数据（带本地完整性检查与云端回退）
# =========================================================
def load_mitbih(record_id, local_dir, sampto=None):
    local_path = os.path.join(local_dir, record_id)
    dat_path = local_path + ".dat"
    hea_path = local_path + ".hea"

    # MIT-BIH 30分钟双通道 360Hz 的 .dat 约 1.95MB
    local_ok = (
        os.path.exists(dat_path)
        and os.path.exists(hea_path)
        and os.path.getsize(dat_path) >= 1_900_000
    )

    if local_ok:
        print(f"[INFO] 本地完整文件存在，读取本地: {local_path}")
        record = wfdb.rdrecord(local_path, sampfrom=0, sampto=sampto)
        ann = wfdb.rdann(local_path, "atr", sampfrom=0, sampto=sampto)
        return record, ann

    print("[INFO] 本地文件不存在或不完整，尝试从 PhysioNet 云端读取...")
    try:
        record = wfdb.rdrecord(record_id, pn_dir=PN_DIR, sampfrom=0, sampto=sampto)
        ann = wfdb.rdann(record_id, "atr", pn_dir=PN_DIR, sampfrom=0, sampto=sampto)
        return record, ann
    except Exception as e:
        print(f"[WARN] 云端读取失败: {e}")
        if os.path.exists(dat_path) and os.path.exists(hea_path):
            print("[INFO] 回退为读取本地文件的前 10 秒...")
            record = wfdb.rdrecord(local_path, sampfrom=0, sampto=3600)
            ann = wfdb.rdann(local_path, "atr", sampfrom=0, sampto=3600)
            return record, ann
        raise


record, ann = load_mitbih(RECORD_ID, LOCAL_DIR, sampto=SAMPTO)

fs = float(record.fs)
sig = record.p_signal[:, 0].astype(float)  # 通道0: MLII
print(f"[INFO] fs={fs} Hz, samples={record.sig_len}, "
      f"duration={record.sig_len / fs / 60:.2f} min, channel={record.sig_name[0]}")

# =========================================================
# 3. 预处理：0.5-40Hz 带通 + 60Hz 陷波
# =========================================================
def preprocess_ecg(x, fs):
    # 0.5-40Hz 带通，去基线漂移与高频噪声
    sos = butter(3, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)

    # 60Hz 工频陷波（MIT-BIH 采集于美国，工频为60Hz）
    b, a = iirnotch(w0=60.0, Q=30.0, fs=fs)
    from scipy.signal import filtfilt
    y = filtfilt(b, a, y)
    return y


ecg_clean = preprocess_ecg(sig, fs)

# =========================================================
# 4. Pan-Tompkins 算法
# =========================================================
def pan_tompkins(x, fs):
    """
    输入: 原始 ECG 一维信号
    输出: R峰位置(样本索引), 5-15Hz带通信号, 微分, 平方, 积分信号
    """
    # 4.1 QRS 带通: 5-15Hz
    sos_qrs = butter(3, [5.0, 15.0], btype="bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos_qrs, x)

    # 4.2 5点微分
    # 经典 Pan-Tompkins 导数核: [1, 2, 0, -2, -1]/8
    diff_kernel = np.array([1, 2, 0, -2, -1], dtype=float) / 8.0
    deriv = np.convolve(bp, diff_kernel, mode="same")

    # 4.3 平方
    squared = deriv ** 2

    # 4.4 滑动窗口积分: 150ms
    win = max(1, int(round(0.150 * fs)))
    mwi = np.convolve(squared, np.ones(win) / win, mode="same")

    # 4.5 候选峰提取: 不应期 200ms
    refractory = int(round(0.200 * fs))
    cand_idx, _ = find_peaks(mwi, distance=refractory)

    # 4.6 自适应阈值（SPKI / NPKI）
    init_n = min(len(mwi), int(2 * fs))
    init_max = float(np.max(mwi[:init_n])) if init_n > 0 else 1.0
    spki = 0.5 * init_max  # 信号峰估计
    npki = 0.1 * init_max  # 噪声峰估计

    detections = []
    for idx in cand_idx:
        peak = float(mwi[idx])
        threshold1 = npki + 0.25 * (spki - npki)
        threshold2 = 0.5 * threshold1

        if peak > threshold1:
            detections.append(idx)
            spki = 0.125 * peak + 0.875 * spki
        elif peak > threshold2 and len(detections) > 0:
            # 回溯机制：若距上一次检出过久，降低阈值补检
            if len(detections) >= 2:
                rr_recent = float(np.median(np.diff(detections[-5:])))
            else:
                rr_recent = 0.8 * fs
            if (idx - detections[-1]) > 1.66 * rr_recent:
                detections.append(idx)
                spki = 0.25 * peak + 0.75 * spki
            else:
                npki = 0.125 * peak + 0.875 * npki
        else:
            npki = 0.125 * peak + 0.875 * npki

    # 4.7 在 5-15Hz 带通信号上精修 R 峰位置
    search_left = int(round(0.12 * fs))
    search_right = int(round(0.08 * fs))
    n = len(bp)
    refined = []
    for idx in detections:
        l = max(0, idx - search_left)
        r = min(n, idx + search_right + 1)
        seg = bp[l:r]
        rel = int(np.argmax(np.abs(seg)))
        refined.append(l + rel)

    # 4.8 精修后去重（保持不应期）
    refined = sorted(set(refined))
    final_r = []
    for r in refined:
        if not final_r or (r - final_r[-1]) >= refractory:
            final_r.append(r)
        else:
            if abs(bp[r]) > abs(bp[final_r[-1]]):
                final_r[-1] = r

    return np.array(final_r), bp, deriv, squared, mwi


r_peaks, bp_qrs, deriv, squared, mwi = pan_tompkins(sig, fs)
print(f"[INFO] Pan-Tompkins 检出 R 峰数量: {len(r_peaks)}")

# =========================================================
# 5. AAMI 映射与指标计算
# =========================================================
def evaluate_detection(det_samples, ann_samples, ann_symbols, fs, tol_sec=0.15):
    """
    只统计心拍标注（N/S/V/F/Q），过滤 +、~ 等非心拍标注。
    按时间顺序做 ±150ms 容差的一对一匹配。
    """
    tol = int(round(tol_sec * fs))
    ref_positions = []
    ref_types = []

    for s, sym in zip(ann_samples, ann_symbols):
        if sym in AAMI_MAP:
            ref_positions.append(int(s))
            ref_types.append(AAMI_MAP[sym])

    ref_positions = np.array(ref_positions)
    det_positions = np.array(sorted(det_samples))

    i = j = 0
    tp = 0
    fp_list = []
    fn_list = []

    while i < len(det_positions) and j < len(ref_positions):
        diff = det_positions[i] - ref_positions[j]
        if abs(diff) <= tol:
            tp += 1
            i += 1
            j += 1
        elif diff < -tol:
            fp_list.append(int(det_positions[i]))
            i += 1
        else:
            fn_list.append((int(ref_positions[j]), ref_types[j]))
            j += 1

    while i < len(det_positions):
        fp_list.append(int(det_positions[i]))
        i += 1
    while j < len(ref_positions):
        fn_list.append((int(ref_positions[j]), ref_types[j]))
        j += 1

    fp = len(fp_list)
    fn = len(fn_list)
    se = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
    f1 = 2 * se * ppv / (se + ppv) if (se + ppv) > 0 else 0.0

    # AAMI 类别统计
    counts = {"N": 0, "S": 0, "V": 0, "F": 0, "Q": 0}
    for t in ref_types:
        counts[t] += 1

    return {
        "n_ref": len(ref_positions),
        "n_det": len(det_positions),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "se": se,
        "ppv": ppv,
        "f1": f1,
        "aami_counts": counts,
        "fp_list": fp_list,
        "fn_list": fn_list,
        "ref_positions": ref_positions,
        "ref_types": ref_types,
    }


metrics = evaluate_detection(
    r_peaks, ann.sample, ann.symbol, fs, tol_sec=0.15
)

print("\n========== Evaluation (Record 100, MLII) ==========")
print(f"Reference beats (AAMI): {metrics['n_ref']}")
print(f"Detected R peaks      : {metrics['n_det']}")
print(f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}")
print(f"Se  (Sensitivity)     : {metrics['se']:.2f} %")
print(f"+P  (PPV)             : {metrics['ppv']:.2f} %")
print(f"F1                    : {metrics['f1']:.2f} %")
print(f"AAMI class counts     : {metrics['aami_counts']}")
if metrics["fp_list"]:
    print("First 5 FP (sample, sec):",
          [(p, round(p / fs, 2)) for p in metrics["fp_list"][:5]])
if metrics["fn_list"]:
    print("First 5 FN (sample, type):", metrics["fn_list"][:5])

# =========================================================
# 6. 绘图1：滤波前后对比（前10秒）
# =========================================================
plot_n = min(len(sig), int(10 * fs))
t10 = np.arange(plot_n) / fs

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axes[0].plot(t10, sig[:plot_n], color="tab:gray", lw=0.8)
axes[0].set_title("Raw ECG (MLII, first 10 s)")
axes[0].set_ylabel("mV")

axes[1].plot(t10, ecg_clean[:plot_n], color="tab:blue", lw=0.8)
axes[1].set_title("Preprocessed ECG (0.5-40 Hz bandpass + 60 Hz notch)")
axes[1].set_ylabel("mV")

axes[2].plot(t10, bp_qrs[:plot_n], color="tab:green", lw=0.8)
axes[2].set_title("Pan-Tompkins QRS Band (5-15 Hz bandpass)")
axes[2].set_ylabel("a.u.")
axes[2].set_xlabel("Time (s)")

fig.tight_layout()
p1 = os.path.join(OUT_DIR, f"ecg_{RECORD_ID}_filter_compare.png")
fig.savefig(p1, dpi=150)
plt.close(fig)
print(f"[INFO] 已保存滤波对比图: {p1}")

# =========================================================
# 7. 绘图2：Pan-Tompkins 积分信号 + 检出R峰 vs 参考标注（前15秒）
# =========================================================
seg_n = min(len(sig), int(15 * fs))
t15 = np.arange(seg_n) / fs

# 只取本段内的检出峰和参考峰
det_seg = r_peaks[r_peaks < seg_n]
ref_seg = metrics["ref_positions"][metrics["ref_positions"] < seg_n]
ref_types_seg = [
    metrics["ref_types"][i]
    for i, p in enumerate(metrics["ref_positions"])
    if p < seg_n
]

fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True)

axes[0].plot(t15, mwi[:seg_n], color="tab:purple", lw=0.9, label="MWI (150 ms)")
axes[0].plot(
    det_seg / fs,
    mwi[det_seg],
    "go",
    markersize=6,
    label="Detected R peaks",
)
axes[0].set_title(
    f"MIT-BIH Record {RECORD_ID} — Pan-Tompkins MWI & Detected R Peaks "
    f"(Se={metrics['se']:.2f}%, +P={metrics['ppv']:.2f}%, F1={metrics['f1']:.2f}%)"
)
axes[0].set_ylabel("Integrated amp.")
axes[0].legend(loc="upper right")

axes[1].plot(t15, bp_qrs[:seg_n], color="tab:blue", lw=0.8, label="5-15 Hz ECG")
for p, sym in zip(ref_seg, ref_types_seg):
    axes[1].axvline(p / fs, color="red", alpha=0.35, lw=0.8)
    axes[1].text(
        p / fs,
        np.max(bp_qrs[:seg_n]) * 0.85,
        sym,
        color="red",
        fontsize=8,
    )
for p in det_seg:
    axes[1].plot(p / fs, bp_qrs[p], "g^", markersize=5, label="Detected R")
axes[1].set_title("QRS Band Signal: Reference annotations (red) vs Detected R peaks (green)")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("a.u.")
# 去重图例
handles, labels = axes[1].get_legend_handles_labels()
by_label = dict(zip(labels, handles))
axes[1].legend(by_label.values(), by_label.keys(), loc="upper right")

fig.tight_layout()
p2 = os.path.join(OUT_DIR, f"ecg_{RECORD_ID}_rpeaks_metrics.png")
fig.savefig(p2, dpi=150)
plt.close(fig)
print(f"[INFO] 已保存R峰与指标图: {p2}")