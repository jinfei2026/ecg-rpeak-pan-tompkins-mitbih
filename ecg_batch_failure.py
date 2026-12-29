# -*- coding: utf-8 -*-
"""
MIT-BIH 48-record batch evaluation + failure case visualization
Records: 100-234 (48 records)
Outputs:
  - mitdb_batch_results.csv
  - mitdb_batch_f1_bar.png
  - failure_record_104.png
  - failure_record_108.png
"""

import os
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, find_peaks
import wfdb

# =========================================================
# 1. 配置
# =========================================================
PN_DIR = "mitdb/1.0.0"
LOCAL_DIR = "/mnt/workspace/physionet.org/files/mitdb/1.0.0"
OUT_DIR = "/mnt/workspace"

MITDB_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

# 需要单独出失败案例图的记录
FAILURE_RECORDS = {"104", "108"}

# AAMI 五分类映射
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

# =========================================================
# 2. 数据加载（本地优先，不完整则云端回退）
# =========================================================
def load_record_safe(rec_id):
    local_base = os.path.join(LOCAL_DIR, rec_id)
    dat_path = local_base + ".dat"
    hea_path = local_base + ".hea"

    local_ok = (
        os.path.exists(dat_path)
        and os.path.exists(hea_path)
        and os.path.getsize(dat_path) >= 1_900_000  # 2通道约1.95MB，3通道约2.9MB
    )

    if local_ok:
        try:
            record = wfdb.rdrecord(local_base, channels=[0])
            ann = wfdb.rdann(local_base, "atr")
            if record.sig_len > 500_000:  # 30分钟 360Hz 应约65万点
                return record, ann, "local"
            print(f"[WARN] {rec_id} 本地长度异常: {record.sig_len}，尝试云端")
        except Exception as e:
            print(f"[WARN] {rec_id} 本地读取失败: {e}，尝试云端")

    # 云端读取
    record = wfdb.rdrecord(rec_id, pn_dir=PN_DIR, channels=[0])
    ann = wfdb.rdann(rec_id, "atr", pn_dir=PN_DIR)
    return record, ann, "cloud"


# =========================================================
# 3. 预处理与 Pan-Tompkins
# =========================================================
def preprocess_ecg(x, fs):
    x = np.nan_to_num(x, nan=0.0)
    sos = butter(3, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    b, a = iirnotch(w0=60.0, Q=30.0, fs=fs)
    y = filtfilt(b, a, y)
    return y


def pan_tompkins(x, fs):
    x = np.nan_to_num(x, nan=0.0)

    # 5-15Hz QRS bandpass
    sos_qrs = butter(3, [5.0, 15.0], btype="bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos_qrs, x)

    # 5-point derivative
    diff_kernel = np.array([1, 2, 0, -2, -1], dtype=float) / 8.0
    deriv = np.convolve(bp, diff_kernel, mode="same")

    # square
    squared = deriv ** 2

    # 150ms moving window integration
    win = max(1, int(round(0.150 * fs)))
    mwi = np.convolve(squared, np.ones(win) / win, mode="same")

    # candidate peaks, 200ms refractory
    refractory = int(round(0.200 * fs))
    cand_idx, _ = find_peaks(mwi, distance=refractory)

    # adaptive threshold
    init_n = min(len(mwi), int(2 * fs))
    init_max = float(np.max(mwi[:init_n])) if init_n > 0 else 1.0
    spki = 0.5 * init_max
    npki = 0.1 * init_max

    detections = []
    for idx in cand_idx:
        peak = float(mwi[idx])
        threshold1 = npki + 0.25 * (spki - npki)
        threshold2 = 0.5 * threshold1

        if peak > threshold1:
            detections.append(idx)
            spki = 0.125 * peak + 0.875 * spki
        elif peak > threshold2 and len(detections) > 0:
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

    # refine R peak on 5-15Hz bandpass signal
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

    refined = sorted(set(refined))
    final_r = []
    for r in refined:
        if not final_r or (r - final_r[-1]) >= refractory:
            final_r.append(r)
        else:
            if abs(bp[r]) > abs(bp[final_r[-1]]):
                final_r[-1] = r

    return np.array(final_r), bp, mwi


# =========================================================
# 4. 评估
# =========================================================
def evaluate_detection(det_samples, ann_samples, ann_symbols, fs, tol_sec=0.15):
    tol = int(round(tol_sec * fs))
    ref_positions = []
    ref_types = []

    for s, sym in zip(ann_samples, ann_symbols):
        if sym in AAMI_MAP:
            ref_positions.append(int(s))
            ref_types.append(AAMI_MAP[sym])

    ref_positions = np.array(ref_positions, dtype=int)
    det_positions = np.array(sorted(det_samples), dtype=int)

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


# =========================================================
# 5. 失败案例绘图
# =========================================================
def choose_error_window(metrics, n_samples, fs, win_sec=15):
    fp_samples = metrics["fp_list"]
    fn_samples = [p for p, _ in metrics["fn_list"]]
    err_samples = np.array(fp_samples + fn_samples, dtype=int)

    win_len = int(win_sec * fs)
    if len(err_samples) == 0:
        return 0, min(n_samples, win_len)

    # 先按 10s 分箱找错误最密集区间
    bin_len = int(10 * fs)
    bins = err_samples // bin_len
    counts = np.bincount(bins)
    best_bin = int(np.argmax(counts))

    center = best_bin * bin_len + bin_len // 2
    start = max(0, center - win_len // 2)
    end = min(n_samples, start + win_len)
    if end - start < win_len:
        start = max(0, end - win_len)
    return int(start), int(end)


def plot_failure_case(rec_id, sig, ecg_clean, bp, mwi, r_peaks, ann, metrics, fs):
    start, end = choose_error_window(metrics, len(sig), fs, win_sec=15)

    t = np.arange(start, end) / fs
    bp_seg = bp[start:end]
    mwi_seg = mwi[start:end]
    raw_seg = sig[start:end]

    # 只取窗口内的参考标注
    ref_positions = metrics["ref_positions"]
    ref_types = metrics["ref_types"]
    in_win = (ref_positions >= start) & (ref_positions < end)
    ref_p_win = ref_positions[in_win]
    ref_t_win = [ref_types[i] for i in np.where(in_win)[0]]

    # 只取窗口内检测峰
    det_win = r_peaks[(r_peaks >= start) & (r_peaks < end)]
    fp_win = np.array([p for p in metrics["fp_list"] if start <= p < end], dtype=int)
    fn_win = [(p, typ) for p, typ in metrics["fn_list"] if start <= p < end]

    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)

    # 上图：5-15Hz + MWI
    ax0 = axes[0]
    ax0.plot(t, bp_seg, color="tab:blue", lw=0.8, label="5-15 Hz ECG")
    ax0.set_ylabel("QRS band amp. (a.u.)")
    ax0.set_title(
        f"MIT-BIH Record {rec_id} Failure Case — "
        f"Se={metrics['se']:.2f}%, +P={metrics['ppv']:.2f}%, "
        f"F1={metrics['f1']:.2f}%, FP={metrics['fp']}, FN={metrics['fn']}"
    )

    ax0b = ax0.twinx()
    ax0b.plot(t, mwi_seg, color="tab:purple", alpha=0.45, lw=0.8, label="MWI (150 ms)")
    ax0b.set_ylabel("MWI (a.u.)")

    # 参考标注红线
    ymax = np.nanmax(np.abs(bp_seg)) if len(bp_seg) else 1.0
    ymax = max(ymax, 1e-6)
    for p, typ in zip(ref_p_win, ref_t_win):
        ax0.axvline(p / fs, color="red", alpha=0.28, lw=0.8)
        ax0.text(p / fs, ymax * 0.88, typ, color="red", fontsize=7)

    # 检出峰：绿色三角
    if len(det_win):
        ax0.plot(
            det_win / fs,
            bp[det_win],
            "g^",
            markersize=5,
            label="Detected R",
        )

    # FP：橙色 x
    if len(fp_win):
        ax0.plot(
            fp_win / fs,
            bp[fp_win],
            "x",
            color="darkorange",
            markersize=9,
            markeredgewidth=2.0,
            label="FP",
        )

    # FN：紫色方块
    if len(fn_win):
        fn_p = np.array([p for p, _ in fn_win])
        ax0.plot(
            fn_p / fs,
            bp[fn_p],
            "s",
            color="magenta",
            markersize=6,
            label="FN",
        )

    # 合并图例
    h0, l0 = ax0.get_legend_handles_labels()
    h0b, l0b = ax0b.get_legend_handles_labels()
    ax0.legend(h0 + h0b, l0 + l0b, loc="upper right", fontsize=8)

    # 下图：原始 ECG，便于看物理原因（起搏尖峰/噪声）
    ax1 = axes[1]
    ax1.plot(t, raw_seg, color="tab:gray", lw=0.8, label="Raw ECG (ch0)")
    ax1.set_ylabel("mV")
    ax1.set_xlabel("Time (s)")
    ax1.set_title(f"Raw ECG segment ({start / fs:.1f}s - {end / fs:.1f}s)")

    raw_ymax = np.nanmax(np.abs(raw_seg)) if len(raw_seg) else 1.0
    raw_ymax = max(raw_ymax, 1e-6)
    for p, typ in zip(ref_p_win, ref_t_win):
        ax1.axvline(p / fs, color="red", alpha=0.25, lw=0.8)
        ax1.text(p / fs, raw_ymax * 0.88, typ, color="red", fontsize=7)

    if len(det_win):
        ax1.plot(
            det_win / fs,
            sig[det_win],
            "g^",
            markersize=4,
            label="Detected R",
        )
    if len(fp_win):
        ax1.plot(
            fp_win / fs,
            sig[fp_win],
            "x",
            color="darkorange",
            markersize=9,
            markeredgewidth=2.0,
            label="FP",
        )
    if len(fn_win):
        fn_p = np.array([p for p, _ in fn_win])
        ax1.plot(
            fn_p / fs,
            sig[fn_p],
            "s",
            color="magenta",
            markersize=6,
            label="FN",
        )

    ax1.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, f"failure_record_{rec_id}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 已保存失败案例图: {out_path}")


# =========================================================
# 6. 主循环：48 条记录
# =========================================================
rows = []
fail_records = []

for idx, rec_id in enumerate(MITDB_RECORDS, 1):
    print(f"\n[{idx}/{len(MITDB_RECORDS)}] Processing record {rec_id} ...")
    try:
        record, ann, source = load_record_safe(rec_id)
        fs = float(record.fs)
        sig = np.asarray(record.p_signal).reshape(-1).astype(float)
        sig = np.nan_to_num(sig, nan=0.0)

        ecg_clean = preprocess_ecg(sig, fs)
        r_peaks, bp, mwi = pan_tompkins(sig, fs)

        metrics = evaluate_detection(r_peaks, ann.sample, ann.symbol, fs, tol_sec=0.15)

        print(
            f"    source={source}, fs={fs}, beats={metrics['n_ref']}, "
            f"Se={metrics['se']:.2f}%, +P={metrics['ppv']:.2f}%, "
            f"F1={metrics['f1']:.2f}%, FP={metrics['fp']}, FN={metrics['fn']}"
        )

        row = {
            "record": rec_id,
            "source": source,
            "n_ref": metrics["n_ref"],
            "n_det": metrics["n_det"],
            "TP": metrics["tp"],
            "FP": metrics["fp"],
            "FN": metrics["fn"],
            "Se_pct": round(metrics["se"], 3),
            "PPV_pct": round(metrics["ppv"], 3),
            "F1_pct": round(metrics["f1"], 3),
            "N": metrics["aami_counts"]["N"],
            "S": metrics["aami_counts"]["S"],
            "V": metrics["aami_counts"]["V"],
            "F": metrics["aami_counts"]["F"],
            "Q": metrics["aami_counts"]["Q"],
        }
        rows.append(row)

        if rec_id in FAILURE_RECORDS:
            plot_failure_case(rec_id, sig, ecg_clean, bp, mwi, r_peaks, ann, metrics, fs)

    except Exception as e:
        print(f"[ERROR] record {rec_id} failed: {e}")
        traceback.print_exc()
        fail_records.append(rec_id)

# =========================================================
# 7. 汇总与导出 CSV
# =========================================================
df = pd.DataFrame(rows)
csv_path = os.path.join(OUT_DIR, "mitdb_batch_results.csv")
df.to_csv(csv_path, index=False)
print(f"\n[INFO] 已保存逐记录结果: {csv_path}")

if fail_records:
    print(f"[WARN] 处理失败的记录: {fail_records}")

# 全局 micro-average（按总 TP/FP/FN）
total_tp = df["TP"].sum()
total_fp = df["FP"].sum()
total_fn = df["FN"].sum()
global_se = total_tp / (total_tp + total_fn) * 100 if (total_tp + total_fn) > 0 else 0.0
global_ppv = total_tp / (total_tp + total_fp) * 100 if (total_tp + total_fp) > 0 else 0.0
global_f1 = 2 * global_se * global_ppv / (global_se + global_ppv) if (global_se + global_ppv) > 0 else 0.0

print("\n========== GLOBAL (MICRO-AVERAGE) ==========")
print(f"Records evaluated : {len(df)}")
print(f"Total reference beats: {int(df['n_ref'].sum())}")
print(f"Total detected peaks : {int(df['n_det'].sum())}")
print(f"Total TP={int(total_tp)}, FP={int(total_fp)}, FN={int(total_fn)}")
print(f"Global Se  : {global_se:.2f} %")
print(f"Global +P  : {global_ppv:.2f} %")
print(f"Global F1  : {global_f1:.2f} %")

print("\n========== WORST 10 BY F1 ==========")
worst = df.sort_values("F1_pct").head(10)
print(worst[["record", "n_ref", "TP", "FP", "FN", "Se_pct", "PPV_pct", "F1_pct"]].to_string(index=False))

# =========================================================
# 8. 全库 F1 柱状图
# =========================================================
df_sorted = df.sort_values("F1_pct")
fig, ax = plt.subplots(figsize=(14, 6))
colors = ["crimson" if r in FAILURE_RECORDS else "steelblue" for r in df_sorted["record"]]
ax.bar(df_sorted["record"].astype(str), df_sorted["F1_pct"], color=colors)
ax.set_ylim(0, 105)
ax.set_xlabel("MIT-BIH Record")
ax.set_ylabel("F1 (%)")
ax.set_title("MIT-BIH 48-record Pan-Tompkins R-peak Detection F1")
ax.tick_params(axis="x", rotation=90, labelsize=8)
ax.axhline(global_f1, color="black", ls="--", lw=1, label=f"Global F1 = {global_f1:.2f}%")
ax.legend(loc="lower right")
fig.tight_layout()
bar_path = os.path.join(OUT_DIR, "mitdb_batch_f1_bar.png")
fig.savefig(bar_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"[INFO] 已保存全库F1图: {bar_path}")