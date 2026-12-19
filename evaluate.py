"""
모델 성능 비교 및 차트 생성
==============================
1단계: 4개 모델의 예측 결과를 집계해 종합 성능 비교표 출력
       → results/predictions/benchmark_summary.csv 저장
2단계: benchmark_summary.csv와 예측 CSV를 읽어 12개 차트 생성
       → results/charts/ (혼동행렬 4개 + 비교 차트 8개)

전제:
    results/predictions/predictions_transformer.csv  — transformer.py 실행 후 생성
    results/predictions/predictions_rf.csv           — random_forest.py 실행 후 생성
    results/predictions/predictions_xgb.csv          — xgboost_model.py 실행 후 생성
    results/predictions/predictions_lstmvae.csv      — vae_lstm_torch.py 실행 후 생성

실행:
    .venv\\Scripts\\python.exe -u evaluate.py
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score
)

warnings.filterwarnings("ignore")

# ── 경로 설정 ────────────────────────────────────────────────────────────
_BASE        = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR  = os.path.join(_BASE, "results")
PRED_DIR     = os.path.join(RESULTS_DIR, "predictions")
CHARTS_DIR   = os.path.join(RESULTS_DIR, "charts")

CLASS_NAMES = ["Normal", "ddos", "ip-scan", "mitm", "port-scan", "replay"]

MODELS = {
    "Transformer": {
        "pred":   "predictions_transformer.csv",
        "timing": "timing_transformer.json",
    },
    "Random Forest": {
        "pred":   "predictions_rf.csv",
        "timing": "timing_rf.json",
    },
    "XGBoost": {
        "pred":   "predictions_xgb.csv",
        "timing": "timing_xgb.json",
    },
    "LSTM-VAE": {
        "pred":   "predictions_lstmvae.csv",
        "timing": "timing_lstmvae.json",
    },
}

# ── 색상 설정 ────────────────────────────────────────────────────────────
C_TRANS = "#4472C4"   # 파랑  (Transformer)
C_RF    = "#ED7D31"   # 주황  (Random Forest)
C_XGB   = "#A9D18E"   # 녹색  (XGBoost)
C_LSTM  = "#9B59B6"   # 보라  (LSTM-VAE)
COLORS  = [C_TRANS, C_RF, C_XGB, C_LSTM]
SHORTS  = ["Trans.", "RF", "XGB", "LSTM-VAE"]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         12,
    "axes.titlesize":    15,
    "axes.labelsize":    12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",
})


# ══════════════════════════════════════════════════════════════════════════
# 1단계: 벤치마크 집계
# ══════════════════════════════════════════════════════════════════════════

def load_predictions(path: str):
    df = pd.read_csv(path)
    if "true_label" in df.columns and "pred_label" in df.columns:
        return df["true_label"].tolist(), df["pred_label"].tolist()
    if "y_true" in df.columns and "y_pred" in df.columns:
        idx2name = {i: n for i, n in enumerate(CLASS_NAMES)}
        return (
            [idx2name[y] for y in df["y_true"]],
            [idx2name[y] for y in df["y_pred"]],
        )
    raise ValueError(f"인식할 수 없는 CSV 컬럼: {list(df.columns)}")


def compute_metrics(y_true, y_pred):
    acc      = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro",    labels=CLASS_NAMES, zero_division=0)
    w_f1     = f1_score(y_true, y_pred, average="weighted", labels=CLASS_NAMES, zero_division=0)
    report   = classification_report(
        y_true, y_pred, labels=CLASS_NAMES, output_dict=True, zero_division=0
    )
    return {
        "accuracy":     acc,
        "macro_f1":     macro_f1,
        "weighted_f1":  w_f1,
        "per_class_f1": {cls: report[cls]["f1-score"] for cls in CLASS_NAMES},
    }


def run_benchmark():
    sep = "=" * 72
    print(sep)
    print("  1단계: 모델 성능 비교 벤치마크")
    print(sep)

    all_metrics = {}
    all_timing  = {}

    for model_name, paths in MODELS.items():
        pred_path   = os.path.join(PRED_DIR, paths["pred"])
        timing_path = os.path.join(PRED_DIR, paths["timing"])

        if not os.path.exists(pred_path):
            print(f"  [건너뜀] {model_name}: {paths['pred']} 없음")
            continue

        y_true, y_pred = load_predictions(pred_path)
        all_metrics[model_name] = compute_metrics(y_true, y_pred)

        if os.path.exists(timing_path):
            with open(timing_path) as f:
                all_timing[model_name] = json.load(f)

        print(f"  [완료] {model_name}: {len(y_true):,}샘플")

    if not all_metrics:
        print("\n  평가할 예측 파일이 없습니다. 각 모델을 먼저 실행하세요.")
        return None, None

    # ── 종합 성능 표 ─────────────────────────────────────────
    print(f"\n{sep}")
    print("  종합 성능 비교")
    print(sep)
    W = 22
    print(f"{'모델':<{W}} {'Accuracy':>10} {'Macro-F1':>10} {'Weighted-F1':>13} {'ms/sample':>11}")
    print("-" * 72)
    for name, m in all_metrics.items():
        t  = all_timing.get(name, {})
        ms = t.get("inference_ms_per_sample")
        ms_str = f"{ms:.4f}" if ms is not None else "N/A"
        print(
            f"{name:<{W}} {m['accuracy']:>10.4f} {m['macro_f1']:>10.4f}"
            f" {m['weighted_f1']:>13.4f} {ms_str:>11}"
        )
    print("-" * 72)

    # ── Per-class F1 표 ──────────────────────────────────────
    print(f"\n  Per-class F1:")
    col_w = 11
    header = f"{'모델':<{W}}" + "".join(f"{c:>{col_w}}" for c in CLASS_NAMES)
    print(header)
    print("-" * (W + col_w * len(CLASS_NAMES)))
    for name, m in all_metrics.items():
        row = f"{name:<{W}}"
        for cls in CLASS_NAMES:
            row += f"{m['per_class_f1'].get(cls, 0.0):>{col_w}.4f}"
        print(row)
    print("-" * (W + col_w * len(CLASS_NAMES)))

    # ── 학습 시간 ────────────────────────────────────────────
    train_entries = [(n, t) for n, t in all_timing.items() if "train_time_sec" in t]
    if train_entries:
        print("\n  학습 시간:")
        for name, t in train_entries:
            sec = t["train_time_sec"]
            if sec is None:
                print(f"  {name:<{W}}: N/A (eval-only)")
            else:
                print(f"  {name:<{W}}: {sec:.1f}초  ({sec/60:.1f}분)")

    # ── CSV 저장 ─────────────────────────────────────────────
    rows = []
    for name, m in all_metrics.items():
        t = all_timing.get(name, {})
        row = {
            "model":                    name,
            "accuracy":                 round(m["accuracy"],    4),
            "macro_f1":                 round(m["macro_f1"],    4),
            "weighted_f1":              round(m["weighted_f1"], 4),
            "train_time_sec":           t.get("train_time_sec",          "N/A"),
            "inference_ms_per_sample":  t.get("inference_ms_per_sample", "N/A"),
        }
        for cls in CLASS_NAMES:
            row[f"f1_{cls}"] = round(m["per_class_f1"].get(cls, 0.0), 4)
        rows.append(row)

    summary_path = os.path.join(PRED_DIR, "benchmark_summary.csv")
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\n  결과 저장: {summary_path}")
    print(sep)

    return all_metrics, all_timing


# ══════════════════════════════════════════════════════════════════════════
# 2단계: 차트 생성
# ══════════════════════════════════════════════════════════════════════════

def load_cm(model_name: str):
    fname = MODELS[model_name]["pred"]
    df_p  = pd.read_csv(os.path.join(PRED_DIR, fname))
    if "true_label" in df_p.columns:
        cm = confusion_matrix(df_p["true_label"], df_p["pred_label"], labels=CLASS_NAMES)
    else:
        idx2name = {i: n for i, n in enumerate(CLASS_NAMES)}
        cm = confusion_matrix(
            [idx2name[y] for y in df_p["y_true"]],
            [idx2name[y] for y in df_p["y_pred"]],
            labels=CLASS_NAMES,
        )
    rs   = cm.sum(axis=1, keepdims=True).astype(float)
    norm = np.divide(cm.astype(float), rs,
                     out=np.zeros_like(cm, dtype=float), where=rs != 0)
    return cm, norm


def run_charts():
    sep = "=" * 72
    print(f"\n{sep}")
    print("  2단계: 차트 생성")
    print(f"  저장 위치: {CHARTS_DIR}")
    print(sep)

    summary_path = os.path.join(PRED_DIR, "benchmark_summary.csv")
    if not os.path.exists(summary_path):
        print(f"  [오류] {summary_path} 없음 — 1단계가 먼저 완료되어야 합니다.")
        return

    df = pd.read_csv(summary_path)
    # 가용 모델만 필터링 (건너뛴 모델 제외)
    available_models = [m for m in list(MODELS.keys()) if m in df["model"].values]
    df = df.set_index("model").loc[available_models].reset_index()

    n_models = len(available_models)
    colors   = [COLORS[list(MODELS.keys()).index(m)] for m in available_models]
    shorts   = [SHORTS[list(MODELS.keys()).index(m)] for m in available_models]

    f1_cols   = [f"f1_{c}" for c in CLASS_NAMES]
    macro_f1  = df["macro_f1"].values
    accuracy  = df["accuracy"].values
    ms_sample = df["inference_ms_per_sample"].values
    f1_matrix = df[f1_cols].values
    train_sec = df["train_time_sec"].values
    x4        = np.arange(n_models)
    n_cls     = len(CLASS_NAMES)

    # ── 혼동행렬 × n_models ─────────────────────────────────
    for model in available_models:
        _, norm = load_cm(model)
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for i in range(n_cls):
            for j in range(n_cls):
                v = norm[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color="white" if v > 0.6 else "black")
        ax.set_xticks(range(n_cls))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=10)
        ax.set_yticks(range(n_cls))
        ax.set_yticklabels(CLASS_NAMES, fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        ax.set_title(f"Confusion Matrix — {model} (Normalized)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fname = "cm_" + model.replace(" ", "_").replace("-", "_").lower() + ".png"
        plt.savefig(os.path.join(CHARTS_DIR, fname))
        plt.close()
        print(f"  [저장] {fname}")

    # ── Chart 01 — 종합 성능 비교 ───────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("ICS Intrusion Detection — Model Comparison",
                 fontsize=17, fontweight="bold", y=1.02)
    bar_w = 0.5

    ax = axes[0]
    bars = ax.bar(x4, macro_f1, width=bar_w, color=colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, macro_f1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Macro-F1 Score", fontweight="bold")
    ax.set_xticks(x4); ax.set_xticklabels(shorts, fontsize=11)
    ax.set_ylim(0, 1.05); ax.set_ylabel("F1 Score")
    ax.axhline(0.8, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_facecolor("#f9f9f9")

    ax = axes[1]
    acc_pct = accuracy * 100
    bars = ax.bar(x4, acc_pct, width=bar_w, color=colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, acc_pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Accuracy", fontweight="bold")
    ax.set_xticks(x4); ax.set_xticklabels(shorts, fontsize=11)
    ax.set_ylim(99.4, 100.1); ax.set_ylabel("Accuracy (%)")
    ax.set_facecolor("#f9f9f9")

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "01_overall_metrics.png"))
    plt.close()
    print("  [저장] 01_overall_metrics.png")

    # ── Chart 02 — Per-class F1 그룹 막대 ───────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    xc = np.arange(n_cls)
    w  = 0.18

    for i, (model, color) in enumerate(zip(available_models, colors)):
        offset = (i - (n_models - 1) / 2) * w
        bars = ax.bar(xc + offset, f1_matrix[i], width=w,
                      label=model, color=color, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars, f1_matrix[i]):
            if val > 0.05:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.012,
                        f"{val:.2f}", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold")

    ax.set_title("Per-Class F1 Score by Model", fontsize=16, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(CLASS_NAMES, fontsize=12)
    ax.set_ylim(0, 1.22); ax.set_ylabel("F1 Score")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.axvspan(1.62, 2.62, alpha=0.07, color="red")
    ax.text(2.12, 1.14, "⚠ Rare class\n(114 samples)", ha="center",
            fontsize=9, color="red", style="italic")
    ax.set_facecolor("#f9f9f9")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "02_per_class_f1.png"))
    plt.close()
    print("  [저장] 02_per_class_f1.png")

    # ── Chart 03 — F1 히트맵 ────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    cmap_rg = LinearSegmentedColormap.from_list("rg", ["#f8d7da", "#fff3cd", "#d4edda"], N=256)
    im = ax.imshow(f1_matrix, aspect="auto", cmap=cmap_rg, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="F1 Score")
    ax.set_xticks(range(n_cls)); ax.set_xticklabels(CLASS_NAMES, fontsize=12)
    ax.set_yticks(range(n_models)); ax.set_yticklabels(available_models, fontsize=12)
    ax.set_title("Per-Class F1 Heatmap — All Models", fontsize=16, fontweight="bold")
    for i in range(n_models):
        for j in range(n_cls):
            val = f1_matrix[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="black" if val > 0.25 else "white")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "03_f1_heatmap.png"))
    plt.close()
    print("  [저장] 03_f1_heatmap.png")

    # ── Chart 04 — 추론 속도 (로그 스케일) ──────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x4, ms_sample, color=colors, width=0.5, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, ms_sample):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.35,
                f"{val:.4f} ms", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_yscale("log")
    ax.set_title("Inference Speed (ms/sample, log scale)", fontsize=15, fontweight="bold")
    ax.set_xticks(x4); ax.set_xticklabels(shorts, fontsize=12)
    ax.set_ylabel("ms / sample (log scale)")
    ax.set_facecolor("#f9f9f9")
    for i in range(1, n_models):
        speedup = ms_sample[0] / ms_sample[i]
        ax.text(i, ms_sample[i] * 0.38,
                f"{speedup:.0f}×\nfaster", ha="center", fontsize=9,
                color=colors[i], fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "04_inference_speed.png"))
    plt.close()
    print("  [저장] 04_inference_speed.png")

    # ── Chart 05 — 성능 vs 속도 트레이드오프 ────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (model, color) in enumerate(zip(available_models, colors)):
        ax.scatter(ms_sample[i], macro_f1[i], s=350, color=color,
                   zorder=5, edgecolors="white", linewidth=2)
    ax.set_ylim(0.52, 0.88)
    label_cfg = {
        "Transformer":   dict(xytext=(0.10,  0.833), ha="left"),
        "Random Forest": dict(xytext=(0.003, 0.726), ha="left"),
        "XGBoost":       dict(xytext=(0.003, 0.680), ha="left"),
        "LSTM-VAE":      dict(xytext=(0.003, 0.565), ha="left"),
    }
    for i, (model, color) in enumerate(zip(available_models, colors)):
        cfg = label_cfg.get(model, dict(xytext=(ms_sample[i], macro_f1[i] + 0.02), ha="left"))
        ax.annotate(model, xy=(ms_sample[i], macro_f1[i]),
                    xytext=cfg["xytext"],
                    fontsize=11, fontweight="bold", color=color,
                    ha=cfg["ha"], va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.5))
    ax.set_xscale("log")
    ax.set_xlabel("Inference Speed (ms/sample, log scale) — lower is faster", fontsize=11)
    ax.set_ylabel("Macro-F1 Score", fontsize=11)
    ax.set_title("Performance vs. Speed Trade-off", fontsize=15, fontweight="bold")
    ax.set_facecolor("#f9f9f9")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_tradeoff.png"))
    plt.close()
    print("  [저장] 05_tradeoff.png")

    # ── Chart 06 — 레이더 차트 ──────────────────────────────
    angles = [n / n_cls * 2 * np.pi for n in range(n_cls)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for i, (model, color) in enumerate(zip(available_models, colors)):
        vals = f1_matrix[i].tolist() + [f1_matrix[i][0]]
        ax.plot(angles, vals, "o-", linewidth=2, label=model, color=color)
        ax.fill(angles, vals, alpha=0.10, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(CLASS_NAMES, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9, color="gray")
    ax.set_title("Per-Class F1 Radar Chart", fontsize=15, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.18), fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "06_radar_chart.png"))
    plt.close()
    print("  [저장] 06_radar_chart.png")

    # ── Chart 07 — 학습 시간 ────────────────────────────────
    # Transformer는 timing_transformer.json에 null → 실측 학습이력 ~15h 사용
    TRANS_TRAIN_SEC = 54_000.0

    all_train_times  = []
    trans_approx_idx = None
    for idx, (m, t) in enumerate(zip(available_models, train_sec)):
        try:
            val = float(t)
        except (ValueError, TypeError):
            val = float("nan")
        if np.isnan(val):
            all_train_times.append(TRANS_TRAIN_SEC)
            trans_approx_idx = idx
        else:
            all_train_times.append(val)
    all_train_times = np.array(all_train_times)

    fig, ax = plt.subplots(figsize=(10, 5))
    xm   = np.arange(len(available_models))
    bars = ax.bar(xm, all_train_times, color=colors, width=0.5, edgecolor="white", linewidth=1.2)

    for i, (bar, val) in enumerate(zip(bars, all_train_times)):
        h = bar.get_height()
        if val >= 3600:
            label = f"~{val/3600:.0f}h"
        else:
            label = f"{val:.1f}s\n({val/60:.1f}min)"
        ax.text(bar.get_x() + bar.get_width()/2, h + max(all_train_times) * 0.015,
                label, ha="center", va="bottom", fontsize=11, fontweight="bold")
        if i == trans_approx_idx:
            bar.set_hatch("//")
            bar.set_edgecolor("white")

    ax.set_title("Training Time — All Models", fontsize=15, fontweight="bold")
    ax.set_xticks(xm); ax.set_xticklabels(available_models, fontsize=12)
    ax.set_ylabel("Training Time (seconds)")
    ax.set_ylim(0, max(all_train_times) * 1.25)
    ax.set_facecolor("#f9f9f9")
    if trans_approx_idx is not None:
        ax.text(0.5, -0.12,
                "* Transformer (빗금): 별도 전체 학습 실측값 ~15h (본 평가 세션에서 재학습 없음)",
                transform=ax.transAxes, ha="center", fontsize=9, color="gray", style="italic")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "07_train_time.png"))
    plt.close()
    print("  [저장] 07_train_time.png")

    # ── Chart 00 — 대시보드 (1장 요약) ──────────────────────
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle("ICS Intrusion Detection — 4-Model Benchmark Summary",
                 fontsize=20, fontweight="bold", y=0.99)
    gs = GridSpec(2, 4, figure=fig, hspace=0.50, wspace=0.38)

    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(x4, macro_f1, color=colors, width=0.55, edgecolor="white")
    for bar, val in zip(bars, macro_f1):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_title("Macro-F1", fontweight="bold")
    ax1.set_xticks(x4); ax1.set_xticklabels(shorts, fontsize=9)
    ax1.set_ylim(0, 1.08); ax1.set_facecolor("#f9f9f9")

    ax2 = fig.add_subplot(gs[0, 1])
    bars = ax2.bar(x4, accuracy * 100, color=colors, width=0.55, edgecolor="white")
    for bar, val in zip(bars, accuracy * 100):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_title("Accuracy", fontweight="bold")
    ax2.set_xticks(x4); ax2.set_xticklabels(shorts, fontsize=9)
    ax2.set_ylim(99.4, 100.12); ax2.set_facecolor("#f9f9f9")

    ax3 = fig.add_subplot(gs[0, 2])
    bars = ax3.bar(x4, ms_sample, color=colors, width=0.55, edgecolor="white")
    for bar, val in zip(bars, ms_sample):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.4,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax3.set_yscale("log"); ax3.set_title("ms/sample (log)", fontweight="bold")
    ax3.set_xticks(x4); ax3.set_xticklabels(shorts, fontsize=9)
    ax3.set_facecolor("#f9f9f9")

    ax4 = fig.add_subplot(gs[0, 3])
    xm4  = np.arange(len(available_models))
    bars = ax4.bar(xm4, all_train_times, color=colors, width=0.5, edgecolor="white")
    for i, (bar, val) in enumerate(zip(bars, all_train_times)):
        lbl = f"~{val/3600:.0f}h" if val >= 3600 else f"{val:.0f}s"
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(all_train_times)*0.02,
                 lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")
        if i == trans_approx_idx:
            bar.set_hatch("//"); bar.set_edgecolor("white")
    ax4.set_title("Train Time", fontweight="bold")
    ax4.set_xticks(xm4); ax4.set_xticklabels(shorts, fontsize=8)
    ax4.set_ylabel("seconds"); ax4.set_ylim(0, max(all_train_times) * 1.3)
    ax4.set_facecolor("#f9f9f9")

    ax5 = fig.add_subplot(gs[1, :3])
    xc = np.arange(n_cls)
    w2 = 0.17
    for i, (model, color) in enumerate(zip(available_models, colors)):
        ax5.bar(xc + (i - (n_models - 1) / 2) * w2, f1_matrix[i], width=w2,
                label=model, color=color, edgecolor="white", linewidth=0.5)
    ax5.set_title("Per-Class F1 Score", fontweight="bold")
    ax5.set_xticks(xc); ax5.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax5.set_ylim(0, 1.28); ax5.legend(fontsize=9, loc="upper right", ncol=2)
    ax5.axvspan(1.62, 2.62, alpha=0.07, color="red")
    ax5.text(2.12, 1.18, "⚠ ip-scan", ha="center", fontsize=9, color="red", style="italic")
    ax5.set_facecolor("#f9f9f9")

    ax6 = fig.add_subplot(gs[1, 3])
    cmap_rg2 = LinearSegmentedColormap.from_list("rg", ["#f8d7da", "#fff3cd", "#d4edda"], N=256)
    im = ax6.imshow(f1_matrix, aspect="auto", cmap=cmap_rg2, vmin=0, vmax=1)
    ax6.set_xticks(range(n_cls))
    ax6.set_xticklabels(CLASS_NAMES, fontsize=6, rotation=30, ha="right")
    ax6.set_yticks(range(n_models)); ax6.set_yticklabels(shorts, fontsize=9)
    ax6.set_title("F1 Heatmap", fontweight="bold")
    for i in range(n_models):
        for j in range(n_cls):
            val = f1_matrix[i, j]
            ax6.text(j, i, f"{val:.2f}", ha="center", va="center",
                     fontsize=7.5, fontweight="bold",
                     color="black" if val > 0.25 else "white")
    plt.colorbar(im, ax=ax6, fraction=0.06, pad=0.04)

    patches = [mpatches.Patch(color=c, label=m) for c, m in zip(colors, available_models)]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.01), framealpha=0.9)

    plt.savefig(os.path.join(CHARTS_DIR, "00_dashboard.png"))
    plt.close()
    print("  [저장] 00_dashboard.png")

    print(f"\n완료! 차트 저장 위치: {CHARTS_DIR}")
    files = [f for f in sorted(os.listdir(CHARTS_DIR)) if f.endswith(".png")]
    total_kb = sum(os.path.getsize(os.path.join(CHARTS_DIR, f)) for f in files) // 1024
    print(f"PNG 파일 수: {len(files)}개  |  총 크기: {total_kb} KB")


# ══════════════════════════════════════════════════════════════════════════
# 메인
# ══════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    all_metrics, all_timing = run_benchmark()
    if all_metrics:
        run_charts()


if __name__ == "__main__":
    main()
