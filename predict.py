"""
ICS 침입 탐지 — 채점 전용 스크립트
======================================
두 가지 모드를 지원한다.

[모드 A] 예측 결과 CSV 채점  ← 팀원 공유용 주 모드
    팀원이 자신의 모델로 이미 추론을 마친 CSV 파일을 입력하면
    모델·데이터셋 없이 지표만 산정한다.

    실행:
        .venv\\Scripts\\python.exe predict.py --csv 내예측결과.csv

    CSV 필수 컬럼 (둘 중 하나):
        - y_true, y_pred           (정수 레이블  0~5)
        - true_label, pred_label   (문자열 레이블 "Normal", "ddos" 등)

[모드 B] 모델 체크포인트 직접 채점
    .pth 파일로 직접 추론 후 채점한다. (dataset_flows.csv 필요)

    실행:
        .venv\\Scripts\\python.exe predict.py
        .venv\\Scripts\\python.exe predict.py --split val
        .venv\\Scripts\\python.exe predict.py --model 경로/내모델.pth --int8

출력 (공통):
    results/predict_confusion_matrix.png  -- 정규화 혼동행렬 (--no-plot 생략 시)
    results/predict_metrics.csv           -- 요약 지표 1행
    results/predict_predictions.csv       -- 윈도우별 y_true, y_pred

모드 A 필요 파일:
    config.py, predict.py                 -- 코드 2개
    팀원 본인의 예측 결과 CSV

모드 B 필요 파일:
    config.py, model.py, dataset.py, predict.py
    results/dataset_flows.csv             -- 3.79 GB 공유 데이터셋
    본인의 best_model.pth
"""

import argparse
import json
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from config import Config
from transformer import ICSTransformer, prepare_data

# ── 기본 모델 경로 ──────────────────────────────────────────────────────
_DEFAULT_MODEL = os.path.join("results", "models", "best_model.pth")


# ── 재현성 ──────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── 추론 루프 ────────────────────────────────────────────────────────────

@torch.no_grad()
def collect_outputs(model: nn.Module, loader, device: torch.device):
    """로더 전체를 순회해 (preds, probs, labels) 반환."""
    model.to(device).eval()
    preds_list, probs_list, labels_list = [], [], []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        logits = model(batch_x)
        probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
        preds_list.append(logits.argmax(dim=1).cpu().numpy())
        labels_list.append(batch_y.numpy())
    return (
        np.concatenate(preds_list),
        np.concatenate(probs_list),
        np.concatenate(labels_list),
    )


# ── 혼동행렬 시각화 ──────────────────────────────────────────────────────

def save_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        vmin=0.0, vmax=1.0,
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix (Normalized)", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ── 메인 ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ICS 침입탐지 채점 스크립트 — CSV 또는 .pth 모델로 채점"
    )
    # ── 모드 A: 예측 결과 CSV 직접 채점 ──────────────────────────
    p.add_argument(
        "--csv", default=None, metavar="PATH",
        help="예측 결과 CSV 경로 (지정 시 모델 없이 채점). "
             "필수 컬럼: y_true+y_pred(정수) 또는 true_label+pred_label(문자열)",
    )
    # ── 모드 B: 모델 체크포인트로 추론 후 채점 ───────────────────
    p.add_argument(
        "--split", choices=["test", "val", "train"], default="test",
        help="채점 대상 분할 (모드 B 전용, 기본: test)",
    )
    p.add_argument(
        "--model", default=_DEFAULT_MODEL,
        help=f"체크포인트 경로 (모드 B 전용, 기본: {_DEFAULT_MODEL})",
    )
    p.add_argument(
        "--int8", action="store_true",
        help="INT8 동적 양자화 모델로 채점 (모드 B 전용, CPU 추론)",
    )
    # ── 공통 ──────────────────────────────────────────────────────
    p.add_argument(
        "--no-plot", action="store_true",
        help="혼동행렬 PNG 저장 생략",
    )
    return p.parse_args()


def load_labels_from_csv(csv_path: str, class_names: list) -> tuple:
    """
    예측 결과 CSV에서 (labels, preds) 정수 배열을 반환한다.
    지원 컬럼 조합:
        (a) y_true + y_pred           — 정수 레이블
        (b) true_label + pred_label   — 문자열 레이블
    """
    df = pd.read_csv(csv_path)
    cols = set(df.columns)
    name_to_idx = {name: i for i, name in enumerate(class_names)}

    if "y_true" in cols and "y_pred" in cols:
        labels = df["y_true"].to_numpy(dtype=np.int64)
        preds  = df["y_pred"].to_numpy(dtype=np.int64)
    elif "true_label" in cols and "pred_label" in cols:
        labels = df["true_label"].map(name_to_idx).to_numpy(dtype=np.int64)
        preds  = df["pred_label"].map(name_to_idx).to_numpy(dtype=np.int64)
        if np.any(np.isnan(labels.astype(float))) or np.any(np.isnan(preds.astype(float))):
            unknown = set(df["true_label"].unique()) | set(df["pred_label"].unique())
            unknown -= set(class_names)
            print(f"[오류] CSV에 알 수 없는 레이블 값이 있습니다: {unknown}")
            print(f"  허용 레이블: {class_names}")
            sys.exit(1)
    else:
        print("[오류] CSV에 필요한 컬럼이 없습니다.")
        print("  필요 컬럼 (둘 중 하나):")
        print("    y_true, y_pred             (정수: 0~5)")
        print("    true_label, pred_label     (문자열: Normal, ddos, ...)")
        print(f"  현재 CSV 컬럼: {list(df.columns)}")
        sys.exit(1)

    return labels, preds


def score_and_save(labels: np.ndarray, preds: np.ndarray,
                   config: Config, tag: str, no_plot: bool) -> None:
    """지표 계산 → 콘솔 출력 → CSV/PNG 저장."""
    acc         = accuracy_score(labels, preds)
    macro_f1    = f1_score(labels, preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    report_str  = classification_report(
        labels, preds, target_names=config.CLASS_NAMES, zero_division=0
    )
    report_dict = classification_report(
        labels, preds, target_names=config.CLASS_NAMES, zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(labels, preds)

    print(f"\n  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro-F1    : {macro_f1:.4f}")
    print(f"  Weighted-F1 : {weighted_f1:.4f}")
    print(f"\n  [Classification Report]")
    print(report_str)
    print("  [Confusion Matrix (raw count)]")
    print(cm)

    os.makedirs(config.PRED_DIR, exist_ok=True)
    os.makedirs(config.CHARTS_DIR, exist_ok=True)

    # 지표 요약 CSV
    metrics_row = {
        "source":      tag,
        "n_samples":   len(labels),
        "accuracy":    round(acc, 4),
        "macro_f1":    round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
    }
    for cls in config.CLASS_NAMES:
        metrics_row[f"f1_{cls}"] = round(
            report_dict.get(cls, {}).get("f1-score", 0.0), 4
        )
    metrics_path = os.path.join(config.PRED_DIR, "predict_metrics.csv")
    pd.DataFrame([metrics_row]).to_csv(metrics_path, index=False)
    print(f"\n  Saved: {metrics_path}")

    # 윈도우별 예측 CSV
    preds_df = pd.DataFrame({
        "y_true":     labels,
        "y_pred":     preds,
        "true_label": [config.CLASS_NAMES[y] for y in labels],
        "pred_label": [config.CLASS_NAMES[y] for y in preds],
        "correct":    (labels == preds).astype(int),
    })
    preds_path = os.path.join(config.PRED_DIR, "predict_predictions.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"  Saved: {preds_path}")

    # 혼동행렬 PNG
    if not no_plot:
        plot_path = os.path.join(config.CHARTS_DIR, "predict_confusion_matrix.png")
        save_confusion_matrix(cm, config.CLASS_NAMES, plot_path)

    print("\n" + "=" * 62)
    print("  채점 완료")
    print(f"  Macro-F1: {macro_f1:.4f}")
    print("=" * 62)


def main() -> None:
    args = parse_args()
    config = Config()
    set_seed(config.RANDOM_SEED)

    print("\n" + "=" * 62)
    print("  ICS 침입탐지 채점 스크립트")
    print("=" * 62)

    # ════════════════════════════════════════════════════════════
    # 모드 A: 예측 결과 CSV → 지표 계산 (모델·데이터셋 불필요)
    # ════════════════════════════════════════════════════════════
    if args.csv is not None:
        if not os.path.exists(args.csv):
            print(f"\n[오류] CSV 파일 없음: {args.csv}")
            sys.exit(1)

        print(f"\n  [모드 A] 예측 결과 CSV 채점")
        print(f"  입력 CSV: {args.csv}")
        print(f"  레이블 클래스: {config.CLASS_NAMES}")

        labels, preds = load_labels_from_csv(args.csv, config.CLASS_NAMES)
        print(f"  샘플 수: {len(labels):,}")

        print("\n" + "=" * 62)
        print("  지표 계산")
        print("=" * 62)

        score_and_save(labels, preds, config, tag=args.csv, no_plot=args.no_plot)
        return

    # ════════════════════════════════════════════════════════════
    # 모드 B: 모델 체크포인트 → 추론 → 지표 계산
    # ════════════════════════════════════════════════════════════
    print(f"\n  [모드 B] 모델 체크포인트 채점")

    if not os.path.exists(config.DATASET_PATH):
        print(f"\n[오류] 데이터셋 없음: {config.DATASET_PATH}")
        print("  results/dataset_flows.csv 를 배치한 후 다시 실행하세요.")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"\n[오류] 모델 체크포인트 없음: {args.model}")
        print("  --model 인자로 올바른 .pth 경로를 지정하세요.")
        print("  예) .venv\\Scripts\\python.exe predict.py --model results/best_model.pth")
        sys.exit(1)

    print(f"\n  [분할 설정] config.py 기준")
    print(f"    TEST_RATIO  : {config.TEST_RATIO}  (전체의 뒤 {config.TEST_RATIO*100:.0f}%)")
    print(f"    VAL_RATIO   : {config.VAL_RATIO}  (train+val 중 뒤 {config.VAL_RATIO*100:.0f}%)")
    print(f"    SORT_COLUMN : {config.SORT_COLUMN}")
    print(f"  팀원 간 동일한 config.py 를 사용해야 분할이 일치합니다.")
    print(f"\n  채점 대상 split: [{args.split}]")
    print(f"  모델 체크포인트: {args.model}")

    print()
    train_loader, val_loader, test_loader, _, _, _ = prepare_data(config)
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[args.split]
    print(f"\n  [{args.split}] 윈도우 수: {len(loader.dataset):,}")

    print("\n" + "=" * 62)
    print("  모델 로드")
    print("=" * 62)

    model = ICSTransformer(config)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    print(f"  파라미터 수: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    if args.int8:
        model = torch.quantization.quantize_dynamic(
            model.cpu(), {nn.Linear}, dtype=torch.qint8
        ).eval()
        device = torch.device("cpu")
        print("  INT8 양자화 적용 완료 (CPU 추론)")
    else:
        device = config.DEVICE
        model.to(device)
        print(f"  FP32 로드 완료 ({device})")

    print("\n" + "=" * 62)
    print(f"  추론 중 ({args.split} split) ...")
    print("=" * 62)

    t_infer_start = time.perf_counter()
    preds, _, labels = collect_outputs(model, loader, device)
    infer_time = time.perf_counter() - t_infer_start
    print(f"  추론 시간: {infer_time:.4f}초  →  {infer_time*1000/len(labels):.4f} ms/sample")

    print("\n" + "=" * 62)
    print("  지표 계산")
    print("=" * 62)

    tag = f"{args.split} | {args.model}"
    score_and_save(labels, preds, config, tag=tag, no_plot=args.no_plot)

    # benchmark.py용 표준 출력 (모드 B에서만, test split일 때)
    if args.split == "test":
        bench_pred = os.path.join(config.PRED_DIR, "predictions_transformer.csv")
        pd.DataFrame({
            "true_label": [config.CLASS_NAMES[y] for y in labels],
            "pred_label": [config.CLASS_NAMES[y] for y in preds],
        }).to_csv(bench_pred, index=False)

        timing = {
            "model": "Transformer",
            "inference_time_sec": round(infer_time, 6),
            "n_test_samples": int(len(labels)),
            "inference_ms_per_sample": round(infer_time * 1000 / len(labels), 6),
        }
        timing_path = os.path.join(config.PRED_DIR, "timing_transformer.json")
        with open(timing_path, "w") as f:
            json.dump(timing, f, indent=2)
        print(f"\n  evaluate.py용 저장:")
        print(f"    {bench_pred}")
        print(f"    {timing_path}")


if __name__ == "__main__":
    main()
