"""
Random Forest — ICS 침입 탐지
==============================
make_split.py 실행 후 이 스크립트를 실행한다.

실행:
    .venv\\Scripts\\python.exe random_forest.py

출력:
    results/predictions_rf.csv    — benchmark.py용 예측 결과
    results/timing_rf.json        — 학습·추론 시간
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PRED_DIR    = os.path.join(RESULTS_DIR, "predictions")
TRAIN_PATH  = os.path.join(RESULTS_DIR, "train.csv")
TEST_PATH   = os.path.join(RESULTS_DIR, "test.csv")

CLASS_NAMES = ["Normal", "ddos", "ip-scan", "mitm", "port-scan", "replay"]
LABEL_MAP   = {name: i for i, name in enumerate(CLASS_NAMES)}
TARGET      = "IT_M_Label"

# 모든 모델 공통: 시간 컬럼 포함 드롭 (temporal leakage 방지)
DROP_COLS = [
    "sAddress", "rAddress", "sMACs", "rMACs", "sIPs", "rIPs",
    "protocol",                           # object dtype → select_dtypes로도 제거되지만 명시
    "startDate", "endDate",
    "start", "end", "startOffset", "endOffset",
    "IT_B_Label", "IT_M_Label", "NST_B_Label", "NST_M_Label",
]


def load(path: str):
    print(f"  로딩: {os.path.basename(path)} ...", end=" ", flush=True)
    df = pd.read_csv(path)
    print(f"{len(df):,}행")

    y = df[TARGET].map(LABEL_MAP).values
    drop = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=drop).select_dtypes(exclude=["object"]).fillna(0)
    return X, y


def main():
    print("=" * 55)
    print("  Random Forest  (ICS 침입탐지)")
    print("=" * 55)

    X_train, y_train = load(TRAIN_PATH)
    X_test,  y_test  = load(TEST_PATH)
    print(f"피처: {X_train.shape[1]}개  |  Train {len(y_train):,}  Test {len(y_test):,}")

    # 클래스 가중치 (balanced + ip-scan ×3)
    classes      = np.unique(y_train)
    base_w       = compute_class_weight("balanced", classes=classes, y=y_train)
    class_w      = dict(zip(classes, base_w))
    class_w[LABEL_MAP["ip-scan"]] *= 3
    print("\n클래스 가중치:")
    for idx, w in sorted(class_w.items()):
        print(f"  {CLASS_NAMES[idx]:<12}: {w:.2f}")

    # 학습
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1,
        class_weight=class_w
    )
    print("\n학습 시작 (n_estimators=100, n_jobs=-1) ...")
    t0 = time.perf_counter()
    rf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    print(f"학습 완료: {train_time:.1f}초 ({train_time/60:.1f}분)")

    # 추론
    print("추론 중 ...")
    t0 = time.perf_counter()
    y_pred  = rf.predict(X_test)
    infer_t = time.perf_counter() - t0
    y_proba = rf.predict_proba(X_test)

    # 지표
    acc      = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro",    zero_division=0)
    w_f1     = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    roc_auc  = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

    print(f"\nAccuracy    : {acc:.4f}")
    print(f"Macro-F1    : {macro_f1:.4f}")
    print(f"Weighted-F1 : {w_f1:.4f}")
    print(f"ROC-AUC     : {roc_auc:.4f}")
    print(f"추론 시간   : {infer_t:.4f}초  →  {infer_t*1000/len(y_test):.4f} ms/sample")
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0))

    # 저장
    os.makedirs(PRED_DIR, exist_ok=True)

    pred_df = pd.DataFrame({
        "true_label": [CLASS_NAMES[y] for y in y_test],
        "pred_label": [CLASS_NAMES[y] for y in y_pred],
    })
    pred_path = os.path.join(PRED_DIR, "predictions_rf.csv")
    pred_df.to_csv(pred_path, index=False)

    timing = {
        "model": "Random Forest",
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_t, 6),
        "n_test_samples": int(len(y_test)),
        "inference_ms_per_sample": round(infer_t * 1000 / len(y_test), 6),
    }
    timing_path = os.path.join(PRED_DIR, "timing_rf.json")
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)

    print(f"\n저장 완료 (results/predictions/):")
    print(f"  {pred_path}")
    print(f"  {timing_path}")


if __name__ == "__main__":
    main()
