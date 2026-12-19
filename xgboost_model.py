"""
XGBoost — ICS 침입 탐지
=========================
make_split.py 실행 후 이 스크립트를 실행한다.
Optuna 하이퍼파라미터 탐색 포함.

실행:
    .venv\\Scripts\\python.exe xgboost_model.py

출력:
    results/predictions_xgb.csv   — benchmark.py용 예측 결과
    results/timing_xgb.json       — 학습·추론 시간
"""

import gc
import json
import os
import shutil
import time
import warnings

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PRED_DIR    = os.path.join(RESULTS_DIR, "predictions")
TRAIN_PATH  = os.path.join(RESULTS_DIR, "train.csv")
TEST_PATH   = os.path.join(RESULTS_DIR, "test.csv")

CLASS_NAMES = ["Normal", "ddos", "ip-scan", "mitm", "port-scan", "replay"]
TARGET      = "IT_M_Label"

# 모든 모델 공통: 시간 컬럼 포함 드롭 (temporal leakage 방지)
DROP_COLS = [
    "sAddress", "rAddress", "sMACs", "rMACs", "sIPs", "rIPs",
    "startDate", "endDate",
    "start", "end", "startOffset", "endOffset",
    "IT_B_Label", "NST_B_Label", "NST_M_Label",
    # IT_M_Label은 아래에서 별도 처리
]


def load(path: str, le_y: LabelEncoder, scaler: StandardScaler, fit: bool):
    print(f"  로딩: {os.path.basename(path)} ...", end=" ", flush=True)
    df = pd.read_csv(path)
    print(f"{len(df):,}행")

    # dtype 최적화 (메모리 절약)
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = df[col].astype("int32")

    y_raw = df[TARGET]
    drop  = [c for c in DROP_COLS + [TARGET] if c in df.columns]
    X     = df.drop(columns=drop)

    # protocol 등 범주형 컬럼 → LabelEncoder (원본 XGBoost 방식 유지)
    for col in X.select_dtypes(include=["object"]).columns:
        le_col = LabelEncoder()
        X[col] = le_col.fit_transform(X[col].astype(str))

    X = X.fillna(0)

    y = le_y.fit_transform(y_raw) if fit else le_y.transform(y_raw)
    X_scaled = scaler.fit_transform(X) if fit else scaler.transform(X)

    return X_scaled, y


def detect_device() -> str:
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "cpu"


def main():
    print("=" * 55)
    print("  XGBoost  (ICS 침입탐지)")
    print("=" * 55)

    device = detect_device()
    print(f"디바이스: {device}")

    le_y   = LabelEncoder()
    scaler = StandardScaler()

    X_train, y_train = load(TRAIN_PATH, le_y, scaler, fit=True)
    X_test,  y_test  = load(TEST_PATH,  le_y, scaler, fit=False)
    n_classes = len(le_y.classes_)
    print(f"피처: {X_train.shape[1]}개  |  Train {len(y_train):,}  Test {len(y_test):,}")
    print(f"레이블 매핑: { dict(zip(le_y.classes_, range(n_classes))) }")
    gc.collect()

    # Optuna용 validation split (train 내부만 사용, test 누수 없음)
    X_opt_t, X_opt_v, y_opt_t, y_opt_v = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    opt_weights = compute_sample_weight("balanced", y=y_opt_t)

    def objective(trial):
        param = {
            "verbosity": 0,
            "objective": "multi:softprob",
            "num_class": n_classes,
            "tree_method": "hist",
            "device": device,
            "max_depth": trial.suggest_int("max_depth", 5, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": 42,
            "early_stopping_rounds": 10,
        }
        m = xgb.XGBClassifier(**param)
        m.fit(X_opt_t, y_opt_t, sample_weight=opt_weights,
              eval_set=[(X_opt_v, y_opt_v)], verbose=False)
        return f1_score(y_opt_v, m.predict(X_opt_v), average="macro", zero_division=0)

    print("\nOptuna 하이퍼파라미터 탐색 중 (n_trials=5) ...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=5)
    print(f"최적 파라미터: {study.best_params}")

    del X_opt_t, X_opt_v, y_opt_t, y_opt_v, opt_weights
    gc.collect()

    # 최종 학습: train 내부의 10%를 early stopping용 val로 사용 (test 누수 없음)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    tr_weights = compute_sample_weight("balanced", y=y_tr)

    final_params = {
        **study.best_params,
        "objective": "multi:softprob",
        "num_class": n_classes,
        "tree_method": "hist",
        "device": device,
        "random_state": 42,
        "early_stopping_rounds": 15,
    }
    best_model = xgb.XGBClassifier(**final_params)

    print("\n최종 모델 학습 중 ...")
    t0 = time.perf_counter()
    best_model.fit(X_tr, y_tr, sample_weight=tr_weights,
                   eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.perf_counter() - t0
    print(f"학습 완료: {train_time:.1f}초 ({train_time/60:.1f}분)")

    del X_tr, X_val, y_tr, y_val, tr_weights, X_train, y_train
    gc.collect()

    # 추론
    print("추론 중 ...")
    t0 = time.perf_counter()
    y_pred  = best_model.predict(X_test)
    infer_t = time.perf_counter() - t0
    y_proba = best_model.predict_proba(X_test)

    # 정수 → 클래스 이름으로 디코딩
    y_test_names = le_y.inverse_transform(y_test)
    y_pred_names = le_y.inverse_transform(y_pred)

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
    print(classification_report(y_test_names, y_pred_names, zero_division=0))

    # 저장
    os.makedirs(PRED_DIR, exist_ok=True)

    pred_df = pd.DataFrame({
        "true_label": y_test_names,
        "pred_label": y_pred_names,
    })
    pred_path = os.path.join(PRED_DIR, "predictions_xgb.csv")
    pred_df.to_csv(pred_path, index=False)

    timing = {
        "model": "XGBoost",
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_t, 6),
        "n_test_samples": int(len(y_test)),
        "inference_ms_per_sample": round(infer_t * 1000 / len(y_test), 6),
    }
    timing_path = os.path.join(PRED_DIR, "timing_xgb.json")
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)

    print(f"\n저장 완료 (results/predictions/):")
    print(f"  {pred_path}")
    print(f"  {timing_path}")


if __name__ == "__main__":
    main()
