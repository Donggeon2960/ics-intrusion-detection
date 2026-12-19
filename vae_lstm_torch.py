"""
VAE-LSTM 하이브리드 모델 — PyTorch 포팅 (개선 버전, MLP 분류기)
====================================================
[원본 2단계 구조의 문제]
  Stage1(VAE Normal-only) + Stage2(LSTM 분류) 방식은
  z공간이 "Normal 복원에 최적화"되어 공격 클래스 구분 불가.
  seq_len=1 LSTM은 사실상 Dense 레이어와 동일.

[개선 사항]
  1. End-to-end 학습: VAE 복원 손실 + 분류 손실 동시 역전파
     → z공간 자체가 6클래스 구분에 최적화됨
  2. MLPClassifier: seq_len=1 LSTM → 적절한 MLP로 교체
  3. 클래스 가중치: replay/ip-scan 희귀 클래스 손실 증폭
  4. z_dim 128: 더 풍부한 잠재공간

산출물:
  results/predictions_lstmvae.csv   — true_label, pred_label
  results/timing_lstmvae.json       — 학습/추론 시간

실행:
  .venv\\Scripts\\python.exe -u vae_lstm_torch.py
"""

import json
import os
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
    accuracy_score, classification_report, confusion_matrix, f1_score
)
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Config

# ──────────────────────────────────────────────
# 하이퍼파라미터
# ──────────────────────────────────────────────
Z_DIM              = 128       # [개선] 64 → 128
MLP_HIDDEN         = 256       # MLP 분류기 히든 차원
LEARNING_RATE      = 5e-4
EPOCHS             = 60        # end-to-end 단일 학습
BATCH_SIZE         = 512
INFER_BATCH_SIZE   = 1024
EARLY_STOP_PATIENCE = 8
MAX_SAMPLES_PER_CLASS = 50_000  # 균형 언더샘플링 상한

# 복합 손실 가중치: 복원은 정규화 역할만, 분류가 주 목적
LAMBDA_RECON = 0.001   # VAE(BCE+KL) 기여 비율
LAMBDA_CLASS = 1.0     # CrossEntropy 기여 비율


# ──────────────────────────────────────────────
# 모델
# ──────────────────────────────────────────────

class DenseVAE(nn.Module):
    """
    DenseVAE: 윈도우 Flatten → 512-256-128 인코더 → z(128) → 디코더.
    end-to-end 학습에서 복원 정규화 역할.
    """
    def __init__(self, window_size: int, num_features: int, z_dim: int = 128):
        super().__init__()
        self.window_size = window_size
        self.num_features = num_features
        self.input_dim = window_size * num_features   # 15×47=705

        self.enc = nn.Sequential(
            nn.Linear(self.input_dim, 512), nn.ReLU(),
            nn.Linear(512, 256),            nn.ReLU(),
            nn.Linear(256, 128),            nn.ReLU(),
        )
        self.z_mean_fc    = nn.Linear(128, z_dim)
        self.z_log_var_fc = nn.Linear(128, z_dim)

        self.dec = nn.Sequential(
            nn.Linear(z_dim, 128),            nn.ReLU(),
            nn.Linear(128, 256),              nn.ReLU(),
            nn.Linear(256, 512),              nn.ReLU(),
            nn.Linear(512, self.input_dim),   nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor):
        h = self.enc(x.view(x.size(0), -1))
        return self.z_mean_fc(h), self.z_log_var_fc(h)

    def reparameterize(self, z_mean, z_log_var):
        if self.training:
            return z_mean + torch.exp(0.5 * z_log_var) * torch.randn_like(z_mean)
        return z_mean

    def decode(self, z):
        return self.dec(z).view(-1, self.window_size, self.num_features)

    def forward(self, x):
        z_mean, z_log_var = self.encode(x)
        z = self.reparameterize(z_mean, z_log_var)
        return self.decode(z), z_mean, z_log_var

    def vae_loss(self, x, x_recon, z_mean, z_log_var):
        x_flat     = x.view(x.size(0), -1).clamp(0.0, 1.0)
        x_rec_flat = x_recon.view(x_recon.size(0), -1).clamp(1e-7, 1.0 - 1e-7)
        bce = F.binary_cross_entropy(x_rec_flat, x_flat,
                                     reduction='none').sum(dim=1).mean()
        kl  = (-0.5 * (1 + z_log_var - z_mean.pow(2) - z_log_var.exp())
               ).sum(dim=1).mean()
        return bce + kl


class MLPClassifier(nn.Module):
    """
    z → 6-class logits.
    seq_len=1 LSTM과 동일한 역할이지만 훨씬 직관적.
    z(128) → Linear(256,ReLU) → Dropout(0.3) → Linear(128,ReLU) → Linear(6)
    """
    def __init__(self, z_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),   nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 128),     nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, z: torch.Tensor):
        return self.net(z)


# ──────────────────────────────────────────────
# Early Stopping
# ──────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 8, mode: str = "min"):
        self.patience  = patience
        self.mode      = mode
        self.best      = float('inf') if mode == "min" else float('-inf')
        self.counter   = 0
        self.triggered = False

    def step(self, val: float) -> bool:
        improved = (val < self.best) if self.mode == "min" else (val > self.best)
        if improved:
            self.best    = val
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ──────────────────────────────────────────────
# 데이터 전처리 (config.py + dataset.py 정합)
# ──────────────────────────────────────────────

def load_and_preprocess(config: Config):
    print("=" * 62)
    print("  데이터 로딩 및 전처리")
    print("=" * 62)
    print(f"  로딩: {config.DATASET_PATH}")
    df = pd.read_csv(config.DATASET_PATH, low_memory=False)
    print(f"  원본: {df.shape}")
    df = df.sort_values(config.SORT_COLUMN).reset_index(drop=True)

    labels = df[config.TARGET_LABEL].map(config.LABEL_MAP).values
    if pd.isna(labels).any():
        raise ValueError("알 수 없는 라벨 값 존재")
    labels = labels.astype(np.int64)

    print(f"\n  레이블 분포:")
    for name, idx in config.LABEL_MAP.items():
        cnt = (labels == idx).sum()
        print(f"    [{idx}] {name:12s}: {cnt:8,}  ({cnt/len(labels)*100:.3f}%)")

    _PROTO_CATS = ["ARP", "IPV4-ICMP", "IPV4-TCP", "IPV4-UDP"]
    proto_dummies = pd.get_dummies(df["protocol"], prefix="proto", dtype=np.float32)
    for col in [f"proto_{p}" for p in _PROTO_CATS]:
        if col not in proto_dummies.columns:
            proto_dummies[col] = 0.0
    proto_dummies = proto_dummies[[f"proto_{p}" for p in _PROTO_CATS]]
    df = pd.concat([df.drop(columns=["protocol"]), proto_dummies], axis=1)

    remove_cols  = set(config.DROP_COLUMNS + config.LABEL_COLUMNS + config.ZERO_VARIANCE_COLUMNS)
    feature_cols = [c for c in df.columns if c not in remove_cols]
    print(f"\n  사용 피처 수: {len(feature_cols)}")

    features = df[feature_cols].fillna(config.FILL_VALUE).values.astype(np.float32)
    del df
    return features, labels, feature_cols


def time_split_train_test(features, labels, config: Config):
    n          = len(features)
    test_start = int(n * (1.0 - config.TEST_RATIO))
    train_feat, train_lbl = features[:test_start], labels[:test_start]
    test_feat,  test_lbl  = features[test_start:], labels[test_start:]
    print(f"\n  분할 (TEST_RATIO={config.TEST_RATIO}):")
    print(f"    Train: {len(train_feat):,}  |  Test: {len(test_feat):,}")
    return (train_feat, train_lbl), (test_feat, test_lbl)


def scale_minmax(train_feat, test_feat):
    scaler  = MinMaxScaler()
    train_s = scaler.fit_transform(train_feat).astype(np.float32)
    test_s  = scaler.transform(test_feat).astype(np.float32)
    return train_s, test_s, scaler


def make_windows_view(features, labels, window_size):
    center   = window_size // 2
    win_view = np.lib.stride_tricks.sliding_window_view(
        features, window_shape=(window_size, features.shape[1])
    )[:, 0, :, :]
    n_win   = win_view.shape[0]
    win_lbl = labels[center: center + n_win].astype(np.int64)
    return win_view, win_lbl


# ──────────────────────────────────────────────
# 균형 언더샘플링
# ──────────────────────────────────────────────

def balanced_sample_indices(labels: np.ndarray, max_per_class: int,
                             class_names: list) -> np.ndarray:
    """레이블 기반 균형 인덱스 반환 (원본 윈도우 인덱스 보존)."""
    idx_list = []
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        if len(c_idx) > max_per_class:
            sel = np.random.choice(c_idx, max_per_class, replace=False)
            print(f"    [{c}] {class_names[c]:12s}: {len(c_idx):,} → {max_per_class:,}")
        else:
            sel = c_idx
            print(f"    [{c}] {class_names[c]:12s}: {len(c_idx):,} (전체 유지)")
        idx_list.append(sel)
    all_idx = np.concatenate(idx_list)
    np.random.shuffle(all_idx)
    return all_idx


# ──────────────────────────────────────────────
# End-to-end 학습
# ──────────────────────────────────────────────

def train_end_to_end(vae: DenseVAE, clf: MLPClassifier,
                     win_data: np.ndarray, labels: np.ndarray,
                     epochs: int, batch_size: int, device: torch.device,
                     class_weights: torch.Tensor = None) -> tuple:
    """
    [핵심 개선] VAE 복원 손실 + 분류 손실 동시 역전파.

    total_loss = LAMBDA_RECON × vae_loss + LAMBDA_CLASS × weighted_CE

    이를 통해 z공간이 분류에 최적화된 표현을 학습.
    내부 80/20 val split, EarlyStopping(val_CE, patience=8).
    """
    n     = len(labels)
    split = int(n * 0.8)
    # 이미 shuffle된 상태이므로 그대로 분할
    X_tr, y_tr = win_data[:split],  labels[:split]
    X_vl, y_vl = win_data[split:],  labels[split:]

    params    = list(vae.parameters()) + list(clf.parameters())
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)
    ce_fn     = nn.CrossEntropyLoss(weight=class_weights)
    es        = EarlyStopping(patience=EARLY_STOP_PATIENCE, mode="min")

    vae.to(device).train()
    clf.to(device).train()

    print(f"\n  [End-to-End 학습]")
    print(f"    train={len(y_tr):,}  val={len(y_vl):,}")
    print(f"    epochs={epochs}  batch={batch_size}")
    print(f"    λ_recon={LAMBDA_RECON}  λ_class={LAMBDA_CLASS}")

    for epoch in range(epochs):
        # ── train ──
        vae.train(); clf.train()
        perm = np.random.permutation(len(y_tr))
        tr_loss, tr_steps = 0.0, 0
        for start in range(0, len(y_tr), batch_size):
            idx   = perm[start: start + batch_size]
            x_np  = np.ascontiguousarray(X_tr[idx]).astype(np.float32)
            x     = torch.from_numpy(x_np).to(device)
            y_b   = torch.from_numpy(y_tr[idx]).long().to(device)

            optimizer.zero_grad()
            x_recon, z_mean, z_log_var = vae(x)
            recon_loss = vae.vae_loss(x, x_recon, z_mean, z_log_var)
            logits     = clf(z_mean)           # 분류는 z_mean 사용
            cls_loss   = ce_fn(logits, y_b)
            loss       = LAMBDA_RECON * recon_loss + LAMBDA_CLASS * cls_loss
            loss.backward()
            optimizer.step()
            tr_loss  += cls_loss.item()         # 모니터링은 CE만
            tr_steps += 1

        # ── val ──
        vae.eval(); clf.eval()
        vl_loss, vl_steps = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(y_vl), batch_size):
                x_np = np.ascontiguousarray(
                    X_vl[start: start + batch_size]
                ).astype(np.float32)
                x   = torch.from_numpy(x_np).to(device)
                y_b = torch.from_numpy(
                    y_vl[start: start + batch_size]
                ).long().to(device)
                _, z_m, _ = vae(x)
                vl_loss  += ce_fn(clf(z_m), y_b).item()
                vl_steps += 1

        avg_tr = tr_loss / tr_steps
        avg_vl = vl_loss / vl_steps
        print(f"    epoch {epoch+1:3d}/{epochs}  "
              f"train_CE={avg_tr:.4f}  val_CE={avg_vl:.4f}")
        if es.step(avg_vl):
            print(f"    [EarlyStopping] best_val_CE={es.best:.4f}")
            break

    vae.eval(); clf.eval()
    return vae, clf


# ──────────────────────────────────────────────
# 추론
# ──────────────────────────────────────────────

@torch.no_grad()
def run_inference(vae: DenseVAE, clf: MLPClassifier,
                  test_win_view: np.ndarray, test_labels: np.ndarray,
                  batch_size: int, device: torch.device):
    n = len(test_labels)
    all_preds = []
    vae.eval().to(device); clf.eval().to(device)
    n_batches = (n + batch_size - 1) // batch_size

    print(f"\n  [Inference] test {n:,}개 윈도우...")
    t_start = time.perf_counter()
    for i, start in enumerate(range(0, n, batch_size)):
        x_np  = np.ascontiguousarray(test_win_view[start: start + batch_size])
        x     = torch.from_numpy(x_np).to(device)
        z_m, _ = vae.encode(x)
        preds   = clf(z_m).argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        if (i + 1) % 500 == 0 or (i + 1) == n_batches:
            print(f"    진행: {i+1}/{n_batches} ({(i+1)/n_batches*100:.1f}%)", end="\r")
    infer_time = time.perf_counter() - t_start
    print()
    return np.concatenate(all_preds), infer_time


def save_confusion_png(y_true, y_pred, class_names, save_path):
    cm      = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sum = cm.sum(axis=1, keepdims=True).astype(float)
    cm_norm = np.divide(cm.astype(float), row_sum,
                        out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5, vmin=0, vmax=1)
    ax.set_title("Confusion Matrix — LSTM-VAE (Normalized)")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  혼동행렬 저장: {save_path}")


# ──────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────

def main():
    config = Config()
    device = config.DEVICE
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.RANDOM_SEED)

    print("\n" + "=" * 62)
    print("  VAE+MLP 하이브리드  (End-to-End, 개선 버전)")
    print(f"  device: {device}  |  z_dim={Z_DIM}  |  λ_recon={LAMBDA_RECON}")
    print("=" * 62)

    # ─── 1. 데이터 로드 ────────────────────────────
    features, labels, feature_cols = load_and_preprocess(config)
    num_features = features.shape[1]

    # ─── 2. 분할 ───────────────────────────────────
    (train_f, train_l), (test_f, test_l) = time_split_train_test(
        features, labels, config
    )
    del features, labels

    # ─── 3. MinMax 스케일링 ────────────────────────
    print("\n  MinMaxScaler fit (train)...")
    train_s, test_s, scaler = scale_minmax(train_f, test_f)
    del train_f, test_f

    # ─── 4. 슬라이딩 윈도우 뷰 ────────────────────
    window_size = config.WINDOW_SIZE
    print(f"\n  슬라이딩 윈도우 뷰 생성 (size={window_size})...")
    train_win_view, train_win_lbl = make_windows_view(train_s, train_l, window_size)
    test_win_view,  test_win_lbl  = make_windows_view(test_s,  test_l,  window_size)
    print(f"    Train: {len(train_win_lbl):,}  |  Test: {len(test_win_lbl):,}")
    del train_l, test_l

    # ─── 5. 균형 언더샘플링 ───────────────────────
    print(f"\n  균형 언더샘플링 (max {MAX_SAMPLES_PER_CLASS:,}/class):")
    bal_idx = balanced_sample_indices(
        train_win_lbl, MAX_SAMPLES_PER_CLASS, config.CLASS_NAMES
    )
    # 샘플링된 윈도우만 contiguous 복사 (메모리 효율)
    bal_windows = np.ascontiguousarray(train_win_view[bal_idx]).astype(np.float32)
    bal_labels  = train_win_lbl[bal_idx]
    del train_win_view, train_s
    print(f"  학습 샘플: {len(bal_labels):,}")

    # ─── 6. 클래스 가중치 계산 ────────────────────
    unique_cls, counts = np.unique(bal_labels, return_counts=True)
    weight_arr = np.ones(config.NUM_CLASSES, dtype=np.float32)
    for cls, cnt in zip(unique_cls, counts):
        weight_arr[cls] = len(bal_labels) / (len(unique_cls) * cnt)
    class_weights_t = torch.FloatTensor(weight_arr).to(device)
    print(f"\n  클래스 가중치 (역빈도):")
    for i, (nm, w) in enumerate(zip(config.CLASS_NAMES, weight_arr)):
        print(f"    [{i}] {nm:12s}: {w:.2f}×")

    # ─── 7. 모델 초기화 ───────────────────────────
    vae = DenseVAE(window_size, num_features, z_dim=Z_DIM)
    clf = MLPClassifier(Z_DIM, MLP_HIDDEN, config.NUM_CLASSES)
    vae_params = sum(p.numel() for p in vae.parameters())
    clf_params = sum(p.numel() for p in clf.parameters())
    print(f"\n  DenseVAE:     {vae_params:,} 파라미터")
    print(f"  MLPClassifier:{clf_params:,} 파라미터")

    # ─── 8. End-to-End 학습 ───────────────────────
    train_time_start = time.perf_counter()
    vae, clf = train_end_to_end(
        vae, clf, bal_windows, bal_labels,
        EPOCHS, BATCH_SIZE, device, class_weights_t
    )
    train_time = time.perf_counter() - train_time_start
    print(f"\n  총 학습 시간: {train_time:.1f}초 ({train_time/60:.1f}분)")
    del bal_windows, bal_labels

    # ─── 9. 추론 (test split) ─────────────────────
    y_pred, infer_time = run_inference(
        vae, clf, test_win_view, test_win_lbl, INFER_BATCH_SIZE, device
    )
    y_true = test_win_lbl
    print(f"  추론 시간: {infer_time:.2f}초  "
          f"({infer_time*1000/len(y_true):.4f} ms/sample)")

    # ─── 10. 지표 ─────────────────────────────────
    acc      = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    w_f1     = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 62)
    print("  VAE+MLP 평가 결과 (test split, end-to-end)")
    print("=" * 62)
    print(f"  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro-F1    : {macro_f1:.4f}")
    print(f"  Weighted-F1 : {w_f1:.4f}")
    print()
    print(classification_report(
        y_true, y_pred,
        target_names=config.CLASS_NAMES,
        labels=list(range(config.NUM_CLASSES)),
        zero_division=0
    ))

    # ─── 11. 산출물 저장 ──────────────────────────
    os.makedirs(config.PRED_DIR, exist_ok=True)
    os.makedirs(config.CHARTS_DIR, exist_ok=True)

    pred_path = os.path.join(config.PRED_DIR, "predictions_lstmvae.csv")
    pd.DataFrame({
        "true_label": [config.CLASS_NAMES[y] for y in y_true],
        "pred_label": [config.CLASS_NAMES[y] for y in y_pred],
    }).to_csv(pred_path, index=False)
    print(f"  저장: {pred_path}")

    timing = {
        "model":                   "LSTM-VAE",
        "train_time_sec":          round(train_time, 3),
        "inference_time_sec":      round(infer_time, 6),
        "n_test_samples":          int(len(y_true)),
        "inference_ms_per_sample": round(infer_time * 1000 / len(y_true), 6),
    }
    timing_path = os.path.join(config.PRED_DIR, "timing_lstmvae.json")
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)
    print(f"  저장: {timing_path}")

    cm_path = os.path.join(config.CHARTS_DIR, "confusion_lstm-vae.png")
    save_confusion_png(y_true, y_pred, config.CLASS_NAMES, cm_path)

    print("\n" + "=" * 62)
    print("  완료! evaluate.py를 이어서 실행하세요.")
    print("  .venv\\Scripts\\python.exe -u evaluate.py")
    print("=" * 62)


if __name__ == "__main__":
    main()
