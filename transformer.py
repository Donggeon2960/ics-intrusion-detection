"""
ICS 침입 탐지 시스템 - Transformer 모델
========================================
데이터 전처리(dataset)와 Transformer 학습/평가 코드를 통합한 단일 파일.

실행 방법:
    python transformer.py

의존성 설치:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt
"""

import argparse
import json
import math
import os
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from sklearn.preprocessing import StandardScaler

from config import Config

matplotlib.use("Agg")


# ══════════════════════════════════════════════
# 데이터 전처리 (dataset)
# ══════════════════════════════════════════════

class ICSWindowDataset(Dataset):
    """슬라이딩 윈도우 네트워크 플로우 데이터셋."""

    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        # windows: [N, window_size, num_features]
        # labels:  [N]
        self.windows = torch.FloatTensor(windows)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.windows[idx], self.labels[idx]


def make_windows(features: np.ndarray, labels: np.ndarray, window_size: int):
    """
    stride=1 슬라이딩 윈도우를 생성한다.
    레이블은 중앙 플로우(index window_size // 2)의 레이블을 사용한다.
    """
    center = window_size // 2
    n = len(features)
    num_windows = n - window_size + 1

    # 미리 할당하여 메모리 효율 향상
    windows = np.lib.stride_tricks.sliding_window_view(
        features, window_shape=(window_size, features.shape[1])
    )  # shape: [num_windows, window_size, num_features]
    windows = windows[:, 0, :, :]  # stride_tricks 결과 차원 정리

    window_labels = labels[center: center + num_windows]

    return windows.astype(np.float32), window_labels.astype(np.int64)


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """역빈도(inverse frequency) 클래스 가중치를 계산한다."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    total = counts.sum()
    weights = total / (num_classes * counts)
    # 샘플 수가 0인 클래스는 가중치 0으로 처리
    weights = np.where(counts == 0, 0.0, weights)
    return torch.FloatTensor(weights)


def prepare_data(config: Config, scaler_path: str = None):
    """
    CSV 로드 → 전처리 → 시간 기반 분할 → 스케일링 → 윈도잉 → DataLoader 반환

    Args:
        config: Config 객체
        scaler_path: None이면 train에서 fit 후 저장. 경로 지정 시 기존 scaler 로드.

    Returns:
        train_loader, val_loader, test_loader, class_weights, scaler, feature_cols
    """
    print("=" * 60)
    print("데이터 로딩 및 전처리")
    print("=" * 60)

    os.makedirs(config.MODELS_DIR, exist_ok=True)

    # 1. CSV 로드
    df = pd.read_csv(config.DATASET_PATH, low_memory=False)
    print(f"  원본 데이터 크기: {df.shape}")

    # 2. 시간순 정렬 (데이터 누출 방지)
    df = df.sort_values(config.SORT_COLUMN).reset_index(drop=True)

    # 3. 레이블 추출 및 정수 인코딩
    raw_labels = df[config.TARGET_LABEL].map(config.LABEL_MAP).values
    if np.any(pd.isna(raw_labels)):
        unknown = df[config.TARGET_LABEL][pd.isna(df[config.TARGET_LABEL].map(config.LABEL_MAP))].unique()
        raise ValueError(f"알 수 없는 레이블 값: {unknown}")
    labels = raw_labels.astype(np.int64)

    # 레이블 분포 출력
    print(f"\n  레이블 분포 ({config.TARGET_LABEL}):")
    for name, idx in config.LABEL_MAP.items():
        count = (labels == idx).sum()
        pct = count / len(labels) * 100
        print(f"    [{idx}] {name:12s}: {count:6d}  ({pct:.1f}%)")

    # 3.5. protocol 원핫 인코딩 — ARP 플로우 식별에 결정적인 신호
    # (DROP_COLUMNS에 "protocol"이 있어 그냥 두면 버려짐 → 먼저 인코딩 후 drop)
    _PROTO_CATS = ["ARP", "IPV4-ICMP", "IPV4-TCP", "IPV4-UDP"]
    proto_dummies = pd.get_dummies(df["protocol"], prefix="proto", dtype=np.float32)
    for col in [f"proto_{p}" for p in _PROTO_CATS]:
        if col not in proto_dummies.columns:
            proto_dummies[col] = 0.0
    proto_dummies = proto_dummies[[f"proto_{p}" for p in _PROTO_CATS]]
    df = pd.concat([df.drop(columns=["protocol"]), proto_dummies], axis=1)
    print(f"  프로토콜 원핫 피처: {proto_dummies.columns.tolist()}")

    # 4. 피처 컬럼 선택 (비수치, 레이블, 제로분산 제거)
    remove_cols = set(config.DROP_COLUMNS + config.LABEL_COLUMNS + config.ZERO_VARIANCE_COLUMNS)
    feature_cols = [c for c in df.columns if c not in remove_cols]
    print(f"\n  사용 피처 수: {len(feature_cols)}")

    # 5. 피처 추출 및 결측값 처리
    features = df[feature_cols].fillna(config.FILL_VALUE).values.astype(np.float32)

    # 6. 시간 기반 분할 (앞 80% = train+val, 뒤 20% = test)
    n = len(features)
    test_start = int(n * (1.0 - config.TEST_RATIO))
    val_start = int(test_start * (1.0 - config.VAL_RATIO))

    train_feat, train_labels = features[:val_start], labels[:val_start]
    val_feat, val_labels = features[val_start:test_start], labels[val_start:test_start]
    test_feat, test_labels = features[test_start:], labels[test_start:]

    print(f"\n  데이터 분할 (시간 기반):")
    print(f"    Train: {len(train_feat):6d} 행  ({val_start/n*100:.1f}%)")
    print(f"    Val  : {len(val_feat):6d} 행  ({(test_start-val_start)/n*100:.1f}%)")
    print(f"    Test : {len(test_feat):6d} 행  ({(n-test_start)/n*100:.1f}%)")

    # 7. StandardScaler: train에서만 fit (또는 기존 scaler 로드)
    # 피처 집합이 바뀌면 scaler.pkl 삭제 후 재실행 필요
    _load_path = scaler_path or config.SCALER_PATH
    if _load_path and os.path.exists(_load_path):
        scaler = joblib.load(_load_path)
        if scaler.n_features_in_ != train_feat.shape[1]:
            print(f"  [경고] 저장된 scaler의 피처 수({scaler.n_features_in_}) != 현재({train_feat.shape[1]}). 재fit.")
            scaler = StandardScaler()
            scaler.fit(train_feat)
            joblib.dump(scaler, config.SCALER_PATH)
            print(f"  스케일러 재fit 및 저장: {config.SCALER_PATH}")
        else:
            print(f"  스케일러 로드: {_load_path}")
    else:
        scaler = StandardScaler()
        scaler.fit(train_feat)
        joblib.dump(scaler, config.SCALER_PATH)
        print(f"  스케일러 fit 완료 및 저장: {config.SCALER_PATH}")
    train_feat = scaler.transform(train_feat)
    val_feat = scaler.transform(val_feat)
    test_feat = scaler.transform(test_feat)

    # 8. 슬라이딩 윈도우 생성
    W = config.WINDOW_SIZE
    train_windows, train_win_labels = make_windows(train_feat, train_labels, W)
    val_windows, val_win_labels = make_windows(val_feat, val_labels, W)
    test_windows, test_win_labels = make_windows(test_feat, test_labels, W)

    print(f"\n  슬라이딩 윈도우 (크기={W}, 중앙 인덱스={W//2}):")
    print(f"    Train 윈도우: {len(train_windows):6d}")
    print(f"    Val   윈도우: {len(val_windows):6d}")
    print(f"    Test  윈도우: {len(test_windows):6d}")

    # 9. 클래스 가중치 (train 레이블 기준)
    class_weights = compute_class_weights(train_win_labels, config.NUM_CLASSES)
    print(f"\n  클래스 가중치:")
    for i, (name, w) in enumerate(zip(config.CLASS_NAMES, class_weights)):
        print(f"    [{i}] {name:12s}: {w:.4f}")

    # 10. DataLoader 생성
    train_dataset = ICSWindowDataset(train_windows, train_win_labels)
    val_dataset = ICSWindowDataset(val_windows, val_win_labels)
    test_dataset = ICSWindowDataset(test_windows, test_win_labels)

    # WeightedRandomSampler: 클래스 균등 샘플링으로 ip-scan 배치 노출 보장
    # (shuffle=True 대신 사용 — sampler와 shuffle은 함께 쓸 수 없음)
    sample_weights = class_weights[train_win_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler,
        num_workers=0, pin_memory=(config.DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(config.DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(config.DEVICE.type == "cuda")
    )

    print("=" * 60)

    return train_loader, val_loader, test_loader, class_weights, scaler, feature_cols


def prepare_test_only(config: Config):
    """
    eval-only 모드용 메모리 효율적 테스트셋 로드.
    전체 CSV를 한 번에 올리지 않고 청크로 테스트 행만 추출.
    scaler.pkl이 반드시 존재해야 한다.
    """
    if not os.path.exists(config.SCALER_PATH):
        raise FileNotFoundError(
            f"scaler.pkl 없음: {config.SCALER_PATH}\n학습(transformer.py)을 먼저 완료하세요."
        )

    print("=" * 60)
    print("데이터 로딩 (eval-only: 테스트셋만 청크 방식)")
    print("=" * 60)

    # 1. start 컬럼만 청크로 읽어 분할 기준값 계산 (메모리 ~100MB)
    print("  분할 기준점 계산 중 (start 컬럼)...")
    start_chunks = []
    for chunk in pd.read_csv(
        config.DATASET_PATH, usecols=[config.SORT_COLUMN], chunksize=500_000
    ):
        start_chunks.append(chunk[config.SORT_COLUMN].values)
    start_arr = np.concatenate(start_chunks)
    start_arr.sort()
    total_n = len(start_arr)
    split_threshold = float(start_arr[int(total_n * (1.0 - config.TEST_RATIO))])
    del start_chunks, start_arr
    print(f"  전체 {total_n:,}행 → 테스트 기준: start >= {split_threshold:.6f}")

    # 2. 테스트 행만 청크로 필터링 (메모리 ~1-2GB)
    print("  테스트 행 로딩 중...")
    test_chunks = []
    for chunk in pd.read_csv(
        config.DATASET_PATH, low_memory=False, chunksize=500_000
    ):
        subset = chunk[chunk[config.SORT_COLUMN] >= split_threshold]
        if len(subset) > 0:
            test_chunks.append(subset)
    df = (
        pd.concat(test_chunks, ignore_index=True)
        .sort_values(config.SORT_COLUMN)
        .reset_index(drop=True)
    )
    del test_chunks
    print(f"  테스트 데이터: {len(df):,}행")

    # 3. 레이블
    raw_labels = df[config.TARGET_LABEL].map(config.LABEL_MAP).values
    labels = raw_labels.astype(np.int64)
    print(f"\n  테스트 레이블 분포:")
    for name, idx in config.LABEL_MAP.items():
        cnt = (labels == idx).sum()
        print(f"    [{idx}] {name:12s}: {cnt:6d}  ({cnt/len(labels)*100:.2f}%)")

    # 4. protocol 원핫 (prepare_data와 동일)
    _PROTO_CATS = ["ARP", "IPV4-ICMP", "IPV4-TCP", "IPV4-UDP"]
    proto_dummies = pd.get_dummies(df["protocol"], prefix="proto", dtype=np.float32)
    for col in [f"proto_{p}" for p in _PROTO_CATS]:
        if col not in proto_dummies.columns:
            proto_dummies[col] = 0.0
    proto_dummies = proto_dummies[[f"proto_{p}" for p in _PROTO_CATS]]
    df = pd.concat([df.drop(columns=["protocol"]), proto_dummies], axis=1)

    # 5. 피처 선택
    remove_cols = set(
        config.DROP_COLUMNS + config.LABEL_COLUMNS + config.ZERO_VARIANCE_COLUMNS
    )
    feature_cols = [c for c in df.columns if c not in remove_cols]
    features = df[feature_cols].fillna(config.FILL_VALUE).values.astype(np.float32)
    del df

    # 6. 기존 scaler 로드 (재fit 없음)
    scaler = joblib.load(config.SCALER_PATH)
    if scaler.n_features_in_ != features.shape[1]:
        raise ValueError(
            f"scaler 피처 수 불일치: saved={scaler.n_features_in_}, now={features.shape[1]}"
        )
    features = scaler.transform(features)
    print(f"\n  스케일러 로드: {config.SCALER_PATH}")

    # 7. 슬라이딩 윈도우
    test_windows, test_win_labels = make_windows(features, labels, config.WINDOW_SIZE)
    print(f"  테스트 윈도우: {len(test_windows):,}")

    # 8. DataLoader
    test_dataset = ICSWindowDataset(test_windows, test_win_labels)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(config.DEVICE.type == "cuda"),
    )

    # 9. 클래스 가중치 (손실 표시용)
    class_weights = compute_class_weights(test_win_labels, config.NUM_CLASSES)

    print("=" * 60)
    return test_loader, class_weights, feature_cols


# ══════════════════════════════════════════════
# Transformer 모델
# ══════════════════════════════════════════════

class ICSTransformer(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.window_size = config.WINDOW_SIZE
        self.center_idx = config.WINDOW_SIZE // 2

        self.feature_embedding = nn.Sequential(
            nn.Linear(config.NUM_FEATURES, config.D_MODEL),
            nn.LayerNorm(config.D_MODEL),
        )
        self.pos_embedding = nn.Embedding(config.WINDOW_SIZE, config.D_MODEL)
        self.register_buffer("positions", torch.arange(config.WINDOW_SIZE))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.D_MODEL,
            nhead=config.N_HEADS,
            dim_feedforward=config.DIM_FEEDFORWARD,
            dropout=config.DROPOUT,
            activation="relu",
            batch_first=True,
            norm_first=True,  # Pre-LayerNorm
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.N_ENCODER_LAYERS
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.D_MODEL),
            nn.Linear(config.D_MODEL, config.D_MODEL // 2),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.D_MODEL // 2, config.NUM_CLASSES),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_embedding(x)
        pos_emb = self.pos_embedding(self.positions)
        x = x + pos_emb.unsqueeze(0)
        x = self.transformer_encoder(x)
        return self.classifier(x[:, self.center_idx, :])

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# 재현성 설정
# ──────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────
# Focal Loss
# ──────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss with per-class alpha weighting.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    극단적 클래스 불균형(ip-scan 0.01%)에 대응.
    """
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        return ((1.0 - pt) ** self.gamma * ce_loss).mean()


# ──────────────────────────────────────────────
# LR 스케줄: Warmup + Cosine Decay
# ──────────────────────────────────────────────

def make_lr_lambda(warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


# ──────────────────────────────────────────────
# 학습 1 에폭 (Mixed Precision)
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, grad_clip):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = device.type == "cuda"

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(batch_y)
        preds = logits.argmax(dim=1)
        correct += (preds == batch_y).sum().item()
        total += len(batch_y)

    return total_loss / total, correct / total


# ──────────────────────────────────────────────
# 검증/테스트 평가
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    use_amp = device.type == "cuda"

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

        total_loss += loss.item() * len(batch_y)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    avg_loss = total_loss / len(all_labels)
    accuracy = accuracy_score(all_labels, all_preds)

    return avg_loss, accuracy, all_preds, all_labels


# ──────────────────────────────────────────────
# 시각화 함수들
# ──────────────────────────────────────────────

def plot_training_curves(history: dict, save_path: str):
    fig, ax1 = plt.subplots(figsize=(10, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("학습 곡선 (Loss & Accuracy)")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_acc"], "g--", label="Val Accuracy", linewidth=2)
    if "val_macro_f1" in history and history["val_macro_f1"]:
        ax2.plot(epochs, history["val_macro_f1"], "m-.", label="Val Macro-F1", linewidth=2)
    ax2.set_ylabel("Accuracy / Macro-F1")
    ax2.legend(loc="upper right")

    if "best_epoch" in history:
        ax1.axvline(x=history["best_epoch"], color="gray", linestyle=":",
                    label=f"Best epoch ({history['best_epoch']})")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


def plot_lr_curve(history: dict, save_path: str):
    if "lr" not in history or not history["lr"]:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(history["lr"]) + 1), history["lr"], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("LR Schedule (Warmup + Cosine Decay)")
    ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str, normalize: bool = False):
    fig, ax = plt.subplots(figsize=(8, 7))
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm, row_sums, where=row_sums != 0)
        fmt = ".2f"
        title = "혼동 행렬 (정규화)"
    else:
        cm_plot = cm
        fmt = "d"
        title = "혼동 행렬"

    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("예측 레이블", fontsize=12)
    ax.set_ylabel("실제 레이블", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


def plot_per_class_f1(report_dict: dict, class_names: list, save_path: str):
    f1_scores = [report_dict[name]["f1-score"] for name in class_names if name in report_dict]
    colors = ["green" if f > 0.9 else "orange" if f > 0.7 else "red" for f in f1_scores]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(class_names, f1_scores, color=colors, edgecolor="black", height=0.6)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score", fontsize=12)
    ax.set_title("클래스별 F1-score", fontsize=14)

    macro_f1 = report_dict.get("macro avg", {}).get("f1-score", None)
    if macro_f1 is not None:
        ax.axvline(x=macro_f1, color="navy", linestyle="--", linewidth=1.5,
                   label=f"Macro-F1: {macro_f1:.3f}")
        ax.legend()

    for bar, score in zip(bars, f1_scores):
        ax.text(score + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


def plot_class_distribution(labels: np.ndarray, class_names: list, save_path: str):
    counts = [np.sum(labels == i) for i in range(len(class_names))]
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(class_names, counts, color=colors, edgecolor="black")
    ax.set_xlabel("클래스", fontsize=12)
    ax.set_ylabel("샘플 수", fontsize=12)
    ax.set_title("학습 데이터 클래스 분포", fontsize=14)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"{count:,}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


# ──────────────────────────────────────────────
# INT8 Post-Training Dynamic Quantization
# ──────────────────────────────────────────────

def export_int8(model: nn.Module, save_path: str):
    """FP32 모델을 INT8 dynamic quantization으로 변환 후 저장."""
    model_cpu = model.cpu().eval()
    model_int8 = torch.quantization.quantize_dynamic(
        model_cpu,
        qconfig_spec={nn.Linear},
        dtype=torch.qint8,
    )
    torch.save(model_int8.state_dict(), save_path)

    # 크기 비교
    fp32_size = sum(p.numel() * p.element_size() for p in model_cpu.parameters()) / 1e6
    print(f"  FP32 파라미터 메모리: {fp32_size:.1f} MB")
    print(f"  INT8 모델 저장: {save_path}")

    return model_int8


# ──────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ICS 침입 탐지 Transformer")
    parser.add_argument("--eval-only", action="store_true",
                        help="학습 건너뜀: best_model.pth 로드 후 평가/INT8/시각화만 수행")
    parser.add_argument("--no-resume", action="store_true",
                        help="체크포인트가 있어도 처음부터 재학습")
    args = parser.parse_args()
    eval_only = args.eval_only

    config = Config()
    set_seed(config.RANDOM_SEED)
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.PRED_DIR, exist_ok=True)
    os.makedirs(config.CHARTS_DIR, exist_ok=True)
    resume_path = os.path.join(config.MODELS_DIR, "checkpoint_resume.pth")

    print("\n" + "=" * 60)
    print("ICS 침입 탐지 시스템 - Transformer 모델 v2")
    print("=" * 60)
    print(f"  디바이스: {config.DEVICE}")
    if config.DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"  Mixed Precision (FP16): ON")
    else:
        print(f"  Mixed Precision: OFF (CPU)")
    print(f"  모델 저장 경로: {config.MODELS_DIR}")
    print(f"  예측 저장 경로: {config.PRED_DIR}\n")

    # ── 1. 데이터 준비 ──────────────────────────────────────
    if eval_only:
        # eval-only: 테스트셋만 청크로 읽어 메모리 절약
        test_loader, class_weights, feature_cols = prepare_test_only(config)
        train_labels_all = np.array([])
    else:
        train_loader, val_loader, test_loader, class_weights, scaler, feature_cols = prepare_data(config)
        train_labels_all = []
        for _, labels in train_loader:
            train_labels_all.extend(labels.numpy())
        train_labels_all = np.array(train_labels_all)

    # ── 2. 모델 초기화 ──────────────────────────────────────
    model = ICSTransformer(config).to(config.DEVICE)
    total_params = model.count_parameters()
    print(f"\n  모델 파라미터 수: {total_params:,}")
    print(f"  d_model={config.D_MODEL}, ffn={config.DIM_FEEDFORWARD}, "
          f"layers={config.N_ENCODER_LAYERS}, heads={config.N_HEADS}")

    criterion = FocalLoss(
        alpha=class_weights.to(config.DEVICE),
        gamma=config.FOCAL_GAMMA,
    )

    if not eval_only:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=make_lr_lambda(config.WARMUP_EPOCHS, config.NUM_EPOCHS),
        )
        scaler_amp = torch.cuda.amp.GradScaler(enabled=(config.DEVICE.type == "cuda"))

        # ── 3. 학습 루프 ─────────────────────────────────────────
        print("\n" + "=" * 60)
        print("학습 시작")
        print("=" * 60)
        print(f"  Epochs: {config.NUM_EPOCHS}, Batch: {config.BATCH_SIZE}")
        print(f"  LR: {config.LEARNING_RATE} (warmup {config.WARMUP_EPOCHS} epochs + cosine decay)")
        print(f"  Focal Loss gamma: {config.FOCAL_GAMMA}")
        print(f"  Early stopping patience: {config.PATIENCE}\n")

        # resume 체크포인트 로드 (있으면 이어서, --no-resume이면 무시)
        start_epoch = 1
        if not args.no_resume and os.path.exists(resume_path):
            print(f"  [Resume] 체크포인트 발견: {resume_path}")
            ckpt = torch.load(resume_path, map_location=config.DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler_amp.load_state_dict(ckpt["scaler_amp_state_dict"])
            best_val_macro_f1 = ckpt["best_val_macro_f1"]
            patience_counter  = ckpt["patience_counter"]
            history           = ckpt["history"]
            start_epoch       = ckpt["epoch"] + 1
            print(f"  [Resume] Epoch {ckpt['epoch']} 완료 상태에서 재개")
            print(f"           best val macro-F1={best_val_macro_f1:.4f}, patience={patience_counter}/{config.PATIENCE}\n")
        else:
            history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": [], "lr": [], "best_epoch": 1}
            best_val_macro_f1 = -1.0
            patience_counter  = 0

        start_time = time.time()

        for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler_amp,
                config.DEVICE, config.GRAD_CLIP_NORM
            )
            val_loss, val_acc, val_preds, val_labels_ep = evaluate(model, val_loader, criterion, config.DEVICE)
            val_macro_f1 = f1_score(val_labels_ep, val_preds, average="macro", zero_division=0)

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(val_macro_f1)
            history["lr"].append(current_lr)

            print(
                f"  Epoch {epoch:3d}/{config.NUM_EPOCHS} | "
                f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  MacroF1: {val_macro_f1:.4f} | "
                f"LR: {current_lr:.2e}"
            )

            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                patience_counter = 0
                history["best_epoch"] = epoch
                torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
                print(f"           ^ Best model 저장 (val_macro_f1={val_macro_f1:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= config.PATIENCE:
                    print(f"\n  Early stopping! ({config.PATIENCE} 에폭 동안 개선 없음)")
                    break

            # 매 epoch resume 체크포인트 저장 (중단 시 이어서 가능)
            torch.save({
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_amp_state_dict": scaler_amp.state_dict(),
                "best_val_macro_f1":    best_val_macro_f1,
                "patience_counter":     patience_counter,
                "history":              history,
            }, resume_path)

        elapsed = time.time() - start_time
        print(f"\n  학습 완료! 소요 시간: {elapsed:.1f}초 ({elapsed/3600:.2f}h)")
        print(f"  Best epoch: {history['best_epoch']}, Best val macro-F1: {best_val_macro_f1:.4f}")

        # 정상 완료 시 resume 체크포인트 삭제
        if os.path.exists(resume_path):
            os.remove(resume_path)
            print(f"  Resume 체크포인트 삭제 (학습 완료)")

        meta = {
            "train_time_sec": round(elapsed, 1),
            "best_epoch": history["best_epoch"],
            "best_val_macro_f1": round(best_val_macro_f1, 6),
            "total_epochs_run": epoch,
            "d_model": config.D_MODEL,
            "dim_feedforward": config.DIM_FEEDFORWARD,
            "n_encoder_layers": config.N_ENCODER_LAYERS,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "focal_gamma": config.FOCAL_GAMMA,
            "warmup_epochs": config.WARMUP_EPOCHS,
        }
        meta_path = os.path.join(config.MODELS_DIR, "training_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"  학습 메타데이터 저장: {meta_path}")
    else:
        history = {}
        meta = {}

    # ── 4. 테스트 평가 (FP32) ────────────────────────────────
    print("\n" + "=" * 60)
    print("테스트셋 평가 (Best Model - FP32)")
    print("=" * 60)

    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
    t_infer_start = time.perf_counter()
    test_loss, test_acc, test_preds, test_labels = evaluate(
        model, test_loader, criterion, config.DEVICE
    )
    infer_time = time.perf_counter() - t_infer_start
    n_test = len(test_labels)
    print(f"  추론 시간: {infer_time:.4f}초  →  {infer_time*1000/n_test:.4f} ms/sample")

    print(f"\n  테스트 Loss    : {test_loss:.4f}")
    print(f"  테스트 Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")

    macro_f1 = f1_score(test_labels, test_preds, average="macro")
    weighted_f1 = f1_score(test_labels, test_preds, average="weighted")
    print(f"  Macro-F1       : {macro_f1:.4f}")
    print(f"  Weighted-F1    : {weighted_f1:.4f}")

    print("\n  [Classification Report]")
    report_str = classification_report(
        test_labels, test_preds,
        target_names=config.CLASS_NAMES,
        zero_division=0,
    )
    print(report_str)

    report_dict = classification_report(
        test_labels, test_preds,
        target_names=config.CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(test_labels, test_preds)
    print("  [Confusion Matrix]")
    print(cm)

    # evaluate.py용 표준 예측 파일 저장
    pd.DataFrame({
        "true_label": [config.CLASS_NAMES[y] for y in test_labels],
        "pred_label": [config.CLASS_NAMES[y] for y in test_preds],
    }).to_csv(os.path.join(config.PRED_DIR, "predictions_transformer.csv"), index=False)

    _train_time = meta.get("train_time_sec") if not eval_only else None
    timing_data = {
        "model": "Transformer",
        "train_time_sec": _train_time,
        "inference_time_sec": round(infer_time, 6),
        "n_test_samples": int(n_test),
        "inference_ms_per_sample": round(infer_time * 1000 / n_test, 6),
    }
    with open(os.path.join(config.PRED_DIR, "timing_transformer.json"), "w") as _f:
        json.dump(timing_data, _f, indent=2)
    print(f"  evaluate.py용 저장: predictions_transformer.csv, timing_transformer.json")

    # ── 5. INT8 양자화 ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("INT8 Post-Training Dynamic Quantization")
    print("=" * 60)

    int8_path = os.path.join(config.MODELS_DIR, "best_model_int8.pth")
    model_int8 = export_int8(model, int8_path)

    # INT8 모델 추론 속도 비교 (CPU, 100 배치)
    model.cpu().eval()
    dummy_input = torch.randn(config.BATCH_SIZE, config.WINDOW_SIZE, config.NUM_FEATURES)

    # quantize_dynamic 후 Linear.weight가 메서드가 되어 fast-path의 device 체크에서 크래시.
    # FP32·INT8 모두 동일 경로로 실행해 공정한 속도 비교를 보장한다.
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(100):
                model(dummy_input)
        fp32_ms = (time.perf_counter() - t0) / 100 * 1000

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(100):
                model_int8(dummy_input)
        int8_ms = (time.perf_counter() - t0) / 100 * 1000
    finally:
        torch.backends.mha.set_fastpath_enabled(True)

    print(f"  추론 속도 (배치={config.BATCH_SIZE}, CPU 100회 평균):")
    print(f"    FP32: {fp32_ms:.2f} ms/batch")
    print(f"    INT8: {int8_ms:.2f} ms/batch  ({fp32_ms/int8_ms:.2f}x 빠름)")

    model = model.to(config.DEVICE)

    # ── 6. 시각화 저장 ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("시각화 저장")
    print("=" * 60)

    if eval_only:
        print("  training_curves.png / lr_schedule.png: 재학습 후 생성 가능")
    else:
        plot_training_curves(
            history, os.path.join(config.CHARTS_DIR, "training_curves.png")
        )
        plot_lr_curve(
            history, os.path.join(config.CHARTS_DIR, "lr_schedule.png")
        )
    plot_confusion_matrix(
        cm, config.CLASS_NAMES,
        os.path.join(config.CHARTS_DIR, "confusion_matrix.png"),
        normalize=False,
    )
    plot_confusion_matrix(
        cm, config.CLASS_NAMES,
        os.path.join(config.CHARTS_DIR, "confusion_matrix_normalized.png"),
        normalize=True,
    )
    plot_per_class_f1(
        report_dict, config.CLASS_NAMES,
        os.path.join(config.CHARTS_DIR, "per_class_f1.png"),
    )
    if len(train_labels_all) > 0:
        plot_class_distribution(
            train_labels_all, config.CLASS_NAMES,
            os.path.join(config.CHARTS_DIR, "class_distribution.png"),
        )

    print("\n" + "=" * 60)
    print("완료!")
    print(f"  FP32 모델: {config.MODEL_SAVE_PATH}")
    print(f"  INT8 모델: {int8_path}")
    print(f"  예측 결과: {config.PRED_DIR}")
    print(f"  시각화:    {config.CHARTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
