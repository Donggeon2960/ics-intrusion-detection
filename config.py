import os
import torch


class Config:
    # === 경로 ===
    DATA_DIR   = os.path.dirname(os.path.abspath(__file__))
    SAVE_DIR   = os.path.join(DATA_DIR, "results")           # results 루트 (dataset_flows.csv 위치)
    MODELS_DIR = os.path.join(SAVE_DIR, "models")            # 모델 파일 (.pth, scaler.pkl)
    PRED_DIR   = os.path.join(SAVE_DIR, "predictions")       # 예측 CSV / 타이밍 JSON / benchmark_summary
    CHARTS_DIR = os.path.join(SAVE_DIR, "charts")            # 시각화 PNG

    DATASET_PATH    = os.path.join(SAVE_DIR, "dataset_flows.csv")
    MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "best_model.pth")
    SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")

    # === 데이터 ===
    TARGET_LABEL = "IT_M_Label"
    SORT_COLUMN = "start"  # 시간순 정렬에 사용

    # 제거할 비수치 컬럼
    DROP_COLUMNS = [
        "sAddress", "rAddress", "sMACs", "rMACs", "sIPs", "rIPs",
        "protocol", "startDate", "endDate", "start", "end",
        "startOffset", "endOffset",
    ]

    # 제거할 제로분산 컬럼
    ZERO_VARIANCE_COLUMNS = ["sUrgRate", "rUrgRate", "sFragmentRate", "rFragmentRate"]

    # 레이블 컬럼 (피처에서 제거)
    LABEL_COLUMNS = ["IT_B_Label", "IT_M_Label", "NST_B_Label", "NST_M_Label"]

    # 클래스 매핑 (알파벳순 아닌 직관적 순서)
    LABEL_MAP = {"Normal": 0, "ddos": 1, "ip-scan": 2, "mitm": 3, "port-scan": 4, "replay": 5}
    CLASS_NAMES = ["Normal", "ddos", "ip-scan", "mitm", "port-scan", "replay"]
    NUM_CLASSES = 6

    FILL_VALUE = 0.0  # 결측값 대체값 (비TCP 플로우의 TCP 필드)

    # === 전처리 ===
    WINDOW_SIZE = 15          # 슬라이딩 윈도우 크기 (홀수: 중앙 인덱스 = 7)
    TEST_RATIO = 0.20         # 시간순 뒤 20%를 테스트셋으로
    VAL_RATIO = 0.15          # train+val 중 뒤 15%를 검증셋으로
    RANDOM_SEED = 42

    # === 모델 아키텍처 ===
    NUM_FEATURES = 47         # 43개 수치 피처 + 4개 프로토콜 원핫 (proto_ARP 등)
    D_MODEL = 256             # Transformer 임베딩 차원
    N_HEADS = 8               # 어텐션 헤드 수 (256 / 8 = 32 dims per head)
    N_ENCODER_LAYERS = 6      # Transformer Encoder 레이어 수
    DIM_FEEDFORWARD = 512     # FFN 히든 차원
    DROPOUT = 0.2             # 드롭아웃 비율

    # === 학습 ===
    BATCH_SIZE = 128
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    PATIENCE = 15             # Early stopping patience
    WARMUP_EPOCHS = 5         # LR warmup 에폭 수
    FOCAL_GAMMA = 2.0         # Focal Loss gamma (클래스 가중치 1321이 강하므로 낮춰 안정화)
    GRAD_CLIP_NORM = 1.0     # Gradient clipping max norm

    # === 디바이스 ===
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
