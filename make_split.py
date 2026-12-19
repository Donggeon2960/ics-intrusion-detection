"""
시간순 train/test 분할 — 모든 모델 공통 전처리
=================================================
dataset_flows.csv를 'start' 컬럼 기준으로 정렬한 뒤
앞 80% = train.csv, 뒤 20% = test.csv 로 저장한다.
모든 모델은 이 파일을 공통으로 사용해야 공정한 비교가 가능하다.

실행:
    .venv\\Scripts\\python.exe make_split.py

출력:
    results/train.csv  (약 80%, ~3 GB)
    results/test.csv   (약 20%, ~0.75 GB)
"""

import os
import pandas as pd

DATA_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(DATA_DIR, "results")
DATASET     = os.path.join(RESULTS_DIR, "dataset_flows.csv")
TRAIN_PATH  = os.path.join(RESULTS_DIR, "train.csv")
TEST_PATH   = os.path.join(RESULTS_DIR, "test.csv")


def main():
    print("=== 시간순 Train/Test 분할 ===")
    print(f"입력: {DATASET}")
    print("로딩 중... (1~2분 소요)")

    df = pd.read_csv(DATASET)
    print(f"전체: {len(df):,}행, {df.shape[1]}열")

    df = df.sort_values("start").reset_index(drop=True)
    print("'start' 기준 시간순 정렬 완료")

    split_idx = int(len(df) * 0.8)
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]

    print(f"\nTrain: {len(train):,}행  |  Test: {len(test):,}행")
    print("\nTest 클래스 분포 (IT_M_Label):")
    print(test["IT_M_Label"].value_counts().sort_index().to_string())

    print(f"\ntrain.csv 저장 중... (~3GB, 수분 소요)")
    train.to_csv(TRAIN_PATH, index=False)
    print(f"test.csv 저장 중...")
    test.to_csv(TEST_PATH, index=False)

    print(f"\n완료:")
    print(f"  {TRAIN_PATH}")
    print(f"  {TEST_PATH}")


if __name__ == "__main__":
    main()
