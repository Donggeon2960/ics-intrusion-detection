# 스마트 공장(ICS) 네트워크 침입 탐지 모델 비교

산업제어시스템(ICS) 네트워크 플로우 데이터로 **Transformer · LSTM-VAE · Random Forest · XGBoost**를 같은 시간순 분할에서 학습·평가하고, 탐지 성능과 추론 속도를 비교했습니다.

대학 수업(딥러닝 프레임워크)의 **4인 팀 프로젝트**입니다.

| 담당 | 파일 |
|---|---|
| **저장소 주인**: Transformer, 벤치마크 통합 | `transformer.py`, `config.py`, `predict.py`, `evaluate.py` |
| **다른 팀원 3명**: 나머지 모델을 한 명씩 담당 | `vae_lstm_torch.py`, `random_forest.py`, `xgboost_model.py` |

## 데이터

- ICS-SimDataset(Mälardalen University, Kaggle 공개). `dataset_flows.csv` 8,610,017행, 원본 67개 컬럼.
- 정답은 `IT_M_Label` 6개 클래스: Normal, ddos, ip-scan, mitm, port-scan, replay.
- 데이터는 저장소에 없습니다. 배포처에서 받아 `results/dataset_flows.csv`에 둡니다. 저작권과 라이선스는 원저작자에게 있습니다.

## 방법

- 주소·MAC·IP·시간 컬럼, 레이블 컬럼, 분산이 0인 컬럼을 빼고 47개 피처(수치 43 + 프로토콜 원핫 4)를 씁니다.
- 시간순으로 정렬해 뒤쪽 20%를 테스트셋으로 씁니다(섞지 않음).
- Transformer는 연속 15개 플로우를 한 샘플로 묶습니다.

| 모델 | 주요 설정 |
|---|---|
| Transformer | 임베딩 256, 인코더 6층, 헤드 8, Focal Loss(γ=2.0), early stopping 15, INT8 동적 양자화 |
| LSTM-VAE | 이름과 달리 실제 구현은 DenseVAE + MLP 분류기 |
| Random Forest | 트리 100개, 클래스 가중치 |
| XGBoost | `hist` 트리, `balanced` 샘플 가중치, Optuna 탐색 5회 |

## 결과

과제 결과보고서에 기록한 값입니다.

| 모델 | Accuracy | Macro-F1 | Weighted-F1 | 추론 속도 (ms/샘플) | 학습 시간 |
|---|---|---|---|---|---|
| Transformer | 0.9998 | **0.8302** | 0.9998 | 0.0878 | 약 15시간(추정값) |
| LSTM-VAE | 0.9994 | 0.8147 | 0.9995 | 0.0020 | 50.2초 |
| Random Forest | 0.9986 | 0.7183 | 0.9986 | 0.0023 | 144.9초 |
| XGBoost | 0.9984 | 0.6946 | 0.9986 | 0.0014 | 78.6초 |

| 클래스별 F1 | Transformer | LSTM-VAE | Random Forest | XGBoost |
|---|---|---|---|---|
| Normal | 0.9814 | 0.9610 | 0.8642 | 0.8614 |
| ddos | 0.9998 | 0.9980 | 0.9945 | 0.9942 |
| ip-scan | 0.1702 | 0.3200 | 0.1379 | 0.0954 |
| mitm | 0.9241 | 0.8998 | 0.7701 | 0.8000 |
| port-scan | 1.0000 | 1.0000 | 0.9999 | 0.9999 |
| replay | 0.9061 | 0.7092 | 0.5431 | 0.4166 |

- 테스트셋은 port-scan이 대부분이라 Accuracy는 모두 0.998 이상입니다. 그래서 보고서는 Macro-F1을 주 지표로 씁니다.
- Transformer 학습 시간은 따로 기록하지 않은 추정값입니다.


![전체 지표](docs/01_overall_metrics.png)
![클래스별 F1](docs/02_per_class_f1.png)
![Transformer 혼동행렬](docs/cm_transformer.png)

## 한계

- ip-scan은 네 모델 모두 F1이 0.35 아래라 실제로 쓰기 어렵습니다.
- Transformer는 Macro-F1이 가장 높지만 추론이 LSTM-VAE보다 약 44배 느립니다. 실시간 용도에는 LSTM-VAE가 나을 수 있습니다.

## 실행

```bash
pip install -r requirements.txt

python make_split.py        # RF·XGBoost용 시간순 80/20 분할
python transformer.py       # GPU 권장
python vae_lstm_torch.py
python random_forest.py
python xgboost_model.py
python evaluate.py          # 비교표와 차트

# 예측 CSV만 채점
python predict.py --csv results/predictions/predictions_transformer.csv
```

## 기술 스택

Python · PyTorch · scikit-learn · XGBoost · Optuna · pandas · matplotlib · seaborn
