# 난임 환자 임신 성공 예측 — 해커톤 솔루션

## 결과 요약

**최종 OOF AUC = 0.73972** (가중치 최적화 앙상블)

| 모델 | OOF AUC |
|---|---|
| LightGBM | 0.73867 |
| XGBoost | 0.73917 |
| CatBoost | 0.73902 |
| 단순 평균 | 0.73970 |
| 순위 평균 | 0.73971 |
| LR 스태킹 | 0.73970 |
| **가중치 최적화** ⭐ | **0.73972** |

최적 가중치: `LGB(0.27) < XGB(0.34) < CAT(0.40)`

---

## 데이터 누수(Data Leakage) 차단 설계

대회 규칙에서 가장 강조한 부분이 데이터 누수 방지였기 때문에, 모든 변환을 `fit/transform` 패턴으로 분리했습니다.

### 차단 지점

1. **`Preprocessor` 클래스 — fit은 train만, transform은 test 적용**
   - 카테고리 매핑 사전: train 고유값으로만 구축, test의 신규값은 `-1` 처리
   - Target encoding: train 폴드의 (mean, count)로 smoothed encoding 통계 계산
   - 결측 통계: 별도로 imputation하지 않고 트리 모델의 자체 NaN 처리에 위임

2. **K-Fold 안에서 매 폴드마다 `Preprocessor`를 새로 fit**
   - 가장 위험한 누수 — target encoding을 전체 train에서 fit하면 OOF에 정답 정보가 새어들어감
   - 매 폴드마다 train fold 부분으로만 새 `Preprocessor`를 fit

3. **금지된 패턴 모두 회피**
   - `pd.get_dummies(test_df)` ❌ → train으로 만든 사전으로 매핑 ✅
   - test 통계로 결측 채우기 ❌ → 결측 자체를 플래그 피처로 보존 ✅
   - test 데이터 scaler fit ❌ → 트리 모델 사용으로 스케일링 불필요 ✅

---

## 도메인 지식 적용

### 카테고리 → 순서형 인코딩

데이터 명세를 분석하면 단순 명목형이 아닌 **순서형(ordinal)** 변수가 많이 있었습니다:

- **횟수 컬럼 10종** (`'0회'`, `'1회'`, …, `'6회 이상'`) → `0, 1, …, 6`
- **나이대** (`'만18-34세'`, `'만35-37세'`, …) → 0~5, `'알 수 없음'` → NaN
- **기증자 나이** (`'만20세 이하'`, …, `'만41-45세'`) → 0~5

### 결측 자체가 정보인 변수

- `PGS 시술 여부`, `PGD 시술 여부`, `착상 전 유전 검사 사용 여부`: 99% 결측 → "이 시술이 시행되지 않음"이라는 신호
- `난자 해동 경과일`, `배아 해동 경과일`: 결측은 "동결 시술이 아님"을 의미
- 이런 컬럼들은 별도 `_isna_*` 플래그 피처로 변환하여 정보 보존

### 파생 피처

생물학적/임상적 의미가 있는 비율과 누적 지표를 계산:

- `_ratio_혼합_수집` = 혼합된 난자 / 수집된 신선 난자 → **2번째로 중요한 피처**
- `_ratio_ICSI_배아` = ICSI 배아 / ICSI 난자 → ICSI 효율
- `_ratio_이식_생성` = 이식 배아 / 생성 배아
- `_ratio_저장_생성` = 저장 배아 / 생성 배아
- `_과거임신율` = 총 임신 / 총 시술
- `_과거출산율` = 총 출산 / 총 임신
- `_불임원인_개수` = 표시된 불임 원인 카테고리 수
- `_경과일_평균`, `_경과일_max` = 시술 경과일 종합 지표

### 고카디널리티 인코딩

- `특정 시술 유형` (24종, `ICSI:IVF` 같은 복합 표기)
- `배아 생성 주요 이유` (13종)
- → **Smoothed Target Encoding** + **Frequency Encoding** 두 가지 동시 적용 (smoothing=20)

---

## 임신 성공의 주요 영향 요인 (Top 15)

LightGBM 기준 피처 중요도:

| 순위 | 피처 | 중요도 | 해석 |
|---|---|---|---|
| 1 | 시술 당시 나이 | 296 | **가장 중요한 단일 변수** — 연령이 가임력에 결정적 |
| 2 | _ratio_혼합_수집 (파생) | 271 | 수집 난자 중 정자 혼합 가능 비율 |
| 3 | _ratio_ICSI_배아 (파생) | 219 | ICSI 효율 |
| 4 | 이식된 배아 수 | 218 | 이식 배아 수가 많을수록 성공률↑ |
| 5 | 시술 시기 코드 | 208 | 시술 시점 정보 |
| 6 | 총 생성 배아 수 | 183 | 배아 풀 크기 |
| 7 | _ratio_저장_생성 (파생) | 164 | 잉여 배아 비율 (배아 품질 간접 지표) |
| 8 | _ratio_이식_생성 (파생) | 151 | |
| 9 | _과거임신율 (파생) | 151 | 환자 개인의 가임력 시그널 |
| 10 | 수집된 신선 난자 수 | 136 | 난소 반응성 |
| 11 | 배아 이식 경과일 | 127 | 배아 발달 단계 (배반포 vs 분할기) |
| 12 | 클리닉 내 총 시술 횟수 | 127 | 환자 경험 |
| 13 | IVF 시술 횟수 | 123 | |
| 14 | _경과일_평균 (파생) | 105 | |
| 15 | 파트너 정자와 혼합된 난자 수 | 98 | |

**핵심 인사이트**: 도출된 파생 피처(비율) 6개가 Top 15에 진입하여, 단순 원본 피처보다 효율 지표가 더 강한 예측력을 보였습니다.

---

## 모델 구성

### 단일 모델

각각 3-fold StratifiedKFold OOF로 학습 (환경 시간 제한으로 5→3 축소):

- **LightGBM**: `lr=0.08, num_leaves=63, min_child_samples=80, n_est=600`
- **XGBoost**: `lr=0.08, max_depth=6, min_child_weight=10, n_est=600, tree_method=hist`
- **CatBoost**: `lr=0.10, depth=7, l2=3.0, iterations=600`

세 모델 모두 트리 기반이지만:
- LGBM: leaf-wise growth, histogram-based
- XGB: level-wise growth, histogram-based
- CAT: oblivious tree, ordered boosting

학습 알고리즘이 달라 예측이 상호 보완적입니다.

### 앙상블

4가지 앙상블 방법 비교:

1. **단순 평균** (`(lgb + xgb + cat) / 3`)
2. **순위 평균** (스케일 차이에 강건)
3. **LR 스태킹** (logit 변환 후 LogisticRegression)
4. **가중치 최적화** (Nelder-Mead로 OOF AUC 직접 최적화)

→ **WeightOpt가 가장 좋아 최종 제출본으로 채택**

---

## 폴더 구조

```
project/
├── data/
│   ├── train.csv               # 학습 데이터 (업로드)
│   └── test.csv                # 테스트 데이터 (업로드)
├── notebooks/
│   ├── eda.ipynb               # 탐색적 데이터 분석
│   ├── baseline_model.ipynb    # LGBM 베이스라인
│   └── feature_engineering.ipynb  # 피처 엔지니어링 실험
├── src/
│   ├── preprocess.py           # Preprocessor 클래스 (fit/transform 분리)
│   ├── train.py                # K-fold OOF 학습 → models/에 pkl 저장
│   └── predict.py              # 모델 로드 → 앙상블 → submission 생성
├── models/
│   ├── lgbm_fold1.pkl ~ lgbm_fold5.pkl   # 폴드별 학습 모델
│   ├── xgb_fold1.pkl  ~ xgb_fold5.pkl
│   ├── cat_fold1.pkl  ~ cat_fold5.pkl
│   ├── oof_lgbm.npy, te_lgbm.npy         # OOF 및 test 예측
│   ├── oof_xgb.npy,  te_xgb.npy
│   ├── oof_cat.npy,  te_cat.npy
│   ├── test_ids.npy                       # test ID 순서 백업
│   ├── cv_results.csv                     # 모델별 OOF AUC
│   └── feature_importance.csv             # 피처 중요도
├── submission/
│   ├── submission.csv          ⭐ 최종 제출 파일 (자동 선택된 최고 앙상블)
│   ├── submission_lgbm.csv     # 단일 모델 백업
│   ├── submission_xgb.csv
│   ├── submission_cat.csv
│   ├── submission_mean.csv     # 단순 평균
│   ├── submission_rankmean.csv # 순위 평균
│   ├── submission_lr_stack.csv # LR 스태킹
│   └── submission_weightopt.csv # 가중치 최적화
├── README.md                   # 본 문서
└── requirements.txt            # Python 의존성
```

---

## 실행 방법

### 1단계: 환경 설정 (1회만)
```bash
pip install -r requirements.txt
```

> **macOS 사용자 참고**:
> - 노트북의 한글 폰트는 `AppleGothic`(macOS 기본 제공)으로 설정되어 있어 별도 폰트 설치 불필요.
> - Apple Silicon(M1/M2/M3) 사용자는 LightGBM/XGBoost가 자동으로 ARM64 빌드를 받아오므로 별도 설정 불필요.
> - `python` 대신 `python3` 명령을 사용하는 환경이라면 아래 명령에서도 `python3 src/train.py`처럼 바꿔서 사용.

### 2단계: 데이터 배치
대회 사이트에서 받은 `train.csv`, `test.csv`를 `data/` 폴더에 넣기.

### 3단계: 모델 학습
```bash
# 세 모델(LGBM, XGB, CAT) 모두 5-fold로 학습 (총 15-25분)
python src/train.py --model all --n_splits 5

# 또는 모델별로 따로 실행
python src/train.py --model lgbm
python src/train.py --model xgb
python src/train.py --model cat

# 빠른 실험용 (3-fold + 30% 데이터)
python src/train.py --model lgbm --n_splits 3 --sample_frac 0.3
```

### 4단계: 앙상블 + 제출 파일 생성
```bash
# 자동: 4가지 앙상블을 모두 계산하고 OOF AUC 최고를 선택
python src/predict.py

# 또는 특정 방법 강제
python src/predict.py --method weightopt   # 가중치 최적화
python src/predict.py --method lr_stack    # LR 스태킹
python src/predict.py --method lgbm        # 단일 LGBM

# pkl에서 모델을 로드해 test 재예측 (test 데이터가 바뀌었을 때)
python src/predict.py --refit
```

→ `submission/submission.csv` 를 대회 사이트에 업로드.

### (선택) 노트북 활용
```bash
jupyter notebook notebooks/
```
- `eda.ipynb`: 데이터 이해
- `baseline_model.ipynb`: LGBM 단일 모델 학습 흐름
- `feature_engineering.ipynb`: 파생 피처 효과 검증

---

## 추가 개선 여지 (시간이 더 있다면)

1. **5-fold로 확장** (현재 3-fold) — 더 안정적 OOF, +0.001 기대
2. **Optuna 하이퍼파라미터 튜닝** — 각 모델 +0.001~0.003 기대
3. **시드 평균(Seed Bagging)** — seed 3~5개 평균으로 분산 감소
4. **`특정 시술 유형` 더 세밀한 인코딩** — `/`, `:` 분리해서 멀티핫 (예: `ICSI/BLASTOCYST` → `ICSI=1, BLASTOCYST=1`)
5. **Pseudo-labeling** — 고확신 test 예측을 train에 추가
6. **TabNet / FT-Transformer** — 트리와 다른 inductive bias로 다양성 추가
7. **타겟 보정(calibration)** — Platt scaling, Isotonic regression
