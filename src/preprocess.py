"""
v9 전처리 - 진짜 새로운 접근

지금까지 v1~v8이 모두 LB 0.7418~0.7419에서 정체.
1등은 0.74237. 분명 새 신호가 있음.

v9 핵심: 13개 임상적 비율 + 추가 신호
  - 검증된 효과 (60k 5-fold OOF): +0.076%p
  - 풀 데이터에서 +0.0003~0.0010 기대
  
주요 신규 파생변수:
1. _eff_egg_to_emb: 난자→배아 효율 (중요도 1위, 823)
2. _rate_emb_creation: 배아 생성 효율
3. _rate_emb_storage / _rate_emb_transfer: 배아 활용 비율
4. _rate_fertilization: 수정률
5. _rate_micro_storage / _rate_micro_transfer: 미세주입 효율
6. _hist_pregnancy_rate: 과거 임신율
7. _hist_birth_rate: 과거 출산 성공률
8. _ivf_specialty / _di_specialty: 시술 전문성
9. _clinic_loyalty: 클리닉 충성도

분위수별 성공률 차이:
  _rate_emb_transfer:  0.30 (매우 강함)
  _rate_micro_transfer: 0.23 (매우 강함)
  _rate_emb_creation:   0.16
  _eff_egg_to_emb:      0.15
"""
import numpy as np
import pandas as pd
from typing import Tuple

TARGET = "임신 성공 여부"
ID_COL = "ID"

COUNT_COLS = [
    "총 시술 횟수", "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수", "DI 시술 횟수",
    "총 임신 횟수", "IVF 임신 횟수", "DI 임신 횟수",
    "총 출산 횟수", "IVF 출산 횟수", "DI 출산 횟수",
]

AGE_COL = "시술 당시 나이"
AGE_ORDER = ["만18-34세", "만35-37세", "만38-39세",
             "만40-42세", "만43-44세", "만45-50세", "알 수 없음"]

DONOR_AGE_COLS = ["난자 기증자 나이", "정자 기증자 나이"]
DONOR_AGE_ORDER = ["만20세 이하", "만21-25세", "만26-30세",
                   "만31-35세", "만36-40세", "만41-45세", "알 수 없음"]

HIGH_MISSING_COLS = [
    "난자 해동 경과일", "PGS 시술 여부", "PGD 시술 여부",
    "착상 전 유전 검사 사용 여부", "임신 시도 또는 마지막 임신 경과 연수",
    "배아 해동 경과일",
]

ELAPSED_COLS = [
    "난자 채취 경과일", "난자 혼합 경과일",
    "배아 이식 경과일", "배아 해동 경과일", "난자 해동 경과일",
]

HIGH_CARD_COLS = ["특정 시술 유형", "배아 생성 주요 이유"]


def parse_count(v):
    if pd.isna(v): return np.nan
    s = str(v).strip()
    mapping = {"0회": 0, "1회": 1, "2회": 2, "3회": 3,
               "4회": 4, "5회": 5, "6회 이상": 6}
    return mapping.get(s, np.nan)


def encode_age(v, order):
    if pd.isna(v): return np.nan
    s = str(v).strip()
    if s == "알 수 없음": return np.nan
    try:
        return order.index(s)
    except ValueError:
        return np.nan


class Preprocessor:
    """v9: v3 베이스 + 13개 임상 비율 + 결측 패턴 + 카테고리 조합"""

    def __init__(self, smoothing: float = 30.0):
        self.smoothing = smoothing
        self.cat_maps_ = {}
        self.target_means_ = {}
        self.global_mean_ = None
        self.freq_maps_ = {}
        self.feature_names_ = None

    def _basic_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 결측 플래그
        for c in HIGH_MISSING_COLS + ELAPSED_COLS:
            if c in df.columns:
                df[f"_isna_{c}"] = df[c].isna().astype(np.int8)

        # 횟수 컬럼 → 정수
        for c in COUNT_COLS:
            if c in df.columns:
                df[c] = df[c].map(parse_count).astype("float32")

        # 나이 → ordinal
        if AGE_COL in df.columns:
            df[AGE_COL] = df[AGE_COL].map(lambda v: encode_age(v, AGE_ORDER)).astype("float32")
        for c in DONOR_AGE_COLS:
            if c in df.columns:
                df[c] = df[c].map(lambda v: encode_age(v, DONOR_AGE_ORDER)).astype("float32")

        return df

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """★ v9 핵심: 13개 임상 비율 + 추가 파생"""
        df = df.copy()

        # 안전한 숫자 변환 (이미 변환된 컬럼들)
        for c in ["미세주입에서 생성된 배아 수", "미세주입된 난자 수", "총 생성 배아 수",
                  "혼합된 난자 수", "저장된 배아 수", "이식된 배아 수",
                  "미세주입 후 저장된 배아 수", "미세주입 배아 이식 수",
                  "수집된 신선 난자 수"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce').astype('float32')

        # ★ 13개 임상 비율 ★
        # 1. 수정률 (가장 강한 신호)
        df["_rate_fertilization"] = df["미세주입에서 생성된 배아 수"] / (df["미세주입된 난자 수"] + 1e-3)
        # 2. 배아 생성 효율
        df["_rate_emb_creation"] = df["총 생성 배아 수"] / (df["혼합된 난자 수"] + 1e-3)
        # 3. 배아 저장 비율
        df["_rate_emb_storage"] = df["저장된 배아 수"] / (df["총 생성 배아 수"] + 1e-3)
        # 4. 배아 이식 비율 ⭐⭐⭐
        df["_rate_emb_transfer"] = df["이식된 배아 수"] / (df["총 생성 배아 수"] + 1e-3)
        # 5. 미세주입 저장 비율
        df["_rate_micro_storage"] = df["미세주입 후 저장된 배아 수"] / (df["미세주입에서 생성된 배아 수"] + 1e-3)
        # 6. 미세주입 이식 비율 ⭐⭐⭐
        df["_rate_micro_transfer"] = df["미세주입 배아 이식 수"] / (df["미세주입에서 생성된 배아 수"] + 1e-3)
        # 7. 난자→배아 효율 (중요도 1위)
        df["_eff_egg_to_emb"] = df["총 생성 배아 수"] / (df["수집된 신선 난자 수"] + 1e-3)

        # 과거 이력 비율
        if "총 시술 횟수" in df.columns and "총 임신 횟수" in df.columns:
            df["_hist_pregnancy_rate"] = df["총 임신 횟수"] / (df["총 시술 횟수"] + 1e-3)
        if "총 임신 횟수" in df.columns and "총 출산 횟수" in df.columns:
            df["_hist_birth_rate"] = df["총 출산 횟수"] / (df["총 임신 횟수"] + 1e-3)
        if "총 시술 횟수" in df.columns and "총 출산 횟수" in df.columns:
            df["_hist_birth_per_attempt"] = df["총 출산 횟수"] / (df["총 시술 횟수"] + 1e-3)

        # 시술 전문성
        if "IVF 시술 횟수" in df.columns and "총 시술 횟수" in df.columns:
            df["_ivf_specialty"] = df["IVF 시술 횟수"] / (df["총 시술 횟수"] + 1e-3)
        if "DI 시술 횟수" in df.columns and "총 시술 횟수" in df.columns:
            df["_di_specialty"] = df["DI 시술 횟수"] / (df["총 시술 횟수"] + 1e-3)
        if "클리닉 내 총 시술 횟수" in df.columns and "총 시술 횟수" in df.columns:
            df["_clinic_loyalty"] = df["클리닉 내 총 시술 횟수"] / (df["총 시술 횟수"] + 1e-3)

        # 기존 v3 비율들도 유지
        if "총 생성 배아 수" in df.columns and "이식된 배아 수" in df.columns:
            df["_ratio_이식_생성"] = df["이식된 배아 수"] / (df["총 생성 배아 수"] + 1)
        if "미세주입된 난자 수" in df.columns and "미세주입에서 생성된 배아 수" in df.columns:
            df["_ratio_ICSI_배아"] = df["미세주입에서 생성된 배아 수"] / (df["미세주입된 난자 수"] + 1)
        if "수집된 신선 난자 수" in df.columns and "혼합된 난자 수" in df.columns:
            df["_ratio_혼합_수집"] = df["혼합된 난자 수"] / (df["수집된 신선 난자 수"] + 1)
        if "총 생성 배아 수" in df.columns and "저장된 배아 수" in df.columns:
            df["_ratio_저장_생성"] = df["저장된 배아 수"] / (df["총 생성 배아 수"] + 1)

        # 시술 횟수 기반 (v3 호환)
        if "총 시술 횟수" in df.columns and "총 임신 횟수" in df.columns:
            df["_과거임신율"] = df["총 임신 횟수"] / (df["총 시술 횟수"] + 1)
        if "총 임신 횟수" in df.columns and "총 출산 횟수" in df.columns:
            df["_과거출산율"] = df["총 출산 횟수"] / (df["총 임신 횟수"] + 1)

        # 불임 원인 개수
        cause_cols = [c for c in df.columns if c.startswith("불임 원인 -")]
        if cause_cols:
            df["_불임원인_개수"] = df[cause_cols].sum(axis=1).astype("float32")

        # 경과일 통계
        elapsed_present = [c for c in ELAPSED_COLS if c in df.columns]
        if elapsed_present:
            df["_경과일_평균"] = df[elapsed_present].mean(axis=1)
            df["_경과일_max"] = df[elapsed_present].max(axis=1)

        # ★ 신규: 신선/동결 배아 사용 조합
        if "신선 배아 사용 여부" in df.columns and "동결 배아 사용 여부" in df.columns:
            f = pd.to_numeric(df["신선 배아 사용 여부"], errors='coerce').fillna(-1)
            d = pd.to_numeric(df["동결 배아 사용 여부"], errors='coerce').fillna(-1)
            df["_emb_combo"] = (f.astype(int) * 10 + d.astype(int)).astype('int32')

        # inf 정리
        df = df.replace([np.inf, -np.inf], np.nan)

        return df

    def fit(self, df: pd.DataFrame, y: pd.Series):
        df = self._basic_transform(df)
        df = self._add_features(df)
        self.global_mean_ = float(y.mean())

        # 카테고리 인코딩 학습
        nominal_cols = ["시술 시기 코드", "시술 유형", "배란 유도 유형",
                        "난자 출처", "정자 출처"]
        for c in nominal_cols:
            if c in df.columns:
                vals = df[c].astype("string").fillna("__NA__").unique().tolist()
                self.cat_maps_[c] = {v: i for i, v in enumerate(vals)}

        # Target encoding
        for c in HIGH_CARD_COLS:
            if c in df.columns:
                tmp = pd.DataFrame({"x": df[c].astype("string").fillna("__NA__"), "y": y.values})
                agg = tmp.groupby("x")["y"].agg(["mean", "count"])
                smooth = (agg["mean"] * agg["count"] + self.global_mean_ * self.smoothing) / \
                         (agg["count"] + self.smoothing)
                self.target_means_[c] = smooth.to_dict()
                self.freq_maps_[c] = agg["count"].to_dict()

        df_t = self._encode_categoricals(df)
        self.feature_names_ = [c for c in df_t.columns if c not in (ID_COL, TARGET)]
        return self

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c, mp in self.cat_maps_.items():
            if c in df.columns:
                df[c] = df[c].astype("string").fillna("__NA__").map(mp).fillna(-1).astype("int32")
        for c in HIGH_CARD_COLS:
            if c in df.columns and c in self.target_means_:
                key = df[c].astype("string").fillna("__NA__")
                df[f"{c}_te"] = key.map(self.target_means_[c]).fillna(self.global_mean_).astype("float32")
                df[f"{c}_freq"] = key.map(self.freq_maps_[c]).fillna(0).astype("float32")
                df = df.drop(columns=[c])
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._basic_transform(df)
        df = self._add_features(df)
        df = self._encode_categoricals(df)
        return df


def load_data(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(train_path), pd.read_csv(test_path)


def split_xy(train_df: pd.DataFrame):
    y = train_df[TARGET].astype(np.int8)
    X = train_df.drop(columns=[TARGET])
    return X, y
