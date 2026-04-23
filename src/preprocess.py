"""
데이터 전처리
"""

import numpy as np
import pandas as pd
from typing import Tuple

# ============================================================
# 1. 컬럼 정의
# ============================================================

TARGET = "임신 성공 여부"
ID_COL = "ID"

# 횟수형 카테고리 (순서형 인코딩 대상): '0회'~'6회 이상'
COUNT_COLS = [
    "총 시술 횟수", "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수", "DI 시술 횟수",
    "총 임신 횟수", "IVF 임신 횟수", "DI 임신 횟수",
    "총 출산 횟수", "IVF 출산 횟수", "DI 출산 횟수",
]

# 나이대 (순서형)
AGE_COL = "시술 당시 나이"
AGE_ORDER = ["만18-34세", "만35-37세", "만38-39세",
             "만40-42세", "만43-44세", "만45-50세", "알 수 없음"]

DONOR_AGE_COLS = ["난자 기증자 나이", "정자 기증자 나이"]
DONOR_AGE_ORDER = ["만20세 이하", "만21-25세", "만26-30세",
                   "만31-35세", "만36-40세", "만41-45세", "알 수 없음"]

# 99% 이상 결측 → "기록 여부" 자체가 신호
HIGH_MISSING_COLS = [
    "난자 해동 경과일", "PGS 시술 여부", "PGD 시술 여부",
    "착상 전 유전 검사 사용 여부", "임신 시도 또는 마지막 임신 경과 연수",
    "배아 해동 경과일",
]

# 경과일 컬럼 (20% 이상 결측, 결측 자체가 정보)
ELAPSED_COLS = [
    "난자 채취 경과일", "난자 혼합 경과일",
    "배아 이식 경과일", "배아 해동 경과일", "난자 해동 경과일",
]

# 자유 텍스트 카테고리 (순수 명목형, target encoding 또는 빈도 인코딩 대상)
HIGH_CARD_COLS = ["특정 시술 유형", "배아 생성 주요 이유"]

# ============================================================
# 2. 순서형 인코딩 헬퍼
# ============================================================

def parse_count(v):
    """'0회', '1회', ..., '6회 이상' → 0, 1, ..., 6"""
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    if s == "0회": return 0
    if s == "1회": return 1
    if s == "2회": return 2
    if s == "3회": return 3
    if s == "4회": return 4
    if s == "5회": return 5
    if s == "6회 이상": return 6
    return np.nan


def encode_age(v, order):
    """나이대를 순서로 매핑. '알 수 없음'은 NaN으로."""
    if pd.isna(v): return np.nan
    s = str(v).strip()
    if s == "알 수 없음": return np.nan
    try:
        return order.index(s)
    except ValueError:
        return np.nan

# ============================================================
# 3. 메인 전처리기 (train fit → test transform)
# ============================================================

class Preprocessor:
    def __init__(self, target_encoding: bool = True, smoothing: float = 20.0):
        self.target_encoding = target_encoding
        self.smoothing = smoothing
        self.cat_maps_ = {}        # 명목형 컬럼 → {value: code} 매핑
        self.target_means_ = {}    # 고카디널리티 컬럼의 타겟 평균
        self.global_mean_ = None
        self.freq_maps_ = {}       # 빈도 인코딩
        self.feature_names_ = None

    # -------- 공통 변환 (fit/transform 모두 호출) --------
    def _basic_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 결측 플래그 (정보가 살아있는 신호)
        for c in HIGH_MISSING_COLS + ELAPSED_COLS:
            if c in df.columns:
                df[f"_isna_{c}"] = df[c].isna().astype(np.int8)

        # 횟수형 → 숫자
        for c in COUNT_COLS:
            if c in df.columns:
                df[c] = df[c].map(parse_count).astype("float32")

        # 나이대 → 순서
        if AGE_COL in df.columns:
            df[AGE_COL] = df[AGE_COL].map(lambda v: encode_age(v, AGE_ORDER)).astype("float32")
        for c in DONOR_AGE_COLS:
            if c in df.columns:
                df[c] = df[c].map(lambda v: encode_age(v, DONOR_AGE_ORDER)).astype("float32")

        return df

    # -------- 파생 피처 --------
    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 시술 효율 관련 비율 (분모 0 방지: +1)
        if "총 생성 배아 수" in df.columns and "이식된 배아 수" in df.columns:
            df["_ratio_이식_생성"] = df["이식된 배아 수"] / (df["총 생성 배아 수"] + 1)
        if "미세주입된 난자 수" in df.columns and "미세주입에서 생성된 배아 수" in df.columns:
            df["_ratio_ICSI_배아"] = df["미세주입에서 생성된 배아 수"] / (df["미세주입된 난자 수"] + 1)
        if "수집된 신선 난자 수" in df.columns and "혼합된 난자 수" in df.columns:
            df["_ratio_혼합_수집"] = df["혼합된 난자 수"] / (df["수집된 신선 난자 수"] + 1)
        if "총 생성 배아 수" in df.columns and "저장된 배아 수" in df.columns:
            df["_ratio_저장_생성"] = df["저장된 배아 수"] / (df["총 생성 배아 수"] + 1)

        # 시술 경험 누적
        if "총 시술 횟수" in df.columns and "총 임신 횟수" in df.columns:
            df["_과거임신율"] = df["총 임신 횟수"] / (df["총 시술 횟수"] + 1)
        if "총 임신 횟수" in df.columns and "총 출산 횟수" in df.columns:
            df["_과거출산율"] = df["총 출산 횟수"] / (df["총 임신 횟수"] + 1)

        # 불임 원인 개수 (이 환자에게 표시된 원인 카운트)
        cause_cols = [c for c in df.columns if c.startswith("불임 원인 -")]
        if cause_cols:
            df["_불임원인_개수"] = df[cause_cols].sum(axis=1).astype("float32")

        # 경과일 합계/평균 (NaN 무시)
        elapsed_present = [c for c in ELAPSED_COLS if c in df.columns]
        if elapsed_present:
            df["_경과일_평균"] = df[elapsed_present].mean(axis=1)
            df["_경과일_max"] = df[elapsed_present].max(axis=1)

        return df

    # -------- fit (train 전용) --------
    def fit(self, df: pd.DataFrame, y: pd.Series):
        df = self._basic_transform(df)
        df = self._add_features(df)
        self.global_mean_ = float(y.mean())

        # 명목형 카테고리: label encoding (train 기준 사전 구축)
        nominal_cols = ["시술 시기 코드", "시술 유형", "배란 유도 유형",
                        "난자 출처", "정자 출처"]

        for c in nominal_cols:
            if c in df.columns:
                vals = df[c].astype("string").fillna("__NA__").unique().tolist()
                # 알 수 없음 카테고리도 코드로 부여
                self.cat_maps_[c] = {v: i for i, v in enumerate(vals)}

        # 고카디널리티: target encoding (smoothing) + frequency encoding
        for c in HIGH_CARD_COLS:
            if c in df.columns:
                tmp = pd.DataFrame({"x": df[c].astype("string").fillna("__NA__"), "y": y.values})
                agg = tmp.groupby("x")["y"].agg(["mean", "count"])
                # smoothed target encoding
                smooth = (agg["mean"] * agg["count"] + self.global_mean_ * self.smoothing) / \
                         (agg["count"] + self.smoothing)
                self.target_means_[c] = smooth.to_dict()
                self.freq_maps_[c] = agg["count"].to_dict()

        # 최종 피처 이름 저장 (transform에서 컬럼 정합성 확인)
        df_t = self._encode_categoricals(df)
        self.feature_names_ = [c for c in df_t.columns if c not in (ID_COL, TARGET)]
        return self

    # -------- 카테고리 인코딩 (train 매핑 적용) --------
    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 명목형: label encoding (train에 없던 값은 -1)
        for c, mp in self.cat_maps_.items():
            if c in df.columns:
                df[c] = df[c].astype("string").fillna("__NA__").map(mp).fillna(-1).astype("int32")

        # 고카디널리티: target encoding + frequency
        for c in HIGH_CARD_COLS:
            if c in df.columns and c in self.target_means_:
                key = df[c].astype("string").fillna("__NA__")
                df[f"{c}_te"] = key.map(self.target_means_[c]).fillna(self.global_mean_).astype("float32")
                df[f"{c}_freq"] = key.map(self.freq_maps_[c]).fillna(0).astype("float32")
                df = df.drop(columns=[c])

        return df

    # -------- transform (train/test 공통) --------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._basic_transform(df)
        df = self._add_features(df)
        df = self._encode_categoricals(df)
        # ID 컬럼은 분리하지 않고 유지 (호출 측에서 떼어냄)
        return df

# ============================================================
# 4. 데이터 로드 + 분리
# ============================================================

def load_data(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def split_xy(train_df: pd.DataFrame):
    y = train_df[TARGET].astype(np.int8)
    X = train_df.drop(columns=[TARGET])
    return X, y