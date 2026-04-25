"""
v3 전처리 모듈 (v1 베이스, 검증된 단순 버전)

v2에서 제거된 것:
- 멀티핫 인코딩 (ICSI, IVF, BLASTOCYST 등)
- 상호작용 피처 (_나이x이식배아, _나이x과거임신율)
- 그룹 통계 피처 (_grp_te)
- IVF/DI 분리 학습

v1에서 그대로 유지:
- 횟수 컬럼 ordinal encoding
- 나이대 ordinal encoding
- 결측 플래그 (_isna_*)
- 비율 피처 (_ratio_*)
- 과거 시술 통계 (_과거임신율, _과거출산율)
- 불임 원인 개수 (_불임원인_개수)
- 경과일 통계 (_경과일_평균)
- Smoothed Target Encoding (특정 시술 유형, 배아 생성 주요 이유)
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
    """v1 베이스 단순 Preprocessor."""

    def __init__(self, target_encoding: bool = True, smoothing: float = 20.0):
        self.target_encoding = target_encoding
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

        # 횟수 → 순서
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

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 비율
        if "총 생성 배아 수" in df.columns and "이식된 배아 수" in df.columns:
            df["_ratio_이식_생성"] = df["이식된 배아 수"] / (df["총 생성 배아 수"] + 1)
        if "미세주입된 난자 수" in df.columns and "미세주입에서 생성된 배아 수" in df.columns:
            df["_ratio_ICSI_배아"] = df["미세주입에서 생성된 배아 수"] / (df["미세주입된 난자 수"] + 1)
        if "수집된 신선 난자 수" in df.columns and "혼합된 난자 수" in df.columns:
            df["_ratio_혼합_수집"] = df["혼합된 난자 수"] / (df["수집된 신선 난자 수"] + 1)
        if "총 생성 배아 수" in df.columns and "저장된 배아 수" in df.columns:
            df["_ratio_저장_생성"] = df["저장된 배아 수"] / (df["총 생성 배아 수"] + 1)

        # 시술 경험
        if "총 시술 횟수" in df.columns and "총 임신 횟수" in df.columns:
            df["_과거임신율"] = df["총 임신 횟수"] / (df["총 시술 횟수"] + 1)
        if "총 임신 횟수" in df.columns and "총 출산 횟수" in df.columns:
            df["_과거출산율"] = df["총 출산 횟수"] / (df["총 임신 횟수"] + 1)

        # 불임 원인 개수
        cause_cols = [c for c in df.columns if c.startswith("불임 원인 -")]
        if cause_cols:
            df["_불임원인_개수"] = df[cause_cols].sum(axis=1).astype("float32")

        # 경과일
        elapsed_present = [c for c in ELAPSED_COLS if c in df.columns]
        if elapsed_present:
            df["_경과일_평균"] = df[elapsed_present].mean(axis=1)
            df["_경과일_max"] = df[elapsed_present].max(axis=1)

        return df

    def fit(self, df: pd.DataFrame, y: pd.Series):
        df = self._basic_transform(df)
        df = self._add_features(df)
        self.global_mean_ = float(y.mean())

        nominal_cols = ["시술 시기 코드", "시술 유형", "배란 유도 유형",
                        "난자 출처", "정자 출처"]
        for c in nominal_cols:
            if c in df.columns:
                vals = df[c].astype("string").fillna("__NA__").unique().tolist()
                self.cat_maps_[c] = {v: i for i, v in enumerate(vals)}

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
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def split_xy(train_df: pd.DataFrame):
    y = train_df[TARGET].astype(np.int8)
    X = train_df.drop(columns=[TARGET])
    return X, y
