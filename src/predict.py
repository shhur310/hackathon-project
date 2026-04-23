"""
예측 
- 학습 완료된 모델(models/*.pkl) 또는 저장된 OOF/test 예측(models/*.npy)을 로드
- 4가지 앙상블 방법 비교 (Mean / RankMean / LR-Stack / WeightOpt)
- OOF AUC가 가장 높은 방법을 자동 선택하여 submission/submission.csv 생성
"""
import os, sys, pickle, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_data, split_xy, ID_COL

# ============================================================
# 경로 설정
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SUBMISSION_DIR = os.path.join(PROJECT_ROOT, "submission")
os.makedirs(SUBMISSION_DIR, exist_ok=True)

SEED = 42
MODEL_NAMES = ["lgbm", "xgb", "cat"]

# ============================================================
# 예측 로드 
# ============================================================

def load_saved_predictions():
    """train.py가 저장한 npy 파일들을 로드. 없으면 None 반환."""
    oof, te = {}, {}
    for name in MODEL_NAMES:
        oof_path = os.path.join(MODELS_DIR, f"oof_{name}.npy")
        te_path = os.path.join(MODELS_DIR, f"te_{name}.npy")
        if not (os.path.exists(oof_path) and os.path.exists(te_path)):
            print(f"  [warn] missing {name} predictions")
            return None, None, None
        oof[name] = np.load(oof_path)
        te[name] = np.load(te_path)
        print(f"  loaded {name}: oof.shape={oof[name].shape}, te.shape={te[name].shape}")

    ids_path = os.path.join(MODELS_DIR, "test_ids.npy")
    test_ids = np.load(ids_path, allow_pickle=True) if os.path.exists(ids_path) else None
    return oof, te, test_ids

def refit_test_predictions(test_df):
    te = {}
    for name in MODEL_NAMES:
        # 폴드별 모델 파일 검색
        fold_files = sorted([f for f in os.listdir(MODELS_DIR)
                             if f.startswith(f"{name}_fold") and f.endswith(".pkl")])
        if not fold_files:
            print(f"  [warn] no pkl files for {name}, skipping")
            continue

        preds = []
        for ff in fold_files:
            with open(os.path.join(MODELS_DIR, ff), "rb") as f:
                bundle = pickle.load(f)
            model = bundle["model"]
            pre = bundle["preprocessor"]
            cols = pre.feature_names_
            X_te = pre.transform(test_df).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
            preds.append(model.predict_proba(X_te)[:, 1])
            print(f"  [{name}] {ff} predicted")
        te[name] = np.mean(preds, axis=0)

    oof = {}
    for name in MODEL_NAMES:
        oof_path = os.path.join(MODELS_DIR, f"oof_{name}.npy")
        if os.path.exists(oof_path):
            oof[name] = np.load(oof_path)
    return oof, te

# ============================================================
# 앙상블 방법 4종
# ============================================================

def ensemble_mean(oofs, tes):
    """단순 산술 평균"""
    oof_e = np.mean(list(oofs.values()), axis=0)
    te_e = np.mean(list(tes.values()), axis=0)
    return oof_e, te_e, {}

def ensemble_rankmean(oofs, tes):
    """순위 평균 - 모델 간 확률 스케일이 다를 때 강건"""
    def to_rank(p):
        return pd.Series(p).rank(pct=True).values
    oof_e = np.mean([to_rank(p) for p in oofs.values()], axis=0)
    te_e = np.mean([to_rank(p) for p in tes.values()], axis=0)
    return oof_e, te_e, {}

def ensemble_lr_stack(oofs, tes, y):
    """Logistic Regression 스태킹 (logit 변환 후 LR)"""
    eps = 1e-6
    def logit(p):
        p = np.clip(p, eps, 1 - eps)
        return np.log(p / (1 - p))

    names = list(oofs.keys())
    mX = np.column_stack([logit(oofs[n]) for n in names])
    mTe = np.column_stack([logit(tes[n]) for n in names])
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    meta.fit(mX, y)
    oof_e = meta.predict_proba(mX)[:, 1]
    te_e = meta.predict_proba(mTe)[:, 1]

    info = {f"coef_{n}": float(c) for n, c in zip(names, meta.coef_[0])}
    info["intercept"] = float(meta.intercept_[0])
    return oof_e, te_e, info


def ensemble_weightopt(oofs, tes, y):
    """OOF AUC를 직접 최적화하는 비음의 가중치 (Nelder-Mead)"""
    names = list(oofs.keys())
    oof_arr = np.column_stack([oofs[n] for n in names])
    te_arr = np.column_stack([tes[n] for n in names])

    def neg_auc(w):
        w = np.abs(w)
        w = w / w.sum()
        return -roc_auc_score(y, oof_arr @ w)

    res = minimize(neg_auc, x0=[1 / len(names)] * len(names),
                   method="Nelder-Mead",
                   options=dict(xatol=1e-4, fatol=1e-6))
    w = np.abs(res.x); w = w / w.sum()
    oof_e = oof_arr @ w
    te_e = te_arr @ w
    info = {f"weight_{n}": float(wi) for n, wi in zip(names, w)}
    return oof_e, te_e, info


ENSEMBLE_METHODS = {
    "mean": ensemble_mean,
    "rankmean": ensemble_rankmean,
    "lr_stack": ensemble_lr_stack,
    "weightopt": ensemble_weightopt,
}

# ============================================================
# 메인
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="앙상블 후 최종 submission 생성")
    parser.add_argument("--method", type=str, default="auto",
                        choices=["auto", "mean", "rankmean", "lr_stack", "weightopt",
                                 "lgbm", "xgb", "cat"],
                        help="앙상블 방법 (auto는 OOF AUC가 가장 높은 것을 자동 선택)")
    parser.add_argument("--refit", action="store_true",
                        help="pkl에서 모델을 로드해 test 예측을 다시 계산")
    args = parser.parse_args()

    # 데이터 로드
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    train_df, test_df = load_data(train_path, test_path)
    _, y = split_xy(train_df)
    test_ids = test_df[ID_COL].values
    print(f"Loaded data: train={train_df.shape}, test={test_df.shape}")

    # 예측 확보
    print("\n=== Loading model predictions ===")
    if args.refit:
        oofs, tes = refit_test_predictions(test_df)
    else:
        oofs, tes, saved_ids = load_saved_predictions()
        if oofs is None:
            print("\n[ERROR] No saved predictions found. Run `python src/train.py` first,")
            print("        or use --refit to re-predict from saved .pkl models.")
            sys.exit(1)
        if saved_ids is not None and not np.array_equal(saved_ids, test_ids):
            print("[warn] saved test_ids differ from current test.csv order. Using current order.")

    if not oofs or not tes:
        print("[ERROR] no models available for ensembling.")
        sys.exit(1)

    # 단일 모델별 OOF AUC
    print("\n=== Individual model OOF AUC ===")
    single_aucs = {}
    for name in oofs:
        au = roc_auc_score(y, oofs[name])
        single_aucs[name] = au
        print(f"  {name.upper():<5}: {au:.5f}")

    # 단일 모델 선택 옵션
    if args.method in MODEL_NAMES:
        chosen_name = args.method.upper()
        chosen_pred = tes[args.method]
        chosen_auc = single_aucs[args.method]
        save_submission(chosen_pred, test_ids, chosen_name, chosen_auc)
        return

    # 앙상블 모두 계산
    print("\n=== Ensemble methods ===")
    results = {}  # name -> (oof_pred, te_pred, auc, info)
    for ens_name, ens_func in ENSEMBLE_METHODS.items():
        if ens_name in ("lr_stack", "weightopt"):
            oof_e, te_e, info = ens_func(oofs, tes, y)
        else:
            oof_e, te_e, info = ens_func(oofs, tes)
        au = roc_auc_score(y, oof_e)
        results[ens_name] = (oof_e, te_e, au, info)
        info_str = " | " + ", ".join(f"{k}={v:.3f}" for k, v in info.items()) if info else ""
        print(f"  {ens_name:<10}: OOF AUC = {au:.5f}{info_str}")

    # 모든 후보 submission 저장
    for ens_name, (_, te_e, au, _) in results.items():
        path = os.path.join(SUBMISSION_DIR, f"submission_{ens_name}.csv")
        pd.DataFrame({"ID": test_ids, "probability": te_e}).to_csv(path, index=False)

    # 단일 모델 submission도 함께 저장 
    for name in MODEL_NAMES:
        if name in tes:
            path = os.path.join(SUBMISSION_DIR, f"submission_{name}.csv")
            pd.DataFrame({"ID": test_ids, "probability": tes[name]}).to_csv(path, index=False)

    # 최종 선택
    if args.method == "auto":
        chosen = max(results.keys(), key=lambda k: results[k][2])
    else:
        chosen = args.method
    _, te_final, auc_final, info_final = results[chosen]
    save_submission(te_final, test_ids, chosen, auc_final, info_final)


def save_submission(pred, test_ids, method_name, auc, info=None):
    """submission/submission.csv로 저장 + 로그 출력"""
    path = os.path.join(SUBMISSION_DIR, "submission.csv")
    sub = pd.DataFrame({"ID": test_ids, "probability": pred})
    sub.to_csv(path, index=False)

    print("\n" + "=" * 60)
    print(f"FINAL SUBMISSION")
    print("=" * 60)
    print(f"  method:     {method_name}")
    print(f"  OOF AUC:    {auc:.5f}")
    if info:
        for k, v in info.items():
            print(f"    {k}: {v:.4f}")
    print(f"  shape:      {sub.shape}")
    print(f"  prob range: [{pred.min():.4f}, {pred.max():.4f}]")
    print(f"  prob mean:  {pred.mean():.4f}")
    print(f"  any NaN:    {sub['probability'].isna().any()}")
    print(f"  saved to:   {path}")

if __name__ == "__main__":
    main()