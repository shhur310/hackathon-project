"""
v7 예측 + 앙상블 (5 모델: LGBM, XGB, CAT, RF, ET)

기존 predict.py 대비 변경:
- MODEL_NAMES에 RF, ET 추가
- 일부 모델만 학습됐어도 작동 가능 (gbdt만 학습 등)

사용법:
    python src/predict.py                        # 모든 학습된 모델 앙상블
    python src/predict.py --calibrate            # Isotonic calibration
    python src/predict.py --method weightopt
"""
import os, sys, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_data, split_xy, ID_COL

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SUBMISSION_DIR = os.path.join(PROJECT_ROOT, "submission")
os.makedirs(SUBMISSION_DIR, exist_ok=True)

SEED = 42
MODEL_NAMES = ["lgbm", "xgb", "cat", "rf", "et"]  # ★ 5 models


def load_saved_predictions():
    """학습된 모델만 로드 (없는 모델은 스킵)"""
    oof, te = {}, {}
    for name in MODEL_NAMES:
        oof_path = os.path.join(MODELS_DIR, f"oof_{name}.npy")
        te_path = os.path.join(MODELS_DIR, f"te_{name}.npy")
        if os.path.exists(oof_path) and os.path.exists(te_path):
            oof[name] = np.load(oof_path)
            te[name] = np.load(te_path)
            print(f"  loaded {name}: oof.shape={oof[name].shape}, te.shape={te[name].shape}")
        else:
            print(f"  [skip] {name} - not trained")
    return oof, te


def isotonic_calibrate(oof, te, y):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(oof, y)
    return iso.transform(oof), iso.transform(te)


def ensemble_mean(oofs, tes):
    return np.mean(list(oofs.values()), axis=0), np.mean(list(tes.values()), axis=0), {}


def ensemble_rankmean(oofs, tes):
    def to_rank(p): return pd.Series(p).rank(pct=True).values
    return (np.mean([to_rank(p) for p in oofs.values()], axis=0),
            np.mean([to_rank(p) for p in tes.values()], axis=0), {})


def ensemble_lr_stack(oofs, tes, y):
    eps = 1e-6
    def logit(p):
        p = np.clip(p, eps, 1 - eps)
        return np.log(p / (1 - p))
    names = list(oofs.keys())
    mX = np.column_stack([logit(oofs[n]) for n in names])
    mTe = np.column_stack([logit(tes[n]) for n in names])
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    meta.fit(mX, y)
    info = {f"coef_{n}": float(c) for n, c in zip(names, meta.coef_[0])}
    info["intercept"] = float(meta.intercept_[0])
    return meta.predict_proba(mX)[:, 1], meta.predict_proba(mTe)[:, 1], info


def ensemble_weightopt(oofs, tes, y):
    names = list(oofs.keys())
    oof_arr = np.column_stack([oofs[n] for n in names])
    te_arr = np.column_stack([tes[n] for n in names])
    def neg_auc(w):
        w = np.abs(w); w = w / w.sum()
        return -roc_auc_score(y, oof_arr @ w)
    res = minimize(neg_auc, x0=[1/len(names)]*len(names),
                   method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6))
    w = np.abs(res.x); w = w / w.sum()
    info = {f"weight_{n}": float(wi) for n, wi in zip(names, w)}
    return oof_arr @ w, te_arr @ w, info


ENSEMBLE_METHODS = {
    "mean": ensemble_mean, "rankmean": ensemble_rankmean,
    "lr_stack": ensemble_lr_stack, "weightopt": ensemble_weightopt,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="auto",
                        choices=["auto", "mean", "rankmean", "lr_stack", "weightopt"] + MODEL_NAMES)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()

    train_df, test_df = load_data(os.path.join(DATA_DIR, "train.csv"),
                                   os.path.join(DATA_DIR, "test.csv"))
    _, y = split_xy(train_df)
    test_ids = test_df[ID_COL].values

    print("=== Loading predictions ===")
    oofs, tes = load_saved_predictions()
    if not oofs:
        print("[ERROR] No models trained. Run train.py first.")
        sys.exit(1)
    print(f"\n총 {len(oofs)} models loaded: {list(oofs.keys())}")

    print("\n=== Individual model OOF AUC ===")
    for name in oofs:
        au = roc_auc_score(y, oofs[name])
        print(f"  {name.upper():<5}: {au:.5f}")

    if args.method in MODEL_NAMES:
        chosen = args.method
        if chosen not in tes:
            print(f"[ERROR] {chosen} not trained")
            sys.exit(1)
        pred = tes[chosen]
        if args.calibrate:
            _, pred = isotonic_calibrate(oofs[chosen], pred, y)
        save_submission(pred, test_ids, chosen.upper(), roc_auc_score(y, oofs[chosen]))
        return

    print("\n=== Ensemble methods ===")
    results = {}
    for ens_name, ens_func in ENSEMBLE_METHODS.items():
        if ens_name in ("lr_stack", "weightopt"):
            oof_e, te_e, info = ens_func(oofs, tes, y)
        else:
            oof_e, te_e, info = ens_func(oofs, tes)
        if args.calibrate:
            oof_e, te_e = isotonic_calibrate(oof_e, te_e, y)
        au = roc_auc_score(y, oof_e)
        results[ens_name] = (oof_e, te_e, au, info)
        info_str = " | " + ", ".join(f"{k}={v:.3f}" for k, v in info.items()) if info else ""
        cal_str = " [calibrated]" if args.calibrate else ""
        print(f"  {ens_name:<10}{cal_str}: OOF AUC = {au:.5f}{info_str}")

    suffix = "_cal" if args.calibrate else ""
    for ens_name, (_, te_e, au, _) in results.items():
        path = os.path.join(SUBMISSION_DIR, f"submission_{ens_name}{suffix}.csv")
        pd.DataFrame({"ID": test_ids, "probability": te_e}).to_csv(path, index=False)
    for name in MODEL_NAMES:
        if name in tes:
            te_n = tes[name]
            if args.calibrate:
                _, te_n = isotonic_calibrate(oofs[name], te_n, y)
            path = os.path.join(SUBMISSION_DIR, f"submission_{name}{suffix}.csv")
            pd.DataFrame({"ID": test_ids, "probability": te_n}).to_csv(path, index=False)

    if args.method == "auto":
        chosen = max(results.keys(), key=lambda k: results[k][2])
    else:
        chosen = args.method
    _, te_final, auc_final, info_final = results[chosen]
    save_submission(te_final, test_ids, chosen, auc_final, info_final)


def save_submission(pred, test_ids, method_name, auc, info=None):
    path = os.path.join(SUBMISSION_DIR, "submission.csv")
    sub = pd.DataFrame({"ID": test_ids, "probability": pred})
    sub.to_csv(path, index=False)
    print("\n" + "=" * 60)
    print(f"FINAL SUBMISSION: {method_name}")
    print("=" * 60)
    print(f"  OOF AUC:    {auc:.5f}")
    if info:
        for k, v in info.items():
            print(f"    {k}: {v:.4f}")
    print(f"  range:      [{pred.min():.4f}, {pred.max():.4f}]")
    print(f"  mean:       {pred.mean():.4f}")
    print(f"  saved to:   {path}")


if __name__ == "__main__":
    main()
