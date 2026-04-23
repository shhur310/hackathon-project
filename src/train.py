"""
모델 학습 
- 단일 모델 (LGBM / XGB / CAT) 또는 모든 모델을 K-fold OOF로 학습
- 폴드별 모델을 models/ 디렉토리에 pickle로 저장
- OOF 예측과 test 예측을 npy로 저장 (predict.py에서 앙상블 시 사용)
"""
import os, sys, time, pickle, argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

# src/preprocess.py 임포트
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_data, split_xy, Preprocessor, ID_COL, TARGET

# ============================================================
# 경로 설정 
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

SEED = 42

# ============================================================
# 모델별 학습 함수
# ============================================================

def train_lgbm(X_tr, y_tr, X_va, y_va):
    model = lgb.LGBMClassifier(
        objective="binary", metric="auc",
        learning_rate=0.05, num_leaves=127, max_depth=-1,
        min_child_samples=50, feature_fraction=0.85, bagging_fraction=0.85,
        bagging_freq=5, lambda_l1=0.1, lambda_l2=0.1,
        n_estimators=2000, verbose=-1, n_jobs=-1, seed=SEED,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def train_xgb(X_tr, y_tr, X_va, y_va):
    model = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc",
        learning_rate=0.05, max_depth=7, min_child_weight=5,
        subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.1, reg_lambda=0.1,
        n_estimators=2000, early_stopping_rounds=100,
        tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def train_cat(X_tr, y_tr, X_va, y_va):
    model = CatBoostClassifier(
        loss_function="Logloss", eval_metric="AUC",
        learning_rate=0.05, depth=8, l2_leaf_reg=3.0,
        iterations=2000, early_stopping_rounds=100,
        random_seed=SEED, verbose=False, thread_count=-1,
        allow_writing_files=False,
    )
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
    return model


TRAINERS = {"lgbm": train_lgbm, "xgb": train_xgb, "cat": train_cat}


# ============================================================
# K-fold OOF 학습 루프 
# ============================================================

def run_cv(model_name, train_df, test_df, n_splits=5, sample_frac=1.0):
    """
    K-fold StratifiedKFold OOF 학습.

    매 폴드마다:
      1) 새 Preprocessor를 train fold에만 fit (target encoding 누수 방지)
      2) train/val/test 모두 같은 Preprocessor로 transform
      3) 모델 학습 → val AUC 계산 → models/에 pickle 저장
      4) test 예측을 누적 평균

    반환:
      oof: shape (len_train,) — 각 행의 OOF 예측 확률
      te_pred: shape (len_test,) — 폴드 평균 test 예측
      auc: 전체 OOF AUC
    """
    
    if sample_frac < 1.0:
        rng = np.random.RandomState(SEED)
        idx = []
        for cls, g in train_df.groupby(TARGET).groups.items():
            arr = np.array(g)
            keep = rng.choice(arr, size=int(len(arr) * sample_frac), replace=False)
            idx.extend(keep.tolist())
        train_df = train_df.loc[sorted(idx)].reset_index(drop=True)
        print(f"[{model_name}] sub-sampled to {len(train_df)} rows", flush=True)

    X_full, y_full = split_xy(train_df)
    test_ids = test_df[ID_COL].values

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(train_df), dtype=np.float32)
    te_pred = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []
    train_func = TRAINERS[model_name]

    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_full, y_full), 1):
        X_tr_raw = X_full.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_full.iloc[tr_idx].reset_index(drop=True)
        X_va_raw = X_full.iloc[va_idx].reset_index(drop=True)
        y_va = y_full.iloc[va_idx].reset_index(drop=True)

        # ★ 폴드별 Preprocessor 새로 fit (data leakage 차단)
        pre = Preprocessor()
        pre.fit(X_tr_raw, y_tr)
        cols = pre.feature_names_

        X_tr = pre.transform(X_tr_raw).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
        X_va = pre.transform(X_va_raw).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
        X_te = pre.transform(test_df).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)

        # 모델 학습
        model = train_func(X_tr, y_tr, X_va, y_va)

        # 예측
        va_pred = model.predict_proba(X_va)[:, 1]
        te_pred_fold = model.predict_proba(X_te)[:, 1]
        oof[va_idx] = va_pred
        te_pred += te_pred_fold / n_splits

        au = roc_auc_score(y_va, va_pred)
        fold_aucs.append(au)
        elapsed = (time.time() - t0) / 60
        print(f"[{model_name}] fold {fold}/{n_splits}: AUC={au:.5f} | {elapsed:.1f}min", flush=True)

        # ★ 모델과 Preprocessor를 함께 저장 (predict 시 동일 변환 필요)
        with open(os.path.join(MODELS_DIR, f"{model_name}_fold{fold}.pkl"), "wb") as f:
            pickle.dump({"model": model, "preprocessor": pre, "fold": fold}, f)

        # ★ 매 폴드마다 OOF/test 예측 중간 저장 (장시간 학습 대비)
        np.save(os.path.join(MODELS_DIR, f"oof_{model_name}.npy"), oof)
        np.save(os.path.join(MODELS_DIR, f"te_{model_name}.npy"), te_pred * (n_splits / fold))

    # 최종 저장 (정확한 폴드 평균)
    np.save(os.path.join(MODELS_DIR, f"oof_{model_name}.npy"), oof)
    np.save(os.path.join(MODELS_DIR, f"te_{model_name}.npy"), te_pred)
    # test_ids는 문자열 배열이므로 allow_pickle 호환되게 저장
    np.save(os.path.join(MODELS_DIR, "test_ids.npy"),
            np.asarray(test_ids, dtype=object), allow_pickle=True)

    auc_overall = roc_auc_score(y_full, oof)
    print(f"[{model_name}] DONE | OOF AUC = {auc_overall:.5f} | "
          f"mean fold AUC = {np.mean(fold_aucs):.5f} | total {(time.time()-t0)/60:.1f}min",
          flush=True)
    return oof, te_pred, auc_overall

# ============================================================
# 엔트리 포인트
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="난임 임신 성공 예측 - 모델 학습")
    parser.add_argument("--model", type=str, default="all",
                        choices=["lgbm", "xgb", "cat", "all"],
                        help="학습할 모델 (lgbm/xgb/cat/all)")
    parser.add_argument("--n_splits", type=int, default=5,
                        help="StratifiedKFold 분할 수")
    parser.add_argument("--sample_frac", type=float, default=1.0,
                        help="빠른 실험용 서브샘플링 비율 (0.0~1.0)")
    args = parser.parse_args()

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    print(f"Loading data from {DATA_DIR} ...", flush=True)
    train_df, test_df = load_data(train_path, test_path)
    print(f"  train={train_df.shape}, test={test_df.shape}", flush=True)

    models_to_train = ["lgbm", "xgb", "cat"] if args.model == "all" else [args.model]

    results = {}
    for name in models_to_train:
        print(f"\n{'='*60}\n[{name.upper()}] Starting K-fold training\n{'='*60}", flush=True)
        _, _, auc = run_cv(name, train_df, test_df,
                           n_splits=args.n_splits, sample_frac=args.sample_frac)
        results[name] = auc

    print("\n" + "=" * 60)
    print("Training complete. Summary:")
    for name, auc in results.items():
        print(f"  {name.upper():<6}: OOF AUC = {auc:.5f}")
    print(f"\nModels saved to: {MODELS_DIR}")
    print("Next step: run `python src/predict.py` to create the submission file.")

if __name__ == "__main__":
    main()