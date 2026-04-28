"""
v7: 5개 모델 앙상블 (GBDT + Bagging Trees)

핵심: LGBM/XGB/CAT만으로는 천장 도달 (모두 GBDT 계열)
→ RandomForest + ExtraTrees 추가로 진짜 다른 패턴 학습

검증 결과:
- 30k에서 RF, ET가 LGBM보다 단독 성능 우위 (+1%p)
- 상관계수 0.94 (앙상블 효과 가능)

사용법:
    python src/train.py --model all --n_splits 5 --seeds 42
    # all = lgbm,xgb,cat,rf,et
"""
import os, sys, time, json, argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_data, split_xy, Preprocessor, ID_COL, TARGET

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def _load_best_params(model_name: str) -> dict:
    p = os.path.join(MODELS_DIR, f"best_params_{model_name}.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def train_lgbm(X_tr, y_tr, X_va, y_va, seed=42, params_override=None):
    default = dict(
        objective="binary", metric="auc",
        learning_rate=0.05, num_leaves=127, max_depth=-1,
        min_child_samples=50, feature_fraction=0.85, bagging_fraction=0.85,
        bagging_freq=5, lambda_l1=0.1, lambda_l2=0.1,
        n_estimators=3000, verbose=-1, n_jobs=-1, seed=seed,
    )
    if params_override:
        default.update({k: v for k, v in params_override.items() if k != 'n_estimators'})
    model = lgb.LGBMClassifier(**default)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
              callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)])
    return model


def train_xgb(X_tr, y_tr, X_va, y_va, seed=42, params_override=None):
    default = dict(
        objective="binary:logistic", eval_metric="auc",
        learning_rate=0.05, max_depth=7, min_child_weight=5,
        subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.1, reg_lambda=0.1,
        n_estimators=3000, early_stopping_rounds=150,
        tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0,
    )
    if params_override:
        default.update({k: v for k, v in params_override.items() if k != 'n_estimators'})
    model = xgb.XGBClassifier(**default)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def train_cat(X_tr, y_tr, X_va, y_va, seed=42, params_override=None):
    default = dict(
        loss_function="Logloss", eval_metric="AUC",
        learning_rate=0.05, depth=8, l2_leaf_reg=3.0,
        iterations=3000, early_stopping_rounds=150,
        random_seed=seed, verbose=False, thread_count=-1,
        allow_writing_files=False,
    )
    if params_override:
        default.update({k: v for k, v in params_override.items() if k != 'iterations'})
    model = CatBoostClassifier(**default)
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
    return model


def train_rf(X_tr, y_tr, X_va, y_va, seed=42, params_override=None):
    """RandomForest - 검증에서 LGBM보다 좋게 나옴"""
    # NaN 처리: RF는 NaN 못 다룸
    X_tr = X_tr.fillna(-999)
    X_va = X_va.fillna(-999)
    
    model = RandomForestClassifier(
        n_estimators=500,           # 충분히 많이
        max_depth=18,               # 깊게 (RF는 깊을수록 좋음)
        min_samples_leaf=20,        # 작은 leaf 허용
        max_features='sqrt',        # 표준 RF 설정
        n_jobs=-1, random_state=seed,
        verbose=0
    )
    model.fit(X_tr, y_tr)
    return model


def train_et(X_tr, y_tr, X_va, y_va, seed=42, params_override=None):
    """ExtraTrees - 더 randomized"""
    X_tr = X_tr.fillna(-999)
    X_va = X_va.fillna(-999)
    
    model = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=18,
        min_samples_leaf=20,
        max_features='sqrt',
        n_jobs=-1, random_state=seed,
        verbose=0
    )
    model.fit(X_tr, y_tr)
    return model


TRAINERS = {"lgbm": train_lgbm, "xgb": train_xgb, "cat": train_cat,
            "rf": train_rf, "et": train_et}


def run_cv_one_seed(model_name, train_df, test_df, n_splits, seed, use_best_params):
    """단일 시드 K-fold OOF 학습."""
    X_full, y_full = split_xy(train_df)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(train_df), dtype=np.float32)
    te_pred = np.zeros(len(test_df), dtype=np.float32)
    train_func = TRAINERS[model_name]

    # GBDT만 best_params 적용 (RF/ET는 다름)
    best_params = None
    if use_best_params and model_name in ['lgbm', 'xgb', 'cat']:
        best_params = _load_best_params(model_name)
        if best_params:
            print(f"  [{model_name}/seed{seed}] using best_params: {list(best_params.keys())}", flush=True)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_full, y_full), 1):
        t0 = time.time()
        X_tr_raw = X_full.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_full.iloc[tr_idx].reset_index(drop=True)
        X_va_raw = X_full.iloc[va_idx].reset_index(drop=True)
        y_va = y_full.iloc[va_idx].reset_index(drop=True)

        # 폴드별 새 Preprocessor (target encoding 누수 차단)
        pre = Preprocessor()
        pre.fit(X_tr_raw, y_tr)
        cols = pre.feature_names_

        X_tr = pre.transform(X_tr_raw).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
        X_va = pre.transform(X_va_raw).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
        X_te = pre.transform(test_df).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)

        model = train_func(X_tr, y_tr, X_va, y_va, seed=seed, params_override=best_params)
        
        # RF/ET은 NaN 처리한 X로 예측
        if model_name in ['rf', 'et']:
            va_pred = model.predict_proba(X_va.fillna(-999))[:, 1]
            te_pred_fold = model.predict_proba(X_te.fillna(-999))[:, 1]
        else:
            va_pred = model.predict_proba(X_va)[:, 1]
            te_pred_fold = model.predict_proba(X_te)[:, 1]

        oof[va_idx] = va_pred
        te_pred += te_pred_fold / n_splits

        au = roc_auc_score(y_va, va_pred)
        print(f"  [{model_name}/seed{seed}] fold {fold}/{n_splits}: AUC={au:.5f} | {(time.time()-t0)/60:.1f}min", flush=True)

    return oof, te_pred


def run_full(model_name, train_df, test_df, n_splits, seeds, use_best_params):
    X_full, y_full = split_xy(train_df)
    oof_seeds = []
    te_seeds = []

    for seed in seeds:
        t0 = time.time()
        print(f"\n--- [{model_name}] seed {seed} ---", flush=True)
        oof, te = run_cv_one_seed(model_name, train_df, test_df, n_splits, seed, use_best_params)
        seed_auc = roc_auc_score(y_full, oof)
        print(f"  [{model_name}/seed{seed}] OOF AUC = {seed_auc:.5f} | {(time.time()-t0)/60:.1f}min", flush=True)
        oof_seeds.append(oof)
        te_seeds.append(te)

    oof_mean = np.mean(oof_seeds, axis=0)
    te_mean = np.mean(te_seeds, axis=0)
    auc_mean = roc_auc_score(y_full, oof_mean)

    np.save(os.path.join(MODELS_DIR, f"oof_{model_name}.npy"), oof_mean)
    np.save(os.path.join(MODELS_DIR, f"te_{model_name}.npy"), te_mean)
    np.save(os.path.join(MODELS_DIR, "test_ids.npy"),
            np.asarray(test_df[ID_COL].values, dtype=object), allow_pickle=True)

    print(f"\n[{model_name}] FINAL OOF AUC = {auc_mean:.5f} (seeds avg of {len(seeds)})", flush=True)
    return oof_mean, te_mean, auc_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all",
                        choices=["lgbm", "xgb", "cat", "rf", "et", "all", "gbdt", "bagging"])
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--use_best_params", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"=== v7 Config: seeds={seeds}, n_splits={args.n_splits}, "
          f"use_best_params={args.use_best_params} ===", flush=True)
    print("=== v7: 5-Model Ensemble (LGBM/XGB/CAT + RF + ET) ===", flush=True)

    train_df, test_df = load_data(os.path.join(DATA_DIR, "train.csv"),
                                   os.path.join(DATA_DIR, "test.csv"))
    print(f"Loaded: train={train_df.shape}, test={test_df.shape}", flush=True)

    if args.model == "all":
        models = ["lgbm", "xgb", "cat", "rf", "et"]
    elif args.model == "gbdt":
        models = ["lgbm", "xgb", "cat"]
    elif args.model == "bagging":
        models = ["rf", "et"]
    else:
        models = [args.model]

    results = {}
    t_total = time.time()

    for name in models:
        print(f"\n{'='*60}\n[{name.upper()}] Training\n{'='*60}", flush=True)
        _, _, auc = run_full(name, train_df, test_df, args.n_splits, seeds, args.use_best_params)
        results[name] = auc

    print(f"\n{'='*60}\nFINAL SUMMARY  (total {(time.time()-t_total)/60:.1f}min)")
    print(f"{'='*60}")
    for name, auc in results.items():
        print(f"  {name.upper():<6}: OOF AUC = {auc:.5f}")
    print(f"\nNext: python src/predict.py")


if __name__ == "__main__":
    main()
