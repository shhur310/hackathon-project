"""
v3 tune.py - LGBM/XGB/CAT Optuna 하이퍼파라미터 튜닝

사용법:
    # 모두 튜닝 (기본 30 trials)
    python src/tune.py --model all --n_trials 30

    # LGBM만
    python src/tune.py --model lgbm --n_trials 30

    # 더 많은 trials + 풀 데이터
    python src/tune.py --model all --n_trials 50 --sample_frac 1.0

결과:
    models/best_params_lgbm.json
    models/best_params_xgb.json
    models/best_params_cat.json
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_data, split_xy, Preprocessor, ID_COL

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

SEED = 42
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective_lgbm(trial, X_tr, y_tr, X_va, y_va):
    """LightGBM Optuna objective"""
    params = {
        "objective": "binary",
        "metric": "auc",
        "verbose": -1,
        "n_jobs": -1,
        "seed": SEED,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 255),
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.7, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.7, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 5.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 5.0, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 0.5),
        "n_estimators": 2000,
    }
    m = lgb.LGBMClassifier(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
    return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])


def objective_xgb(trial, X_tr, y_tr, X_va, y_va):
    """XGBoost Optuna objective"""
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": SEED,
        "verbosity": 0,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.7, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 3.0),
        "n_estimators": 2000,
        "early_stopping_rounds": 80,
    }
    m = xgb.XGBClassifier(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])


def objective_cat(trial, X_tr, y_tr, X_va, y_va):
    """CatBoost Optuna objective"""
    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": SEED,
        "verbose": False,
        "thread_count": -1,
        "allow_writing_files": False,
        "iterations": 2000,
        "early_stopping_rounds": 80,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
        "random_strength": trial.suggest_float("random_strength", 0.5, 5.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 3.0),
        "border_count": trial.suggest_int("border_count", 64, 255),
    }
    m = CatBoostClassifier(**params)
    m.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
    return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])


OBJECTIVES = {"lgbm": objective_lgbm, "xgb": objective_xgb, "cat": objective_cat}


def tune_model(model_name, train_df, n_trials, sample_frac):
    """단일 fold로 빠르게 튜닝"""
    X_full, y_full = split_xy(train_df)

    if sample_frac < 1.0:
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(X_full), int(len(X_full) * sample_frac), replace=False)
        X_full = X_full.iloc[idx].reset_index(drop=True)
        y_full = y_full.iloc[idx].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(skf.split(X_full, y_full))

    X_tr_raw = X_full.iloc[tr_idx].reset_index(drop=True)
    y_tr = y_full.iloc[tr_idx].reset_index(drop=True)
    X_va_raw = X_full.iloc[va_idx].reset_index(drop=True)
    y_va = y_full.iloc[va_idx].reset_index(drop=True)

    pre = Preprocessor()
    pre.fit(X_tr_raw, y_tr)
    cols = pre.feature_names_
    X_tr = pre.transform(X_tr_raw).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
    X_va = pre.transform(X_va_raw).drop(columns=[ID_COL]).reindex(columns=cols, fill_value=0)
    print(f"  [{model_name}] preprocessed: train={X_tr.shape}, val={X_va.shape}", flush=True)

    obj_func = OBJECTIVES[model_name]
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED)
    )

    t0 = time.time()
    def _wrapped(trial):
        return obj_func(trial, X_tr, y_tr, X_va, y_va)

    def _callback(study, trial):
        elapsed = (time.time() - t0) / 60
        print(f"  [{model_name}] trial {trial.number+1}/{n_trials}: "
              f"AUC={trial.value:.5f} | best={study.best_value:.5f} | "
              f"{elapsed:.1f}min", flush=True)
        # Save checkpoint every 10 trials
        if (trial.number + 1) % 10 == 0:
            out_path = os.path.join(MODELS_DIR, f"best_params_{model_name}.json")
            with open(out_path, "w") as f:
                json.dump(study.best_params, f, indent=2)

    study.optimize(_wrapped, n_trials=n_trials, show_progress_bar=False,
                   callbacks=[_callback])

    print(f"\n[{model_name}] BEST AUC = {study.best_value:.5f}")
    print(f"[{model_name}] BEST PARAMS:")
    for k, v in study.best_params.items():
        print(f"    {k}: {v}")

    out_path = os.path.join(MODELS_DIR, f"best_params_{model_name}.json")
    with open(out_path, "w") as f:
        json.dump(study.best_params, f, indent=2)
    print(f"[{model_name}] saved -> {out_path}")
    return study.best_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all",
                        choices=["lgbm", "xgb", "cat", "all"])
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--sample_frac", type=float, default=0.5,
                        help="Sample fraction for tuning")
    args = parser.parse_args()

    train_df, _ = load_data(os.path.join(DATA_DIR, "train.csv"),
                            os.path.join(DATA_DIR, "test.csv"))
    print(f"Loaded train: {train_df.shape}", flush=True)

    if args.model == "all":
        models = ["lgbm", "xgb", "cat"]
    else:
        models = [args.model]

    for name in models:
        print(f"\n{'='*60}\n[{name.upper()}] Optuna tuning ({args.n_trials} trials, sample={args.sample_frac})\n{'='*60}", flush=True)
        tune_model(name, train_df, args.n_trials, args.sample_frac)

    print("\n=== Done. Now run training:")
    print("  python src/train.py --model all --n_splits 5 --use_best_params --seeds 42")


if __name__ == "__main__":
    main()
