"""RealMLP / TabM (pytabkit) on the local parquet files, following ps-s6-e11-realmlp-pytabkit.ipynb.

Usage:  python nn_models.py <realmlp|tabm> <fold 0-4>
Saves nn_cv/<model>_fold<k>.npz (val idx, val preds, test preds). The notebook loops over folds the same way.
"""
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder

warnings.filterwarnings("ignore")
ID, TARGET = "id", "is_fraud"
N_FOLDS, SEED = 5, 42
OUT = Path("nn_cv")
TABM_MAX_CAT = 64  # TabM: categoricals with more values than this are target-encoded instead of one-hot

RAW_NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
           "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score",
           "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
RAW_CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type",
           "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
           "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
COMBOS = [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]
DEC_COLS = ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]

PARAMS = {
    # RealMLP: hyper-parameters of the reference notebook (OOF 0.95031 on the competition data)
    "realmlp": dict(
        random_state=SEED, verbosity=1, val_metric_name="1-auc_ovr",
        n_ens=16, n_epochs=3, batch_size=288, use_early_stopping=False,
        lr=0.073, wd=0.038, sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15",
        first_layer_lr_factor=0.25, embedding_size=5, max_one_hot_cat_size=16,
        hidden_sizes=[512, 256, 128], act="silu", p_drop=0.05, p_drop_sched="pow5",
        plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=0.75,
        ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False,
        bias_init_mode="neg-uniform-dynamic-2",
        tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
    ),
    # TabM (TabM-D style, piecewise-linear num embeddings, k=32 ensemble heads)
    "tabm": dict(
        random_state=SEED, verbosity=1, val_metric_name="1-auc_ovr",
        arch_type="tabm", tabm_k=16, num_emb_type="pwl", d_embedding=16, num_emb_n_bins=48,
        n_blocks=2, d_block=512, dropout=0.1, lr=2e-3, weight_decay=3e-4,
        batch_size=1024, n_epochs=4, patience=2, allow_amp=True,
    ),
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    """Raw 24 competition columns from the parquet files + the reference feature engineering."""
    cols = RAW_NUM + RAW_CAT
    tr = pd.read_parquet("X_train_fe_v1_0.parquet", columns=[ID, TARGET] + cols)
    te = pd.read_parquet("X_test_fe_v1_0.parquet", columns=[ID] + cols)
    y = tr[TARGET].values.astype(int)
    X, Xt = tr[cols].copy(), te[cols].copy()
    for df in (X, Xt):
        for c in RAW_NUM:  # float32 in parquet -> restore the 2-decimal values of the csv
            df[c] = df[c].astype("float64").round(2)
    X, Xt, combo_names = feature_engineering(X, Xt)
    return X, y, Xt, tr[ID].values, te[ID].values, combo_names


def feature_engineering(X, Xt):
    maps = {}
    for df in (X, Xt):
        for c in DEC_COLS:  # decimal part of the amounts
            df[f"_{c}_decimal"] = (df[c] % 1).round(2).astype("float32")
    # numericals (floor) and decimals as categorical codes; unseen test values -> -1
    for c in RAW_NUM + [f"_{c}_decimal" for c in DEC_COLS]:
        name = f"{c}_cat_" if c in RAW_NUM else f"{c[1:]}_cat_"
        vals_tr = np.floor(X[c]) if c in RAW_NUM else X[c]
        vals_te = np.floor(Xt[c]) if c in RAW_NUM else Xt[c]
        codes, uniques = pd.factorize(vals_tr)
        X[name] = codes
        Xt[name] = pd.Index(uniques).get_indexer(vals_te)
    # quantile bins
    for c, n_bins in [("merchant_risk_score", 7), ("hours_since_last_txn", 500), ("hours_since_last_txn", 1000)]:
        name = f"{c}_{n_bins}_quantile_bin_"
        kb = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile", subsample=None)
        X[name] = kb.fit_transform(X[[c]]).ravel().astype("int32")
        Xt[name] = kb.transform(Xt[[c]]).ravel().astype("int32")
    # interaction categories
    combo_names = []
    for cols in COMBOS:
        name = "_".join(cols) + "_"
        combo_names.append(name)
        s_tr = X[cols[0]].astype(str)
        s_te = Xt[cols[0]].astype(str)
        for c in cols[1:]:
            s_tr = s_tr + "_" + X[c].astype(str)
            s_te = s_te + "_" + Xt[c].astype(str)
        codes, uniques = pd.factorize(s_tr)
        X[name] = codes
        Xt[name] = pd.Index(uniques).get_indexer(s_te)
    cat_cols = RAW_CAT + [c for c in X.columns if c.endswith("_")]
    for c in cat_cols:  # same category set in train/test (unseen = -1)
        cats = np.union1d(X[c].unique(), Xt[c].unique())
        X[c] = pd.Categorical(X[c], categories=cats)
        Xt[c] = pd.Categorical(Xt[c], categories=cats)
    return X, Xt, combo_names


def folds(y):
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def run_fold(model_name, k, data=None, params=None):
    from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier
    OUT.mkdir(exist_ok=True)
    X, y, Xt, _, _, combo_names = data or load_data()
    tr_idx, va_idx = folds(y)[k]
    X_tr, X_va, X_te = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy(), Xt.copy()
    # in-fold target encoding (as in the reference notebook)
    te_cols = combo_names + ["hours_since_last_txn"]
    high_card = []
    if model_name == "tabm":
        # TabM one-hot encodes every categorical (x k ensemble members) -> high-cardinality ones overflow VRAM;
        # give TabM their in-fold target encoding instead and drop the raw codes
        high_card = [c for c in X.columns if str(X[c].dtype) == "category"
                     and len(X[c].cat.categories) > TABM_MAX_CAT and c not in te_cols]
        te_cols = te_cols + high_card
    enc = TargetEncoder(cv=N_FOLDS, smooth="auto", shuffle=True, random_state=SEED)
    names = [f"_{c}TE" for c in te_cols]
    X_tr[names] = enc.fit_transform(X_tr[te_cols], y[tr_idx])
    X_va[names] = enc.transform(X_va[te_cols])
    X_te[names] = enc.transform(X_te[te_cols])
    if high_card:
        X_tr, X_va, X_te = (d.drop(columns=high_card) for d in (X_tr, X_va, X_te))

    seed_everything(SEED + k)
    cls = RealMLP_TD_Classifier if model_name == "realmlp" else TabM_D_Classifier
    model = cls(**(params or PARAMS[model_name]))
    t0 = time.time()
    model.fit(X_tr, y[tr_idx], X_va, y[va_idx])
    pv = model.predict_proba(X_va)[:, 1]
    pt = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y[va_idx], pv)
    np.savez(OUT / f"{model_name}_fold{k}.npz", idx=va_idx, val=pv, test=pt, auc=auc)
    print(f"{model_name} fold {k}: AUC={auc:.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    del model
    torch.cuda.empty_cache()
    return auc


if __name__ == "__main__":
    run_fold(sys.argv[1], int(sys.argv[2]))
