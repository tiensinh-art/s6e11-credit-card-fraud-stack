"""Digit-key target encoding + GLM + GLM boost (recipe of the strongest public S6E11 write-ups).

Keys (integer codes over train+test): exact value of every raw column, integer/decimal/digit keys of the 6 float
columns, and the 45 pairs of the 10 most predictive low-cardinality columns. Each key is target-encoded inside the
fold (sklearn TargetEncoder, cross-fitted on training rows) with two smoothing strengths.
  glm_te    : logistic regression on the encodings (as logits, standardised)
  glm_boost : LightGBM with 4 leaves started from the GLM logit (init_score)

Usage: python digit_te_models.py <fold> [<fold> ...]   (same split as nn_models.py; saves nn_cv/glm_te_fold<k>.npz,
nn_cv/glm_boost_fold<k>.npz)
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, TargetEncoder

import nn_models as nm

warnings.filterwarnings("ignore")
DIGIT_COLS = ["merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd",
              "distance_from_home_km", "account_balance_usd"]
TE_TOP = ["cvv_retry_count", "ip_country_mismatch", "is_foreign_transaction", "is_new_merchant",
          "billing_shipping_mismatch", "auth_method", "used_vpn", "is_ai_generated_scam_attempt",
          "merchant_category", "txn_count_last_24h"]
import os
SMOOTHS = [float(v) for v in os.environ.get("TE_SMOOTHS", "10,100").split(",")]
TAG = os.environ.get("MODEL_TAG", "")
LEAVES = int(os.environ.get("GB_LEAVES", "4"))
KEYS_FILE = Path("nn_cv/digit_keys.parquet")


def value_str(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s if s else "0"


def build_keys():
    cols = nm.RAW_NUM + nm.RAW_CAT
    tr = pd.read_parquet("X_train_fe_v1_0.parquet", columns=cols)
    te = pd.read_parquet("X_test_fe_v1_0.parquet", columns=cols)
    A = pd.concat([tr, te], ignore_index=True)
    for c in nm.RAW_NUM:
        A[c] = A[c].astype("float64").round(2)
    K = {}
    for c in cols:
        K[f"k_{c}"] = A[c]
    for c in DIGIT_COLS:
        x = A[c].values
        s = pd.Series([value_str(v) for v in x])
        digits = s.str.replace(".", "", regex=False).str.lstrip("0")
        K[f"k_{c}_round"] = np.round(x)
        K[f"k_{c}_r10"] = np.round(x / 10)
        K[f"k_{c}_floor"] = np.floor(x)
        K[f"k_{c}_ten"] = np.floor(x / 10)
        K[f"k_{c}_dec1"] = np.floor(x * 10 + 1e-6)
        K[f"k_{c}_end"] = np.rint(x * 100) % 100
        K[f"k_{c}_lead1"] = digits.str[:1].values
        K[f"k_{c}_lead2"] = digits.str[:2].values
        K[f"k_{c}_lead3"] = digits.str[:3].values
        K[f"k_{c}_len"] = s.str.len().values
    for a, b in itertools.combinations(TE_TOP, 2):
        K[f"p_{a}__{b}"] = A[a].astype(str) + "_" + A[b].astype(str)
    out = pd.DataFrame({k: pd.factorize(pd.Series(v))[0].astype(np.int32) for k, v in K.items()})
    # unsupervised: how many train+test rows share the value (log)
    counts = {f"cnt_{k}": np.log1p(out[k].map(out[k].value_counts()).values).astype(np.float32)
              for k in out.columns if k.startswith("k_") and ("_floor" in k or "_end" in k or k[2:] in nm.RAW_NUM)}
    out = pd.concat([out, pd.DataFrame(counts)], axis=1)
    KEYS_FILE.parent.mkdir(exist_ok=True)
    out.to_parquet(KEYS_FILE)
    return out


def encode_fold(K, y, tr, va, n_train):
    key_cols = [c for c in K.columns if not c.startswith("cnt_")]
    cnt_cols = [c for c in K.columns if c.startswith("cnt_")]
    te_idx = np.arange(n_train, len(K))
    parts = {"tr": [], "va": [], "te": []}
    for s in SMOOTHS:
        enc = TargetEncoder(target_type="binary", smooth=s, cv=5, shuffle=True, random_state=nm.SEED)
        Ktr = K.iloc[tr][key_cols].values
        parts["tr"].append(enc.fit_transform(Ktr, y[tr]).astype(np.float32))
        parts["va"].append(enc.transform(K.iloc[va][key_cols].values).astype(np.float32))
        parts["te"].append(enc.transform(K.iloc[te_idx][key_cols].values).astype(np.float32))
    names = [f"te{int(s)}_{c}" for s in SMOOTHS for c in key_cols] + cnt_cols
    out = {}
    for part, idx in (("tr", tr), ("va", va), ("te", te_idx)):
        out[part] = pd.DataFrame(np.hstack(parts[part] + [K.iloc[idx][cnt_cols].values]), columns=names)
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def run(ks):
    import lightgbm as lgb
    K = pd.read_parquet(KEYS_FILE) if KEYS_FILE.exists() else build_keys()
    y = pd.read_parquet("X_train_fe_v1_0.parquet", columns=["is_fraud"])["is_fraud"].values
    n_train = len(y)
    for k in ks:
        t0 = time.time()
        tr, va = nm.folds(y)[k]
        F = encode_fold(K, y, tr, va, n_train)
        te_cols = [c for c in F["tr"].columns if c.startswith("te")]
        # GLM on encodings as logits
        sc = StandardScaler()
        G = {p: F[p].copy() for p in F}
        for p in G:
            G[p][te_cols] = logit(G[p][te_cols].values)
        Xtr = sc.fit_transform(G["tr"].values)
        glm = LogisticRegression(C=0.05, max_iter=500)
        glm.fit(Xtr, y[tr])
        g = {p: glm.decision_function(sc.transform(G[p].values)) for p in G}
        pv, pt = 1 / (1 + np.exp(-g["va"])), 1 / (1 + np.exp(-g["te"]))
        auc_glm = roc_auc_score(y[va], pv)
        np.savez(nm.OUT / f"glm_te{TAG}_fold{k}.npz", idx=va, val=pv, test=pt, auc=auc_glm)
        print(f"glm_te{TAG} fold {k}: AUC={auc_glm:.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        # GLM boost: 4-leaf LightGBM from the GLM logit; early stopping on a 10% holdout of the training fold
        rng = np.random.RandomState(k)
        hold = rng.rand(len(tr)) < 0.1
        p = dict(objective="binary", metric="auc", verbosity=-1, n_jobs=16, num_leaves=LEAVES, learning_rate=0.03,
                 feature_fraction=0.5, min_child_samples=100, lambda_l2=1.0, seed=nm.SEED)
        dtr = lgb.Dataset(F["tr"][~hold], y[tr][~hold], init_score=g["tr"][~hold])
        dho = lgb.Dataset(F["tr"][hold], y[tr][hold], init_score=g["tr"][hold], reference=dtr)
        m = lgb.train(p, dtr, 20000, valid_sets=[dho], callbacks=[lgb.early_stopping(300, verbose=False)])
        pv = 1 / (1 + np.exp(-(g["va"] + m.predict(F["va"], raw_score=True))))
        pt = 1 / (1 + np.exp(-(g["te"] + m.predict(F["te"], raw_score=True))))
        auc = roc_auc_score(y[va], pv)
        np.savez(nm.OUT / f"glm_boost{TAG}_fold{k}.npz", idx=va, val=pv, test=pt, auc=auc)
        print(f"glm_boost{TAG} fold {k}: AUC={auc:.5f} ({m.best_iteration} trees, {(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    run([int(a) for a in sys.argv[1:]])
