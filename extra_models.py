"""Digit-Feature GBDT (LightGBM) and GLM Spline (logistic regression on B-splines).

Usage:  python extra_models.py <digit_gbdt|glm_spline> <fold 0-4> [<fold> ...]
Same 5-fold split as nn_models.py (StratifiedKFold seed 42). Saves nn_cv/<model>_fold<k>.npz.
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

import nn_models as nm

warnings.filterwarnings("ignore")
FLOAT_COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
              "velocity_score", "merchant_risk_score"]


def digit_features(X):
    """Each decimal digit of the float columns (x100 as integer): positions 10^0 .. 10^6 of the cents value."""
    out = {}
    for c in FLOAT_COLS:
        cents = np.round(X[c].values * 100).astype(np.int64)
        for k in range(7):
            out[f"{c}_d{k}"] = ((cents // 10 ** k) % 10).astype(np.int8)
        out[f"{c}_floor"] = np.floor(X[c].values)
        out[f"{c}_dec"] = (cents % 100).astype(np.int16)
        out[f"{c}_last_digit_zero"] = (cents % 10 == 0).astype(np.int8)
    return pd.DataFrame(out, index=X.index)


def load(model):
    X, y, Xt, _, _, combo_names = nm.load_data()
    raw = nm.RAW_NUM + nm.RAW_CAT
    src = combo_names + ["hours_since_last_txn", "amount_usd_cat_", "account_balance_usd_cat_"]
    te_cols = [f"tesrc_{c}" for c in src]
    X[te_cols] = X[src].astype(str).values
    Xt[te_cols] = Xt[src].astype(str).values
    if model == "digit_gbdt":
        F = pd.concat([X[raw], digit_features(X), X[te_cols]], axis=1)
        Ft = pd.concat([Xt[raw], digit_features(Xt), Xt[te_cols]], axis=1)
    else:
        F, Ft = X[raw + te_cols].copy(), Xt[raw + te_cols].copy()
        for df, src in ((F, X), (Ft, Xt)):
            for c in ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]:
                df[f"_{c}_decimal"] = src[f"_{c}_decimal"].values
    return F, y, Ft, te_cols


def add_te(F_tr, y_tr, others, te_cols):
    enc = TargetEncoder(cv=nm.N_FOLDS, smooth="auto", shuffle=True, random_state=nm.SEED)
    names = [f"{c}TE" for c in te_cols]
    a = F_tr.drop(columns=te_cols)
    a[names] = enc.fit_transform(F_tr[te_cols].astype(str), y_tr)
    res = [a]
    for o in others:
        b = o.drop(columns=te_cols)
        b[names] = enc.transform(o[te_cols].astype(str))
        res.append(b)
    return res


def fit_digit_gbdt(F_tr, y_tr, F_va, F_te):
    import lightgbm as lgb
    p = dict(objective="binary", verbosity=-1, n_jobs=16, learning_rate=0.03, bagging_freq=1, seed=nm.SEED,
             num_leaves=33, max_depth=3, min_child_samples=281, feature_fraction=0.34, bagging_fraction=0.75,
             lambda_l2=6.0, min_gain_to_split=0.38, cat_smooth=20, max_cat_to_onehot=8)
    cats = [c for c in nm.RAW_CAT if c in F_tr.columns]
    for df in (F_tr, F_va, F_te):
        for c in cats:
            df[c] = df[c].cat.codes
    m = lgb.train(p, lgb.Dataset(F_tr, y_tr, categorical_feature=cats), 2200)
    return m.predict(F_va), m.predict(F_te)


GLM_C = 0.05


def fit_glm_spline(F_tr, y_tr, F_va, F_te):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler
    num = [c for c in F_tr.columns if c not in nm.RAW_CAT]
    ct = ColumnTransformer([
        ("spline", make_pipeline(QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0),
                                 SplineTransformer(n_knots=12, degree=3)), num),
        ("onehot", OneHotEncoder(handle_unknown="ignore"), nm.RAW_CAT),
    ])
    clf = make_pipeline(ct, StandardScaler(with_mean=False),
                        LogisticRegression(C=GLM_C, max_iter=400, solver="lbfgs"))
    clf.fit(F_tr, y_tr)
    return clf.predict_proba(F_va)[:, 1], clf.predict_proba(F_te)[:, 1]


def run(model, ks):
    nm.OUT.mkdir(exist_ok=True)
    F, y, Ft, te_cols = load(model)
    fit = fit_digit_gbdt if model == "digit_gbdt" else fit_glm_spline
    for k in ks:
        tr, va = nm.folds(y)[k]
        t0 = time.time()
        a, b, c = add_te(F.iloc[tr].copy(), y[tr], [F.iloc[va].copy(), Ft.copy()], te_cols)
        pv, pt = fit(a, y[tr], b, c)
        auc = roc_auc_score(y[va], pv)
        np.savez(nm.OUT / f"{model}_fold{k}.npz", idx=va, val=pv, test=pt, auc=auc)
        print(f"{model} fold {k}: AUC={auc:.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], [int(k) for k in sys.argv[2:]])
