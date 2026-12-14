"""Zero-fraud zones: rule regions with no fraud in train. Rows there are pushed to the bottom of the ranking.

1) the 4 public zones (monya1 notebook), checked on train and on our OOF stack;
2) extra zones found by a shallow decision tree on 4 folds and checked on the held-out fold (fold-safe).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import nn_models as nm

RAW = nm.RAW_NUM + nm.RAW_CAT


def load_raw():
    tr = pd.read_parquet("X_train_fe_v1_0.parquet", columns=RAW + ["is_fraud"])
    te = pd.read_parquet("X_test_fe_v1_0.parquet", columns=["id"] + RAW)
    for df in (tr, te):
        for c in nm.RAW_NUM:
            df[c] = df[c].astype("float64").round(2)
    return tr, te


def public_zones(df):
    m, v = df["merchant_risk_score"].values, df["velocity_score"].values
    clean = ((df["cvv_retry_count"] == 0) & (df["prior_disputes"] == 0) & (df["is_new_merchant"] == 0)
             & (df["is_foreign_transaction"] == 0) & (df["used_vpn"] == 0) & (df["ip_country_mismatch"] == 0)
             & (df["billing_shipping_mismatch"] == 0) & (df["is_ai_generated_scam_attempt"] == 0)).values
    return (m < 13.1) | ((v <= 4.1) & (m <= 20.0)) | (clean & (((v <= 4.1) & (m <= 33.8)) | ((v <= 6.0) & (m <= 25.0))))


def tree_zones(X_fit, y_fit, X_apply, min_leaf=300):
    """Leaves of a shallow tree that contain no fraud in the fitting rows."""
    t = DecisionTreeClassifier(max_depth=6, min_samples_leaf=min_leaf, random_state=0).fit(X_fit, y_fit)
    leaf_fit = t.apply(X_fit)
    pos = pd.Series(y_fit).groupby(leaf_fit).sum()
    cnt = pd.Series(y_fit).groupby(leaf_fit).size()
    zero = set(pos[(pos == 0) & (cnt >= min_leaf)].index)
    return np.isin(t.apply(X_apply), list(zero))


def push_bottom(score, zone):
    r = rankdata(score) / len(score)
    return r - 2.0 * zone


if __name__ == "__main__":
    tr, te = load_raw()
    y = tr["is_fraud"].values
    z_tr, z_te = public_zones(tr), public_zones(te)
    print(f"public zones: train {z_tr.sum()} rows, frauds {y[z_tr].sum()} | test {z_te.sum()} rows")

    # our stack OOF (same models/weights as stack_v2)
    oof = {}
    for m in ["glm_boost", "glm_te", "realmlp", "digit_gbdt"]:
        oof[m] = np.zeros(len(y))
        for k in range(5):
            d = np.load(f"nn_cv/{m}_fold{k}.npz")
            oof[m][d["idx"]] = d["val"]
    oof["xgb"] = np.load("oof_xgb.npy").mean(0)
    w = dict(glm_boost=0.381, glm_te=0.078, realmlp=0.328, digit_gbdt=0.159, xgb=0.053)
    s = sum(w[m] * rankdata(oof[m]) / len(y) for m in w)
    print(f"stack OOF AUC {roc_auc_score(y, s):.5f} -> with public zones {roc_auc_score(y, push_bottom(s, z_tr)):.5f}")

    # extra zones, fold-safe: found on 4 folds, applied to the 5th
    X = tr[RAW].values
    for min_leaf in [200, 500, 1000]:
        z_cv = np.zeros(len(y), bool)
        for trn, val in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            z_cv[val] = tree_zones(X[trn], y[trn], X[val], min_leaf)
        new = z_cv & ~z_tr
        auc = roc_auc_score(y, push_bottom(s, z_tr | z_cv))
        print(f"tree zones min_leaf={min_leaf}: {z_cv.sum()} rows ({new.sum()} new), frauds in held-out zones {y[z_cv].sum()} "
              f"| stack OOF AUC with public+tree zones {auc:.5f}")


FLAGS8 = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction", "used_vpn",
          "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
BIO, PIN = 1, 4  # auth_method codes in the parquet files (inferred: their rules give 0 frauds in train)


def zones14(df):
    """Z1-Z14 zero-fraud zones from the 0.95798 public notebook (rishabhbafnaiiitd V23)."""
    clean = (df[FLAGS8] == 0).all(axis=1).values
    r, v = df["merchant_risk_score"].values, df["velocity_score"].values
    hrs, txn, dst = df["hours_since_last_txn"].values, df["txn_count_last_24h"].values, df["distance_from_home_km"].values
    bio, pin = df["auth_method"].values == BIO, df["auth_method"].values == PIN
    base = ((r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
            | (clean & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8)))))
    t1 = ((clean & (hrs <= 1.70) & (v <= 10.0)) | (clean & (txn <= 1) & (v <= 16.0) & (r <= 25.0))
          | (clean & (dst <= 5.3) & (v <= 16.0) & (r <= 23.5)))
    t2 = ((clean & bio & (v <= 8.0) & (r <= 60.0)) | (clean & bio & (v <= 16.0) & (r <= 28.0))
          | (clean & pin & (v <= 10.0) & (r <= 31.5)) | (clean & (v <= 18.0) & (r <= 16.2)))
    return base | t1, t2
