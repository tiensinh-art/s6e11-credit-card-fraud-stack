"""Collect public OOF banks (same StratifiedKFold(5, shuffle, seed 42) split) + our own models into one pool.

Every member: OOF over the 699,960 train rows (train.csv order = our parquet order) and test over 299,984 rows.
Checks: shapes, finite values, fold file agrees with our split. Saves oof_banks/pool.npz (names, O, T as ranks).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import nn_models as nm

B = Path("oof_banks")
N_TR, N_TE = 699960, 299984
y = pd.read_parquet("X_train_fe_v1_0.parquet", columns=["is_fraud"])["is_fraud"].values
members = {}


def load(p):
    return np.load(p, allow_pickle=False)


def add(name, oof, test):
    oof, test = np.asarray(oof, dtype=np.float64), np.asarray(test, dtype=np.float64)
    if oof.shape != (N_TR,) or test.shape != (N_TE,) or not (np.isfinite(oof).all() and np.isfinite(test).all()):
        print(f"  skip {name}: shapes {oof.shape}/{test.shape} or non-finite")
        return
    members[name] = (oof, test)


# fold check: public fold file vs our split
pub_fold = pd.read_csv(B / "s6e11-oof-bank/folds.csv")["fold"].values
ours = np.zeros(N_TR, int)
for k, (_, va) in enumerate(nm.folds(y)):
    ours[va] = k
print("fold file agrees with our StratifiedKFold(seed 42):", bool((pub_fold == ours).all()))

# 1) goodpjw2008 OOF bank: oof_<name>.npy + test_<name>.npy
d = B / "s6e11-oof-bank"
for f in sorted(d.glob("oof_*.npy")):
    t = d / f.name.replace("oof_", "test_", 1)
    if t.exists():
        add("bank_" + f.stem[4:], load(f), load(t))
# 2) GPT-2 target-first (log-odds)
d = B / "s6e11-gpt2-target-first-oof"
add("gpt2_target_first", load(d / "oof.npy"), load(d / "test.npy"))
# 3) busyaprime own members: matrices with columns in manifest order + TabM
d = B / "s6e11-33-own-members"
man = pd.read_csv(d / "manifest.csv")
O3, T3 = load(d / "oof.npy"), load(d / "test.npy")
print("busyaprime matrices:", O3.shape, T3.shape, "manifest rows:", len(man))
if O3.ndim == 2 and O3.shape[1] == len(man):
    for j, n in enumerate(man["name"]):
        add("busy_" + n, O3[:, j], T3[:, j])
add("busy_tabm", load(d / "tabm_oof.npy"), load(d / "tabm_test.npy"))
# 4) wenimohamed + 5) mathsonchain: oof_<name>.npy + test_<name>.npy
for tag, sub in [("weni", "s6e11-diverse-bpe-realmlp-tabm-oof-pack"), ("moc", "s6e11-fraud-oof-test-17-single-models")]:
    d = B / sub
    for f in sorted(d.glob("oof_*.npy")):
        t = d / f.name.replace("oof_", "test_", 1)
        if t.exists():
            add(f"{tag}_{f.stem[4:]}", load(f), load(t))
# 6) Anelie (csv, if downloaded)
d = B / "s6e11-digit-te-shallow-trees-oof"
if (d / "oof.csv").exists() and (d / "test.csv").exists():
    oc, tc = pd.read_csv(d / "oof.csv"), pd.read_csv(d / "test.csv")
    cols = [c for c in oc.columns if c not in ("id", "fold", "is_fraud") and c in tc.columns]
    oc = oc.sort_values("id") if "id" in oc else oc
    tc = tc.sort_values("id") if "id" in tc else tc
    for c in cols:
        add("anelie_" + c, oc[c].values, tc[c].values)
# 7) our own models
for m in ["glm_boost", "glm_te", "realmlp", "digit_gbdt", "tabm", "glm_spline", "gpt2"]:
    oof = np.zeros(N_TR)
    for k in range(5):
        z = np.load(f"nn_cv/{m}_fold{k}.npz")
        oof[z["idx"]] = z["val"]
    add("ours_" + m, oof, np.load(f"nn_cv/test_{m}.npy"))

names = sorted(members)
auc = {n: roc_auc_score(y, members[n][0]) for n in names}
names = [n for n in names if auc[n] > 0.90]
O = np.column_stack([rankdata(members[n][0]) / N_TR for n in names]).astype(np.float32)
T = np.column_stack([rankdata(members[n][1]) / N_TE for n in names]).astype(np.float32)
np.savez(B / "pool.npz", names=np.array(names), O=O, T=T, auc=np.array([auc[n] for n in names]))
print(f"pool: {len(names)} members")
for n in sorted(names, key=lambda n: -auc[n])[:15]:
    print(f"  {n:45s} {auc[n]:.5f}")
