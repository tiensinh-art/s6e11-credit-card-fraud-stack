"""Extend the OOF pool with more public banks (same StratifiedKFold(5, shuffle, seed 42) train order).

Adds members from oof_banks2/ to oof_banks/pool.npz, keeps those with OOF AUC >= MIN_AUC, drops near-duplicates
(rank correlation >= DUP on a 120k sample), and saves oof_banks/pool2.npz (float32 probit ranks).
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

N_TR, N_TE = 699960, 299984
MIN_AUC, DUP = 0.946, 0.9995
B2 = Path("oof_banks2")
y = pd.read_parquet("X_train_fe_v1_0.parquet", columns=["is_fraud"])["is_fraud"].values


def pr(a):
    return ndtri((rankdata(a) - 0.5) / len(a)).astype(np.float32)


new = {}


def add(name, oof, test):
    oof, test = np.asarray(oof, np.float64).ravel(), np.asarray(test, np.float64).ravel()
    if oof.shape != (N_TR,) or test.shape != (N_TE,) or not (np.isfinite(oof).all() and np.isfinite(test).all()):
        return
    auc = roc_auc_score(y, oof)
    if auc >= MIN_AUC:
        new[name] = (pr(oof), pr(test), auc)


ld = lambda p: np.load(p, allow_pickle=False)
d = ld(B2 / "s6e11-34m-lm-oof-pack/monya1_34m_lm_stack.npz")
add("monya_34m", d["oof_logit"], d["test_logit"])
g = B2 / "s6e11-target-first-gpt2-seed-2026"
add("gpw_gpt2_s2026", ld(g / "gpt2_s2026_oof_5fold.npy"), ld(g / "gpt2_s2026_test_5fold.npy"))
g = B2 / "s6e11-compact-lm-seed7"
add("gpw_lm7", ld(g / "lm7_oof_5fold.npy"), ld(g / "lm7_test_5fold.npy"))
add("gpw_megalm", ld(g / "megalm_oof_sha181c.npy"), ld(g / "megalm_test_sha3168.npy"))
g = B2 / "s6e11-target-first-lm"
add("megayak_lm", ld(g / "lm_oof.npy"), ld(g / "lm_test.npy"))
for tag, sub in [("smt", "s6e11-own-oof-members"), ("dim", "s6e11-fraud-stack-oof-test-predictions"),
                 ("alx", "s6e11-oof-predictions")]:
    for f in sorted(glob.glob(str(B2 / sub / "oof_*.npy"))):
        t = f.replace(os.sep + "oof_", os.sep + "test_")
        if os.path.exists(t):
            add(f"{tag}_{Path(f).stem[4:]}", ld(f), ld(t))
g = B2 / "s6e11-next2060-oof"
if (g / "oof.csv").exists():
    oc, tc = pd.read_csv(g / "oof.csv"), pd.read_csv(g / "test.csv")
    if "id" in oc:
        oc, tc = oc.sort_values("id"), tc.sort_values("id")
    for c in oc.columns:
        if c not in ("id", "fold", "is_fraud") and c in tc.columns:
            add("nxt_" + c, oc[c].values, tc[c].values)
print(f"new candidates with OOF AUC >= {MIN_AUC}: {len(new)}")

# old pool (ranks) -> probit
P = np.load("oof_banks/pool.npz", allow_pickle=False)
old_names = list(P["names"])
members = {n: (ndtri(np.clip(P["O"][:, i], 1e-7, 1 - 1e-7)).astype(np.float32),
               ndtri(np.clip(P["T"][:, i], 1e-7, 1 - 1e-7)).astype(np.float32), float(P["auc"][i]))
           for i, n in enumerate(old_names)}
members.update(new)

names = sorted(members, key=lambda n: -members[n][2])
idx = np.random.default_rng(0).choice(N_TR, 120_000, replace=False)
S = np.column_stack([members[n][0][idx] for n in names]).astype(np.float64)
S = (S - S.mean(0)) / S.std(0)
C = S.T @ S / len(idx)
keep = []
for i in range(len(names)):
    if all(C[i, j] < DUP for j in keep):
        keep.append(i)
names = [names[i] for i in keep]
O = np.column_stack([members[n][0] for n in names])
T = np.column_stack([members[n][1] for n in names])
np.savez("oof_banks/pool2.npz", names=np.array(names), O=O, T=T, auc=np.array([members[n][2] for n in names]))
print(f"pool2: {len(names)} members after dedupe (old pool {len(old_names)})")
for n in names[:12]:
    print(f"  {n:45s} {members[n][2]:.5f}")
