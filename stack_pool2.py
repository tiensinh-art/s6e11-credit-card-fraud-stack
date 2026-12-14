"""Nested-CV logistic stack of pool2 (250 members, probit ranks) + Z1-Z14 zero-fraud zones.
Writes submission_pool2_stack_z14.csv: a CV-only file, chosen without looking at the public board."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import zones as Z

P = np.load("oof_banks/pool2.npz", allow_pickle=False)
names, O, T = list(P["names"]), P["O"], P["T"]
mu, sd = O.mean(0), O.std(0)
O = ((O - mu) / sd).astype(np.float32)
T = ((T - mu) / sd).astype(np.float32)
tr, te = Z.load_raw()
y = tr["is_fraud"].values
a, b = Z.zones14(tr)
z_tr = a | b
a, b = Z.zones14(te)
z_te = a | b
park = lambda s, z: rankdata(s) / len(s) - 2.0 * z
outer = list(StratifiedKFold(5, shuffle=True, random_state=7).split(O, y))

best = None
for C in [float(c) for c in (sys.argv[1:] or ["0.01", "0.03"])]:
    s = np.zeros(len(y))
    for t, v in outer:
        s[v] = LogisticRegression(C=C, max_iter=1000).fit(O[t], y[t]).decision_function(O[v])
    auc, aucz = roc_auc_score(y, s), roc_auc_score(y, park(s, z_tr))
    print(f"C={C}: nested OOF {auc:.5f} | with Z1-Z14 {aucz:.5f}", flush=True)
    if best is None or aucz > best[1]:
        best = (C, aucz)

C = best[0]
lr = LogisticRegression(C=C, max_iter=1000).fit(O, y)
w = pd.Series(lr.coef_[0], index=names).sort_values()
print("largest weights:", w.tail(6).round(3).to_dict())
st = lr.decision_function(T)
r = rankdata(park(st, z_te))
ids = te["id"].values
pd.DataFrame({"id": ids, "is_fraud": (r - 0.5) / len(r)}).to_csv("submission_pool2_stack_z14.csv", index=False)
print(f"wrote submission_pool2_stack_z14.csv (C={C}, nested OOF with zones {best[1]:.5f})")
