"""GPT-2 Transformer folds with a fixed config, reusing the model code from gpt2_tabular.ipynb.

Usage:  python gpt2_cv.py <fold> [<fold> ...]   (same 5-fold split as nn_models.py; saves nn_cv/gpt2_fold<k>.npz)
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import nn_models as nm

nb = json.load(open("gpt2_tabular.ipynb", encoding="utf-8"))
code = []
for c in nb["cells"]:
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if c["cell_type"] == "markdown" and src.startswith("## 4."):
        break  # stop before Optuna tuning: only config, data, preprocessing, model code
    if c["cell_type"] == "code":
        code.append(src)
exec("\n\n".join(code), globals())

CFG["epochs"] = 2
P = dict(n_layers=2, mode="full", lr=1e-3, backbone_lr_mult=0.1, weight_decay=1e-3,
         dropout=0.05, sigma=0.1, pos_weight=1.0, batch_size=512)
fold_list = nm.folds(y.astype(int))
nm.OUT.mkdir(exist_ok=True)
for k in [int(a) for a in sys.argv[1:]]:
    tr_idx, va_idx = fold_list[k]
    pv, pt, _ = train_model(P, tr_idx, va_idx, CFG["epochs"], seed=CFG["seed"] + k, tag=f"gpt2 fold {k}")
    auc = roc_auc_score(y[va_idx], pv)
    np.savez(nm.OUT / f"gpt2_fold{k}.npz", idx=va_idx, val=pv, test=pt, auc=auc)
    print(f"gpt2 fold {k}: AUC={auc:.5f}", flush=True)
