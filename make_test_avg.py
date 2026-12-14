"""Average the 5 fold test predictions of each own model into nn_cv/test_<model>.npy (read by oof_pool.py)."""
import numpy as np

for m in ["glm_boost", "glm_te", "realmlp", "digit_gbdt", "tabm", "glm_spline", "gpt2"]:
    t = np.mean([np.load(f"nn_cv/{m}_fold{k}.npz")["test"] for k in range(5)], axis=0)
    np.save(f"nn_cv/test_{m}.npy", t)
    print(m, t.shape)
