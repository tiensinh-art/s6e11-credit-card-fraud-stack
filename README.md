# Kaggle Playground S6E11 – Predicting Credit Card Fraud: bài nộp có điểm private cao nhất

Repo này chứa code và file nộp `submission_pool2_stack_z14.csv`, bài có điểm private cao nhất của nhóm.

| File | CV lồng nhau (5 fold) | Public (~20% test) | Private (~80% test) |
|---|---|---|---|
| `submission_pool2_stack_z14.csv` | 0.95243 | 0.95246 | **0.94933** |

Điểm chấm: ROC-AUC. Báo cáo đầy đủ (nguồn từng model, link dataset, tác giả): [`report.html`](report.html).

## Cách làm

Stack (blend có học trọng số) của **250 model**: 243 model lấy từ 12 bộ dự đoán OOF công khai trên Kaggle và 7 model tự xây. Mọi nguồn dùng chung cách chia `StratifiedKFold(5, shuffle=True, random_state=42)`.

1. Mỗi model cho dự đoán OOF (699,960 dòng train) và test (299,984 dòng), đổi sang thứ hạng rồi sang probit.
2. Giữ model có OOF AUC ≥ 0.946, bỏ model gần trùng (tương quan thứ hạng ≥ 0.9995): còn 250 model.
3. Logistic regression (C = 0.03) học trọng số; đánh giá bằng CV lồng nhau 5 fold (seed 7).
4. Đẩy các dòng thuộc 14 vùng không có gian lận trong train xuống cuối bảng xếp hạng (luật từ [notebook của rishabhbafnaiiitd](https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-beginner-to-sota-guide-lb-0-95798), đã kiểm chứng lại trên train).

## Nguồn dự đoán OOF công khai (Kaggle datasets)

| Dataset | Tác giả | Số model dùng |
|---|---|---|
| [S6E11 OOF Bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) | goodpjw2008 | 56 |
| [S6E11 Own OOF Members](https://www.kaggle.com/datasets/sametsssx/s6e11-own-oof-members) | sametsssx | 57 |
| [S6E11 33 Own Members](https://www.kaggle.com/datasets/busyaprime/s6e11-33-own-members) | busyaprime | 42 |
| [S6E11 OOF Predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions) | alexchilton | 34 |
| [Fraud OOF/Test 17 Single Models](https://www.kaggle.com/datasets/mathsonchain/s6e11-fraud-oof-test-17-single-models) | mathsonchain | 17 |
| [Fraud Stack OOF/Test Predictions](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e11-fraud-stack-oof-test-predictions) | dimitriostsiakoulias | 15 |
| [Diverse BPE/RealMLP/TabM OOF Pack](https://www.kaggle.com/datasets/wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack) | wenimohamed | 6 |
| [Digit-TE Shallow Trees OOF](https://www.kaggle.com/datasets/bizziberri/s6e11-digit-te-shallow-trees-oof) | bizziberri | 6 |
| [next2060 OOF](https://www.kaggle.com/datasets/next2060/s6e11-next2060-oof) | next2060 | 5 |
| [Compact LM Seed 7](https://www.kaggle.com/datasets/goodpjw2008/s6e11-compact-lm-seed7), [Target-First GPT-2 Seed 2026](https://www.kaggle.com/datasets/goodpjw2008/s6e11-target-first-gpt2-seed-2026) | goodpjw2008 | 3 |
| [GPT-2 Target-First OOF](https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof) | masayakawamata | 1 |
| [34M LM OOF Pack](https://www.kaggle.com/datasets/monya1/s6e11-34m-lm-oof-pack) | monya1 | 1 |

Các dataset này và dữ liệu cuộc thi **không** có trong repo: tải từ Kaggle (`kaggle datasets download <slug>`) vào `oof_banks/` (6 bộ đầu dùng trong `oof_pool.py`) và `oof_banks2/` (các bộ còn lại, dùng trong `oof_pool2.py`), giữ tên thư mục bằng slug của dataset.

## 7 model tự xây

| Model | Script | OOF AUC |
|---|---|---|
| GLM boost (LightGBM 4 lá khởi tạo từ logit GLM) | `digit_te_models.py` | 0.95043 |
| RealMLP (pytabkit) | `nn_models.py` | 0.95025 |
| GLM trên target encoding theo chữ số | `digit_te_models.py` | 0.94984 |
| Digit GBDT | `extra_models.py` | 0.94945 |
| TabM (pytabkit) | `nn_models.py` | 0.94821 |
| GLM Spline | `extra_models.py` | 0.94766 |
| GPT-2 trên token theo cột | `gpt2_cv.py` | 0.94456 |

## Chạy lại

Đặt `X_train_fe_v1_0.parquet`, `X_test_fe_v1_0.parquet` (dữ liệu cuộc thi đã thêm feature) cạnh các script, cài `requirements.txt`, rồi chạy theo thứ tự:

| Bước | Script | Việc làm |
|---|---|---|
| 1 | `nn_models.py`, `digit_te_models.py`, `extra_models.py`, `gpt2_cv.py` (dùng code model trong `gpt2_tabular.ipynb`) | Huấn luyện 7 model tự xây theo từng fold, lưu vào `nn_cv/` |
| 1b | `make_test_avg.py` | Lấy trung bình dự đoán test của 5 fold cho mỗi model → `nn_cv/test_<model>.npy` |
| 2 | `oof_pool.py` | Gộp 6 bộ OOF công khai đầu tiên + 7 model tự xây, kiểm tra fold → `oof_banks/pool.npz` |
| 3 | `oof_pool2.py` | Thêm các bộ còn lại, lọc AUC và bỏ trùng → `oof_banks/pool2.npz` (250 model) |
| 4 | `zones.py` | Luật 14 vùng không có gian lận (được `stack_pool2.py` import) |
| 5 | `stack_pool2.py` | Stack với CV lồng nhau, xuất `submission_pool2_stack_z14.csv` |
