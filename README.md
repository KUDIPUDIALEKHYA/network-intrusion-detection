## InternID
CITS7767


# Network Intrusion Detection System (ML)

A complete machine learning pipeline for detecting network intrusions,
built and evaluated on a synthetic dataset styled after the classic
**NSL-KDD** feature schema (protocol/service/flag, traffic counts, content
features, and host-based statistics).

> **Note on data:** Real intrusion-detection benchmarks (NSL-KDD, CICIDS2017)
> require external downloads not available in this environment, so
> `data_generator.py` synthesizes a statistically realistic dataset with the
> same feature schema and five traffic classes, including class imbalance
> matching real-world proportions (attacks are the minority class overall,
> and `u2r` is especially rare). Swap in a real dataset by pointing
> `preprocessing.load_and_prepare()` at your own CSV with the same columns.

## Project files

| File | Purpose |
|---|---|
| `data_generator.py` | Generates `network_traffic.csv` — 20,000 labeled connection records |
| `preprocessing.py` | One-hot encodes categoricals, scales numeric features, train/test split |
| `train_evaluate.py` | Trains & compares models, produces all plots and metrics |
| `network_traffic.csv` | Generated dataset (created on first run) |

## Dataset schema

**Connection-level features** (mirroring KDD-style IDS datasets):
- Basic: `duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes`
- Content: `num_failed_logins`, `logged_in`, `root_shell`, `su_attempted`, `num_root`, `num_file_creations`, `num_shells`, `hot`
- Traffic/statistical: `count`, `srv_count`, `serror_rate`, `rerror_rate`, `same_srv_rate`, `diff_srv_rate`, `dst_host_*` variants

**Labels:**
- `label` — binary: `normal` vs. `attack`
- `class` — multi-class: `normal`, `dos`, `probe`, `r2l`, `u2r`

Class distribution (out of 20,000 records): normal 55%, dos 25%, probe 12%,
r2l 6%, u2r 2% — deliberately imbalanced like real-world network traffic.

## Pipeline

1. **Generate data** — `data_generator.py` builds distinct statistical
   profiles per attack type (e.g., DoS = high connection count + short
   duration + high error rates; Probe = many services scanned + low bytes;
   U2R = root-shell/privilege-escalation traces).
2. **Preprocess** — one-hot encode `protocol_type`/`service`/`flag`,
   standard-scale numeric features, stratified train/test split (75/25).
3. **Train & compare** — Logistic Regression, Random Forest, Gradient
   Boosting on the binary (normal vs. attack) task.
4. **Evaluate** — accuracy, precision, recall, F1, ROC/AUC, confusion
   matrices, and Random Forest feature importances.
5. **Multi-class evaluation** — a separate Random Forest classifies the
   specific attack *type*, showing the model can distinguish DoS from
   Probe from R2L from U2R, not just flag traffic as suspicious.

## Usage

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
python train_evaluate.py
```

This will (re)generate the dataset if missing, train all models, print a
results table, and save:

- `confusion_matrices_binary.png` — side-by-side confusion matrices for all 3 models
- `roc_curves.png` — ROC curves with AUC for each model
- `feature_importance.png` — top 15 most predictive features (Random Forest)
- `confusion_matrix_multiclass.png` — 5-class confusion matrix (attack type)
- `model_comparison_results.csv` — metrics table

## Results summary

All three models achieve **>99.6% accuracy** on binary classification, with
Random Forest performing best (F1 ≈ 0.998). The multi-class model
distinguishes all five traffic types with ~99–100% F1-score, with the rare
`u2r` class (only 2% of traffic) still detected reliably thanks to
`class_weight="balanced"`.

**Most predictive features** (from Random Forest importances) typically
include `src_bytes`, `count`/`srv_count` (connection rate), `serror_rate`,
`same_srv_rate`, and `logged_in` — consistent with real IDS literature,
where volumetric and error-rate signals are strong intrusion indicators.

## Extending this project

- **Real data**: swap in NSL-KDD or CICIDS2017 (same/similar column names)
  by editing `preprocessing.py`'s column lists.
- **More models**: try XGBoost/LightGBM, SVM, or a simple neural net.
- **Online/streaming detection**: adapt to sklearn's `partial_fit` or a
  sliding-window feature aggregator for real-time traffic.
- **Anomaly detection framing**: train only on `normal` traffic with
  Isolation Forest / One-Class SVM and flag deviations, useful when
  labeled attack data is scarce.
- **Explainability**: add SHAP values to explain individual predictions
  for security analysts.
