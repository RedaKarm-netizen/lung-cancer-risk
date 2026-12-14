# Lung Cancer Risk Prediction from Patient Surveys

Supervised binary classification project (ML course assignment) with a leakage-free pipeline, honest evaluation, and an interactive Streamlit demo.

## Results at a glance

Final Random Forest, evaluated **once** on a held-out test set of 42 patients, at the decision threshold tuned on a separate validation split (0.43):

| Metric | Value |
|---|---|
| Accuracy | 95.2% |
| Precision | 94.7% |
| Recall (sensitivity) | **100%** (0 missed cancers) |
| Specificity | 66.7% (4 of 6 healthy cleared) |
| F1-score | 97.3% |
| ROC-AUC | 0.995 |
| PR-AUC | 0.999 |

10-fold cross-validation: ROC-AUC 0.962, recall 0.975, F1 0.963.
Dummy baseline ("always predict cancer"): 85.7% accuracy — which is why accuracy alone is not used as the headline metric.

## What makes this project stand out

- **No data leakage** — duplicates removed (309 → 276 rows), splits fixed before anything else, SMOTE tested only inside CV folds.
- **No fabricated data** — the original version of this project invented 100 synthetic patients; that step was removed.
- **Imbalance handled at decision time** — an ablation shows resampling hurts F1 here; a threshold tuned on validation fixes recall instead.
- **A dummy baseline and a count-only baseline** — the symptom count alone reaches AUC ≈0.96, and the project says so instead of hiding it.
- **Calibration check and SHAP explanations** — probabilities are validated, and every prediction is decomposed into per-feature contributions.
- **Honest limitations** — 6 healthy patients in the test set means specificity is noisy; the model is screening-support, not diagnosis.

## Files

| File | Purpose |
|---|---|
| `lung_cancer_analysis.ipynb` | Notebook following the 7 required rubric sections, with stored outputs |
| `train_model.py` | Reusable pipeline: cleaning, CV, tuning, ablation, calibration, SHAP; writes `assets/` |
| `app.py` | Streamlit demo: patient form, risk gauge, SHAP factors, performance and dataset tabs |
| `survey_lung_cancer.csv` | Dataset (Kaggle *Lung Cancer* survey, 309 rows) |
| `assets/` | Trained model, metrics, and figures consumed by the app |

## Setup and run (Windows, Python 3.13)

```bash
py -3.13 -m pip install -r requirements.txt

# 1) reproduce training + all figures (writes assets/)
py -3.13 train_model.py

# 2) open the notebook with the 7-section walkthrough
py -3.13 -m jupyter notebook lung_cancer_analysis.ipynb

# 3) launch the interactive demo
py -3.13 -m streamlit run app.py
```

## Rubric mapping

| Required section | Where |
|---|---|
| 1. Introduction and problem definition | Notebook §1 |
| 2. Dataset collection (trusted source) | Notebook §2 — Kaggle `mysarahmadbhat/lung-cancer` |
| 3. Data preprocessing | Notebook §3 (incl. EDA and the symptom-count finding) |
| 4. Splitting the dataset | Notebook §4 — stratified 70/15/15 |
| 5. Model building and training | Notebook §5 — 4 models + dummy, grid search, balancing ablation, calibration |
| 6. Model evaluation | Notebook §6 — accuracy, precision, recall, F1, confusion matrix, ROC/AUC, PR, calibration, SHAP |
| Discussion and limitations | Notebook §7 (bonus) |

## Dataset note

Source: <https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer> — a public survey dataset with 309 rows × 16 columns. After removing 33 exact duplicates, 276 unique patients remain (238 cancer / 38 healthy). In this dataset the label is strongly coupled with the number of reported symptoms, so results should be read as a methodological demonstration, not as clinical evidence.
