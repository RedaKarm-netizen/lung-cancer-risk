# Lung Cancer Risk Prediction from Patient Surveys

Supervised binary classification project (ML course assignment) with a leakage-free pipeline, honest evaluation, and an interactive Streamlit demo.

## Results at a glance

Isotonic-calibrated Random Forest, evaluated **once** on a held-out test set of 42 patients, at the decision threshold tuned on a separate validation split (0.42):

| Metric | Value |
|---|---|
| Accuracy | 95.2% |
| Precision | 94.7% |
| Recall (sensitivity) | **100%** (0 missed cancers) |
| Specificity | 66.7% (4 of 6 healthy cleared) |
| F1-score | 97.3% |
| ROC-AUC | 1.000 |
| PR-AUC | 1.000 |
| Brier score (calibration) | 0.030 |

10-fold cross-validation: ROC-AUC 0.962, recall 0.975, F1 0.963.
Repeated 5×5 cross-validation: ROC-AUC 0.939 (95% CI 0.912–0.965), F1 0.956 (95% CI 0.947–0.964).
Bootstrap 95% CI on the test set: accuracy 0.881–1.000, specificity 0.250–1.000 (small test set, wide uncertainty reported openly).
Medical-cost analysis (validation): at FN:FP weights 1:1–5:1 the 0.42 threshold is already cheapest; at 10:1–20:1 the optimal validation threshold drops to 0.16 (cost 5 vs 20/40).
Dummy baseline ("always predict cancer"): 85.7% accuracy — which is why accuracy alone is not used as the headline metric.

## What makes this project stand out

- **No data leakage** — duplicates removed (309 → 276 rows), splits fixed before anything else, SMOTE tested only inside CV folds.
- **No fabricated data** — the original version of this project invented 100 synthetic patients; that step was removed.
- **Imbalance handled at decision time** — an ablation shows resampling hurts F1 here; a threshold tuned on validation fixes recall instead.
- **A dummy baseline and a count-only baseline** — the symptom count alone reaches AUC ≈0.96, and the project says so instead of hiding it.
- **Calibrated probabilities and SHAP explanations** — isotonic calibration (selected by validation Brier score) sharpens the probabilities, every prediction is decomposed into per-feature contributions, and uncertainty is reported with repeated 5×5 CV and bootstrap confidence intervals.
- **Honest error analysis and cost analysis** — the 2 test errors (both false positives) are listed in a dedicated "When the model fails" screen, and a validation-only cost curve shows how the threshold moves when a missed cancer costs 1–20× a false alarm.
- **A demo built for communication** — submit-gated colour-changing circular gauge, per-factor push chart, Arabic/English UI, one-page PDF case report saved locally per submission, WhatsApp PDF share, persistent case log with two-case comparison and aggregate statistics.

## Interactive demo features

- Interactive demo features

- Submit-gated prediction: the patient enters their name and age (gender, age, and 13 Yes/No factor radios including smoking); the result, gauge and PDF stay hidden until **Submit** is pressed. Changing any answer hides the result again until the next Submit. 0 symptoms shows a `<5%` low-risk floor (the survey has no 0–1 symptom patients); 1 symptom shows an amber "outside training range" warning.
- Submit, save & PDF: pressing **Submit** computes the result, saves the answer to `submissions/saved_cases.json` plus a PDF copy in `submissions/`, and shows the one-page PDF report (patient name/age, inputs, result, threshold, top 3 SHAP factors, date, disclaimer) with a download button and a **Send PDF on WhatsApp** button — on mobile it attaches the PDF via the share sheet; on PC the PDF downloads and WhatsApp opens to attach it manually.
- Case log & stats: submitted cases persist locally across reloads, compare any two side by side, load 4 demo cases (session-only), view aggregate risk and most frequent factors.
- Performance tab: cross-validation (incl. repeated 5×5), hold-out test (bootstrap CI, confusion matrix), balancing ablation (incl. cost analysis), diagnostics (ROC/PR, calibration, SHAP).
- "When the model fails" tab: test errors, validation error count, known blind spots.
- Report and Q&A: `report/Lung_Cancer_Project_Report.docx/.pdf` (10 pages) and `report/Defense_QA_Sheet.docx/.pdf` (3 pages).

- **Honest limitations** — 6 healthy patients in the test set means specificity is noisy; the model is screening-support, not diagnosis.

## Files

| File | Purpose |
|---|---|
| `lung_cancer_analysis.ipynb` | Notebook following the 7 required rubric sections, with stored outputs |
| `train_model.py` | Reusable pipeline: cleaning, CV, tuning, ablation, calibration, SHAP; writes `assets/` |
| `app.py` | Streamlit demo: submit-gated patient form, circular risk gauge, SHAP factors, saved PDF report, case log & stats, error-analysis tab, AR/EN |
| `report/` | `Lung_Cancer_Project_Report.docx/.pdf` (10 pages), `Defense_QA_Sheet.docx/.pdf` (3 pages), `build_report.py` (regenerates both from `assets/metrics.json`) |
| `docs/video_script_60s.md` | 60-second demo narration and shot list for the submission video |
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

## Deploy (Streamlit Community Cloud, free, no credit card)

1. Push this repo to GitHub (public).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Repository: `RedaKarm-netizen/lung-cancer-risk`, Branch: `main`, Main file path: `app.py`.
5. Click **Deploy**. The first build takes 2–4 minutes; you get a public `*.streamlit.app` link.

`assets/` (models, metrics, figures) is committed, so training does not run on the server.

Local submissions are written to `submissions/` (git-ignored): `saved_cases.json` holds every submitted answer and the matching PDF copies are stored beside it. On Streamlit Community Cloud the filesystem is ephemeral, so local saves persist only while the app instance is alive.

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
