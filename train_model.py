"""Lung cancer survey classification: leakage-free benchmark + explainability.

All balancing happens inside cross-validation folds, the test split is never
seen during model selection, and no synthetic patients are generated.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
try:
    get_ipython  # running inside Jupyter: keep the inline backend
except NameError:
    matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SEED = 42

SYMPTOMS = [
    "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE", "CHRONIC_DISEASE",
    "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL_CONSUMING", "COUGHING",
    "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
]
BASE_FEATURES = ["GENDER", "AGE"] + SYMPTOMS
FEATURES = BASE_FEATURES + ["SYMPTOM_COUNT"]

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy"]

plt.rcParams.update(
    {
        "figure.facecolor": "#161b25", "axes.facecolor": "#1e2535",
        "axes.edgecolor": "#2a3347", "axes.labelcolor": "#dce6f0",
        "axes.titlecolor": "#dce6f0", "xtick.color": "#6a7d96",
        "ytick.color": "#6a7d96", "text.color": "#dce6f0",
        "grid.color": "#2a3347", "grid.alpha": 0.4, "savefig.facecolor": "#161b25",
    }
)


# 1. DATA -------------------------------------------------------------------
def load_clean(path: Path | str = "survey_lung_cancer.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(
        columns={
            "CHRONIC DISEASE": "CHRONIC_DISEASE",
            "ALCOHOL CONSUMING": "ALCOHOL_CONSUMING",
            "SHORTNESS OF BREATH": "SHORTNESS_OF_BREATH",
            "SWALLOWING DIFFICULTY": "SWALLOWING_DIFFICULTY",
            "CHEST PAIN": "CHEST_PAIN",
        }
    )
    df = df.drop_duplicates().reset_index(drop=True)

    df["GENDER"] = df["GENDER"].str.strip().map({"M": 1, "F": 0})
    df["LUNG_CANCER"] = df["LUNG_CANCER"].str.strip().map({"YES": 1, "NO": 0})
    for column in SYMPTOMS:
        df[column] = df[column] - 1

    df["SYMPTOM_COUNT"] = df[SYMPTOMS].sum(axis=1)
    return df


def plot_class_distribution(df: pd.DataFrame, path: Path):
    counts = df["LUNG_CANCER"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.pie(
        counts, labels=["No cancer", "Cancer"], colors=["#00c9a7", "#e63946"],
        autopct="%1.1f%%", startangle=90, pctdistance=0.75,
        wedgeprops=dict(edgecolor="#0e1117", linewidth=3, width=0.55),
    )
    ax.set_title("Class distribution", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_symptom_count(df: pd.DataFrame, path: Path):
    table = (
        df.groupby(["SYMPTOM_COUNT", "LUNG_CANCER"]).size().unstack(fill_value=0)
        .reindex(range(14), fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table.get(0, 0), width=0.38, label="No cancer", color="#00c9a7")
    ax.bar(x + 0.2, table.get(1, 0), width=0.38, label="Cancer", color="#e63946")
    ax.set_xticks(x)
    ax.set_xlabel("Number of symptoms reported")
    ax.set_ylabel("Patients")
    ax.set_title("The label is almost a function of the symptom count", fontweight="bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# 2. EVALUATION HELPERS -------------------------------------------------------
def cross_validate_model(model, X, y) -> dict:
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    return {
        metric: {
            "mean": round(float(scores[f"test_{metric}"].mean()), 4),
            "std": round(float(scores[f"test_{metric}"].std()), 4),
        }
        for metric in SCORING
    }


def binary_metrics(y_true, y_score, threshold: float) -> dict:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else 0.0,
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier": round(float(brier_score_loss(y_true, y_score)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tune_thresholds(y_true, y_score) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best = int(np.argmax(f1[:-1]))
    high_recall = np.where(recall[:-1] >= 0.95)[0]
    index = int(high_recall[-1]) if len(high_recall) else best
    return {
        "best_f1": round(float(thresholds[best]), 3),
        "best_f1_value": round(float(f1[best]), 4),
        "recall_95": round(float(thresholds[index]), 3),
        "recall_at_recall_95": round(float(recall[index]), 4),
        "precision_at_recall_95": round(float(precision[index]), 4),
    }


def save_confusion_matrix(y_true, y_score, threshold, path):
    cm = confusion_matrix(y_true, (y_score >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="RdYlGn")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center",
                fontsize=15, fontweight="bold")
    ax.set_xticks([0, 1], ["No cancer", "Cancer"])
    ax.set_yticks([0, 1], ["No cancer", "Cancer"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (threshold = {threshold:.2f})", fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_curves(y_true, y_score, path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fpr, tpr, color="#00c9a7", lw=2.5, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#2a3347", label="Random")
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")

    baseline = float(np.mean(y_true))
    axes[1].plot(recall, precision, color="#f4a261", lw=2.5, label=f"AP = {ap:.3f}")
    axes[1].axhline(baseline, ls="--", color="#6a7d96", lw=1.2,
                    label=f"Baseline = {baseline:.2f}")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision")
    axes[1].legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.title.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_model_comparison(results: dict, path):
    names = [name for name in results if name != "Dummy (most frequent)"]
    aucs = [results[name]["roc_auc"]["mean"] for name in names]
    stds = [results[name]["roc_auc"]["std"] for name in names]
    f1s = [results[name]["f1"]["mean"] for name in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(names))
    ax.barh(y - 0.2, aucs, height=0.38, xerr=stds, color="#00c9a7", label="ROC-AUC")
    ax.barh(y + 0.2, f1s, height=0.38, color="#4cc9f0", label="F1")
    ax.set_yticks(y, names)
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("10-fold cross-validation score")
    ax.set_title("Model comparison on the raw dataset", fontweight="bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_calibration_plot(y_true, curves: dict, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="#2a3347", label="Perfect")
    for label, (prob_true, prob_pred) in curves.items():
        ax.plot(prob_pred, prob_true, marker="o", lw=2, label=label)
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency",
           title="Calibration on the validation split")
    ax.title.set_fontweight("bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain_with_shap(model, X_background, X_explain, assets: Path):
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_explain)

    values = explanation.values
    if values.ndim == 3:
        values = values[:, :, 1]
        base = explanation.base_values
        base = base[:, 1] if np.ndim(base) == 2 else base
        explanation = shap.Explanation(
            values=values, base_values=base, data=X_explain.values,
            feature_names=list(X_explain.columns),
        )

    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP values on the test patients", fontweight="bold")
    plt.tight_layout()
    plt.savefig(assets / "shap_beeswarm.png", dpi=150)
    plt.close()

    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Mean absolute SHAP value", fontweight="bold")
    plt.tight_layout()
    plt.savefig(assets / "shap_bar.png", dpi=150)
    plt.close()

    importances = pd.Series(np.abs(values).mean(axis=0), index=X_explain.columns)
    return importances.sort_values(ascending=False).round(4).to_dict()


# 3. MAIN --------------------------------------------------------------------
def main():
    ASSETS.mkdir(exist_ok=True)
    np.random.seed(SEED)

    print("[1/7] Loading and cleaning")
    raw = pd.read_csv(ROOT / "survey_lung_cancer.csv")
    df = load_clean(ROOT / "survey_lung_cancer.csv")
    print(f"  raw rows: {len(raw)}  |  after duplicate removal: {len(df)}")
    print(f"  class balance: {df['LUNG_CANCER'].value_counts().to_dict()}")
    print(f"  missing values: {int(df.isna().sum().sum())}")

    plot_class_distribution(df, ASSETS / "eda_class.png")
    plot_symptom_count(df, ASSETS / "eda_symptom_count.png")

    X, y = df[FEATURES], df["LUNG_CANCER"]

    print("\n[2/7] Stratified split (70/15/15)")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
    split_summary = {
        "train": [int(len(X_train)), int(y_train.sum())],
        "validation": [int(len(X_val)), int(y_val.sum())],
        "test": [int(len(X_test)), int(y_test.sum())],
    }
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    print("\n[3/7] Comparing models with 10-fold CV on the raw data")
    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "K-Nearest Neighbours": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=9, weights="distance")),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
    }
    comparison = {}
    for name, model in candidates.items():
        comparison[name] = cross_validate_model(model, X, y)
        print(f"  {name:<24} AUC={comparison[name]['roc_auc']['mean']:.3f} "
              f"± {comparison[name]['roc_auc']['std']:.3f}  "
              f"F1={comparison[name]['f1']['mean']:.3f}")
    save_model_comparison(comparison, ASSETS / "model_comparison.png")

    count_only = cross_validate_model(
        RandomForestClassifier(n_estimators=300, class_weight="balanced",
                               random_state=SEED), df[["SYMPTOM_COUNT"]], y)
    print(f"  symptom-count only        AUC={count_only['roc_auc']['mean']:.3f}")

    print("\n[4/7] Tuning the Random Forest on the training split")
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 3, 4, 6],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.7],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        param_grid,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="roc_auc",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_params = {k: v for k, v in search.best_params_.items()}
    print(f"  best params: {best_params}  (CV AUC = {search.best_score_:.4f})")

    print("\n[5/7] Balancing ablation (10-fold CV, resampling inside each fold)")
    rf = lambda **kwargs: RandomForestClassifier(
        n_estimators=search.best_params_["n_estimators"],
        max_depth=search.best_params_["max_depth"],
        min_samples_leaf=search.best_params_["min_samples_leaf"],
        max_features=search.best_params_["max_features"],
        random_state=SEED, n_jobs=-1, **kwargs)
    strategies = {
        "none": rf(),
        "class_weight=balanced": rf(class_weight="balanced"),
        "SMOTE": ImbPipeline([("smote", SMOTE(random_state=SEED)), ("model", rf())]),
    }
    ablation = {}
    for name, model in strategies.items():
        ablation[name] = cross_validate_model(model, X, y)
        print(f"  {name:<24} AUC={ablation[name]['roc_auc']['mean']:.3f} "
              f"F1={ablation[name]['f1']['mean']:.3f} "
              f"recall={ablation[name]['recall']['mean']:.3f}")

    print("\n[6/7] Calibration check on the validation split")
    winner = max(ablation, key=lambda name: ablation[name]["f1"]["mean"])
    print(f"  balancing strategy selected by CV F1: {winner}")

    if winner == "SMOTE":
        fit_X, fit_y = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
        final = rf()
    elif winner == "class_weight=balanced":
        fit_X, fit_y = X_train, y_train
        final = rf(class_weight="balanced")
    else:
        fit_X, fit_y = X_train, y_train
        final = rf()
    final.fit(fit_X, fit_y)

    calibration = {}
    for name, method in {"isotonic": "isotonic", "sigmoid": "sigmoid"}.items():
        calibrated = CalibratedClassifierCV(clone(final), cv=5, method=method)
        calibrated.fit(fit_X, fit_y)
        calibration[name] = round(
            float(brier_score_loss(y_val, calibrated.predict_proba(X_val)[:, 1])), 4)

    raw_brier = round(float(brier_score_loss(y_val, final.predict_proba(X_val)[:, 1])), 4)
    calibration["raw"] = raw_brier
    print(f"  Brier scores (lower is better): {calibration}")

    curves = {}
    for name in ("raw", "sigmoid"):
        model = final if name == "raw" else CalibratedClassifierCV(
            clone(final), cv=5, method="sigmoid").fit(fit_X, fit_y)
        prob_true, prob_pred = calibration_curve(
            y_val, model.predict_proba(X_val)[:, 1], n_bins=5, strategy="quantile")
        curves[name] = (prob_true, prob_pred)
    save_calibration_plot(y_val, curves, ASSETS / "calibration.png")

    print("\n[7/7] Threshold tuning on validation, final evaluation on test")
    val_score = final.predict_proba(X_val)[:, 1]
    thresholds = tune_thresholds(y_val, val_score)
    print(f"  thresholds from validation: {thresholds}")

    test_score = final.predict_proba(X_test)[:, 1]
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_score = dummy.predict_proba(X_test)[:, 1]

    metrics = {
        "dataset": {
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(df)),
            "features": FEATURES,
            "class_balance": {str(k): int(v) for k, v in y.value_counts().items()},
            "splits": split_summary,
        },
        "baseline_dummy_accuracy": round(float(accuracy_score(
            y_test, dummy.predict(X_test))), 4),
        "model_comparison_cv": comparison,
        "count_only_cv": count_only,
        "best_params": best_params,
        "balancing_ablation_cv": ablation,
        "balancing_strategy_selected": winner,
        "brier_validation": calibration,
        "thresholds_from_validation": thresholds,
        "test_at_0.5": binary_metrics(y_test, test_score, 0.5),
        "test_at_best_f1": binary_metrics(y_test, test_score, thresholds["best_f1"]),
        "test_at_recall_95": binary_metrics(y_test, test_score, thresholds["recall_95"]),
        "dummy_test": binary_metrics(y_test, dummy_score, 0.5),
    }

    print("\n  Test set (threshold tuned on validation):")
    print(json.dumps(metrics["test_at_best_f1"], indent=2))

    save_confusion_matrix(y_test, test_score, thresholds["best_f1"], ASSETS / "cm.png")
    save_curves(y_test, test_score, ASSETS / "roc_pr.png")

    print("\nBuilding SHAP explanations on the test patients")
    metrics["shap_importance"] = explain_with_shap(final, X_train, X_test, ASSETS)

    joblib.dump(final, ASSETS / "model.pkl")
    joblib.dump(FEATURES, ASSETS / "feature_names.pkl")
    joblib.dump(SYMPTOMS, ASSETS / "symptom_cols.pkl")
    (ASSETS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nDone. Artifacts in {ASSETS}")
    print(f"  best-F1 threshold {thresholds['best_f1']} | "
          f"recall@95% threshold {thresholds['recall_95']}")


if __name__ == "__main__":
    main()
