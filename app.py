"""Streamlit demo: lung cancer risk from a symptom survey, with SHAP explanations."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"

st.set_page_config(
    page_title="Lung Cancer Risk — Survey Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Nunito:wght@300;400;600;700&display=swap');
:root{--bg:#0e1117;--surface:#161b25;--surface2:#1e2535;--border:#2a3347;
      --accent:#e63946;--accent2:#00c9a7;--text:#dce6f0;--muted:#6a7d96;}
html,body,[class*="css"]{font-family:'Nunito',sans-serif;background:var(--bg)!important;color:var(--text);}
.stApp{background:var(--bg)!important;}
.main .block-container{padding-top:1.6rem;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text)!important;}
[data-testid="stSidebar"] label{font-size:.78rem!important;letter-spacing:.05em;
    text-transform:uppercase;color:var(--muted)!important;font-weight:700!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;border-radius:10px;
    padding:4px;gap:4px;border:1px solid var(--border);width:fit-content;}
.stTabs [data-baseweb="tab"]{font-weight:700!important;font-size:.82rem!important;
    letter-spacing:.04em;color:var(--muted)!important;background:transparent!important;
    border-radius:8px!important;padding:8px 18px!important;border:none!important;}
.stTabs [aria-selected="true"]{background:var(--accent)!important;color:white!important;}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden;}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:14px;
     padding:18px 20px;text-align:center;}
.kpi .lbl{font-size:.68rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;
          color:var(--muted);margin-bottom:6px;}
.kpi .val{font-family:'Bebas Neue',sans-serif;font-size:2.2rem;color:var(--accent2);line-height:1;}
.kpi .val.danger{color:var(--accent);}
.result{border-radius:16px;padding:20px 26px;text-align:center;}
.result.high{background:linear-gradient(135deg,#3a0a0e,#5c1016);border:1px solid var(--accent);}
.result.low{background:linear-gradient(135deg,#022e28,#034a3e);border:1px solid var(--accent2);}
.result .lbl{font-family:'Bebas Neue',sans-serif;font-size:1.8rem;letter-spacing:.1em;line-height:1.05;}
.result .sub{font-size:.88rem;opacity:.85;margin-top:6px;}
.sec{font-family:'Bebas Neue',sans-serif;font-size:1.3rem;letter-spacing:.08em;
     border-bottom:2px solid var(--border);padding-bottom:6px;margin:6px 0 14px;}
.factor{display:flex;justify-content:space-between;align-items:center;
        background:var(--surface);border:1px solid var(--border);border-radius:10px;
        padding:9px 14px;margin-bottom:8px;font-size:.88rem;}
.factor .name{font-weight:700;}
.pill{border-radius:20px;padding:3px 12px;font-size:.76rem;font-weight:700;}
.pill.up{background:rgba(230,57,70,.18);color:#f08080;}
.pill.down{background:rgba(0,201,167,.16);color:#4fe0c4;}
.stButton > button{background:linear-gradient(135deg,var(--accent),#b5121f)!important;
    color:white!important;border:none!important;border-radius:10px!important;
    font-family:'Bebas Neue',sans-serif!important;font-size:1.1rem!important;
    letter-spacing:.12em!important;box-shadow:0 4px 18px rgba(230,57,70,.3)!important;}
.stButton > button:hover{opacity:.88;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    model = joblib.load(ASSETS / "model.pkl")
    features = joblib.load(ASSETS / "feature_names.pkl")
    symptoms = joblib.load(ASSETS / "symptom_cols.pkl")
    metrics = json.loads((ASSETS / "metrics.json").read_text(encoding="utf-8"))
    explainer = shap.TreeExplainer(model)
    return model, features, symptoms, metrics, explainer


model, FEATURES, SYMPTOMS, metrics, explainer = load_assets()
threshold_default = float(metrics["thresholds_from_validation"]["best_f1"])


def shap_contributions(row: pd.DataFrame) -> pd.Series:
    values = explainer.shap_values(row)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 1]
    return pd.Series(values.ravel(), index=row.columns)


st.markdown(
    """
<div style="display:flex;align-items:center;gap:14px">
  <div style="font-size:2.5rem;line-height:1">🫁</div>
  <div>
    <div style="font-family:'Bebas Neue';font-size:2.2rem;letter-spacing:.12em">
      LUNG CANCER <span style="color:#e63946">RISK</span></div>
    <div style="font-size:.78rem;color:#6a7d96;letter-spacing:.06em;text-transform:uppercase">
      Survey-based classifier · Random Forest · SHAP explanations</div>
  </div>
</div>
<div style="background:#1e2535;border:1px solid #f4a261;border-radius:10px;padding:12px 18px;
            margin:12px 0;font-size:.84rem">
  ⚠️ <strong>Educational demo only.</strong> Trained on a 276-patient public survey.
  It is not a medical device and must never replace a physician's assessment.
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        "<div style='font-family:Bebas Neue;font-size:1.3rem;letter-spacing:.12em;"
        "border-bottom:1px solid #2a3347;padding-bottom:10px;margin-bottom:16px'>"
        "🔬 Patient input</div>",
        unsafe_allow_html=True,
    )
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    age = st.slider("Age", 20, 90, 55)

    st.markdown(
        "<div style='font-size:.7rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;"
        "color:#6a7d96;margin:16px 0 10px;border-top:1px solid #2a3347;padding-top:14px'>"
        "Symptoms & risk factors</div>",
        unsafe_allow_html=True,
    )

    def yn(label: str, key: str) -> int:
        return 1 if st.radio(label, ["Yes", "No"], index=1, horizontal=True, key=key) == "Yes" else 0

    answers = {
        "SMOKING": yn("Smoking", "sm"),
        "YELLOW_FINGERS": yn("Yellow fingers", "yf"),
        "ANXIETY": yn("Anxiety", "ax"),
        "PEER_PRESSURE": yn("Peer pressure", "pp"),
        "CHRONIC_DISEASE": yn("Chronic disease", "cd"),
        "FATIGUE": yn("Fatigue", "ft"),
        "ALLERGY": yn("Allergy", "al"),
        "WHEEZING": yn("Wheezing", "wh"),
        "ALCOHOL_CONSUMING": yn("Alcohol consuming", "ac"),
        "COUGHING": yn("Coughing", "cg"),
        "SHORTNESS_OF_BREATH": yn("Shortness of breath", "sb"),
        "SWALLOWING_DIFFICULTY": yn("Swallowing difficulty", "sd"),
        "CHEST_PAIN": yn("Chest pain", "cp"),
    }

    st.markdown("<br>", unsafe_allow_html=True)
    threshold = threshold_default
    predict = st.button("⚡ RUN PREDICTION")

tab_predict, tab_perf, tab_data = st.tabs(
    ["🔮 Prediction", "📊 Model performance", "📋 Dataset & EDA"]
)

with tab_predict:
    if predict:
        row = pd.DataFrame(
            [{**{"GENDER": 1 if gender == "Male" else 0, "AGE": age}, **answers}]
        )
        row["SYMPTOM_COUNT"] = row[SYMPTOMS].sum(axis=1)
        row = row[FEATURES]

        probability = float(model.predict_proba(row)[0, 1])
        count = int(row["SYMPTOM_COUNT"].iloc[0])
        no_symptoms = count == 0
        outside_range = count == 1
        display = 0.02 if no_symptoms else probability
        flagged = not no_symptoms and probability >= threshold
        contribution = shap_contributions(row).sort_values(key=np.abs, ascending=False)

        left, right = st.columns([3, 2], gap="large")
        with left:
            if no_symptoms:
                st.markdown(
                    f"<div class='result low'><div class='lbl' style='color:#00c9a7'>LOW RISK</div>"
                    f"<div class='sub'>No symptoms reported — probability <strong>&lt;5%</strong>"
                    f"<br><span style='font-size:.78rem'>The survey covers 2–12 symptoms, so this "
                    f"is a low-risk floor, not a model score.</span></div></div>",
                    unsafe_allow_html=True,
                )
            elif outside_range:
                st.markdown(
                    f"<div class='result' style='background:linear-gradient(135deg,#3a2a05,#5c4408);"
                    f"border:1px solid #f4a261'>"
                    f"<div class='lbl' style='color:#f4a261'>OUTSIDE TRAINING RANGE</div>"
                    f"<div class='sub'>The survey only contains patients with 2–12 symptoms, "
                    f"so a score for <strong>{count}</strong> symptom is not comparable. "
                    f"Raw model score: {probability * 100:.1f}% (not reliable).</div></div>",
                    unsafe_allow_html=True,
                )
            else:
                cls = "high" if flagged else "low"
                colour = "#e63946" if flagged else "#00c9a7"
                label = "HIGH RISK DETECTED" if flagged else "LOW RISK"
                st.markdown(
                    f"<div class='result {cls}'><div class='lbl' style='color:{colour}'>{label}</div>"
                    f"<div class='sub'>Cancer probability — <strong>{probability * 100:.1f}%</strong>"
                    f"<br>decision threshold = {threshold:.2f}</div></div>",
                    unsafe_allow_html=True,
                )

            if no_symptoms:
                colour = "#00c9a7"
            elif outside_range:
                colour = "#f4a261"
            else:
                colour = "#e63946" if flagged else "#00c9a7"
            st.markdown(
                f"""
<div style="background:#161b25;border:1px solid #2a3347;border-radius:10px;
            padding:14px 18px;margin-top:14px">
  <div style="display:flex;justify-content:space-between;font-size:.75rem;color:#6a7d96;
              font-weight:700;text-transform:uppercase">
    <span>Risk level</span><span style="color:{colour}">{display * 100:.1f}%</span></div>
  <div style="background:#1e2535;border-radius:6px;height:12px;margin-top:8px;overflow:hidden">
    <div style="width:{display * 100:.0f}%;height:100%;background:{colour}"></div></div>
</div>""",
                unsafe_allow_html=True,
            )

        with right:
            st.markdown("<div class='sec'>Why this result</div>", unsafe_allow_html=True)
            for feature, value in contribution.head(5).items():
                direction = "up" if value > 0 else "down"
                effect = "increased risk" if value > 0 else "reduced risk"
                st.markdown(
                    f"<div class='factor'><span class='name'>{feature.replace('_', ' ').title()}</span>"
                    f"<span class='pill {direction}'>{effect} · {value:+.3f}</span></div>",
                    unsafe_allow_html=True,
                )
            st.caption(
                "SHAP values show how much each input moved this prediction away from the "
                "dataset average. Note that 86% of the survey's patients had cancer, so the "
                "baseline is already high — a negative value means 'less risky than average', "
                "not 'safe'."
            )

        c1, c2, c3 = st.columns(3)
        for column, title, value in [
            (c1, "P(No cancer)", f"{(1 - display) * 100:.1f}%"),
            (c2, "P(Cancer)", f"{display * 100:.1f}%"),
            (c3, "Symptoms reported", f"{int(row['SYMPTOM_COUNT'].iloc[0])} / 13"),
        ]:
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{value}</div></div>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            "<div style='background:#161b25;border:1px dashed #2a3347;border-radius:14px;"
            "padding:44px;text-align:center;color:#6a7d96'>"
            "<div style='font-size:3rem'>🔬</div>"
            "<div style='font-family:Bebas Neue;font-size:1.3rem;letter-spacing:.1em;"
            "color:#dce6f0;margin-top:8px'>Ready for analysis</div>"
            "<div style='font-size:.85rem;margin-top:8px'>Fill the survey on the left and "
            "press <strong>Run prediction</strong></div></div>",
            unsafe_allow_html=True,
        )

with tab_perf:
    sub_cv, sub_test, sub_ablation, sub_diag = st.tabs(
        ["Cross-validation", "Hold-out test", "Balancing ablation", "Diagnostics"]
    )
    comparison = metrics["model_comparison_cv"]
    rf_cv = comparison["Random Forest"]

    with sub_cv:
        for column, title, value in zip(
            st.columns(5),
            ["CV Accuracy", "CV F1", "CV Recall", "CV ROC-AUC", "CV AUC std"],
            [
                rf_cv["accuracy"]["mean"], rf_cv["f1"]["mean"], rf_cv["recall"]["mean"],
                rf_cv["roc_auc"]["mean"], rf_cv["roc_auc"]["std"],
            ],
        ):
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{value * 100:.1f}%</div></div>",
                unsafe_allow_html=True,
            )
        st.caption(
            "Mean of 10 stratified folds on the cleaned dataset. "
            "The 42-patient hold-out set is reported in the next tab."
        )

        st.markdown("<div class='sec'>Model comparison</div>", unsafe_allow_html=True)
        table = pd.DataFrame(
            {
                name: {
                    "AUC": f"{v['roc_auc']['mean']:.3f} ± {v['roc_auc']['std']:.3f}",
                    "F1": f"{v['f1']['mean']:.3f}",
                    "Recall": f"{v['recall']['mean']:.3f}",
                    "Accuracy": f"{v['accuracy']['mean']:.3f}",
                }
                for name, v in comparison.items()
            }
        ).T
        st.dataframe(table, width="stretch")
        st.caption(
            f"A model that always predicts 'cancer' scores "
            f"{metrics['baseline_dummy_accuracy'] * 100:.1f}% accuracy — "
            "which is why accuracy alone is misleading on this dataset."
        )

    with sub_test:
        test = metrics["test_at_best_f1"]
        for column, title, key in zip(
            st.columns(6),
            ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC-AUC"],
            ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc"],
        ):
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{test[key] * 100:.1f}%</div></div>",
                unsafe_allow_html=True,
            )
        st.caption(
            f"Threshold {test['threshold']:.2f} was chosen on the validation split. "
            f"Confusion matrix: {test['tp']} TP, {test['fp']} FP, {test['fn']} FN, {test['tn']} TN."
        )
        if (ASSETS / "cm.png").exists():
            st.markdown("<div class='sec'>Confusion matrix</div>", unsafe_allow_html=True)
            st.image(str(ASSETS / "cm.png"), width="stretch")

    with sub_ablation:
        st.markdown("<div class='sec'>Resampling inside each CV fold</div>",
                    unsafe_allow_html=True)
        ablation = pd.DataFrame(
            {
                name: {
                    "AUC": f"{v['roc_auc']['mean']:.3f}",
                    "F1": f"{v['f1']['mean']:.3f}",
                    "Recall": f"{v['recall']['mean']:.3f}",
                }
                for name, v in metrics["balancing_ablation_cv"].items()
            }
        ).T
        st.dataframe(ablation, width="stretch")
        st.caption(
            f"Selected strategy: **{metrics['balancing_strategy_selected']}**. "
            "Resampling did not beat plain training, so the imbalance is handled "
            "through threshold selection instead."
        )
        st.markdown(
            "<div style='background:#1e2535;border:1px solid #2a3347;border-radius:10px;"
            "padding:14px 18px;font-size:.88rem'>"
            f"The decision threshold is fixed at <strong>{threshold_default:.2f}</strong>, tuned "
            "on the validation split for the best F1. Lowering it in a clinical setting would "
            "increase recall at the cost of more false alarms; it was never tuned on the test set."
            "</div>",
            unsafe_allow_html=True,
        )

    with sub_diag:
        diag_left, diag_right = st.columns(2, gap="large")
        for column, name, title in [
            (diag_left, "roc_pr.png", "ROC and precision-recall curves"),
            (diag_right, "calibration.png", "Calibration on the validation split"),
        ]:
            if (ASSETS / name).exists():
                column.markdown(f"**{title}**")
                column.image(str(ASSETS / name), width="stretch")

        shap_left, shap_right = st.columns(2, gap="large")
        for column, name, title in [
            (shap_left, "shap_beeswarm.png", "SHAP — per-patient impact"),
            (shap_right, "shap_bar.png", "SHAP — global importance"),
        ]:
            if (ASSETS / name).exists():
                column.markdown(f"**{title}**")
                column.image(str(ASSETS / name), width="stretch")

with tab_data:
    dataset = metrics["dataset"]
    cols = st.columns(4)
    for column, title, value in [
        (cols[0], "Raw records", dataset["raw_rows"]),
        (cols[1], "After de-duplication", dataset["clean_rows"]),
        (cols[2], "Cancer cases", dataset["class_balance"].get("1", 0)),
        (cols[3], "No-cancer cases", dataset["class_balance"].get("0", 0)),
    ]:
        column.markdown(
            f"<div class='kpi'><div class='lbl'>{title}</div>"
            f"<div class='val'>{value}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div style="background:#1e2535;border:1px solid #2a3347;border-radius:10px;
            padding:14px 18px;margin:16px 0;font-size:.9rem">
<strong>Key finding:</strong> the target is almost a function of how many symptoms a patient
reports. That is a property of this public survey, not of the model — and it is why a single
symptom count predicts nearly as well as the full feature set.
</div>
""",
        unsafe_allow_html=True,
    )

    eda_left, eda_right = st.columns(2, gap="large")
    for column, name, title in [
        (eda_left, "eda_class.png", "Class distribution"),
        (eda_right, "eda_symptom_count.png", "Symptoms reported vs. diagnosis"),
    ]:
        if (ASSETS / name).exists():
            column.image(str(ASSETS / name), caption=title, width="stretch")

    st.markdown("**Encoded dataset**")
    st.dataframe(
        pd.read_csv(ROOT / "survey_lung_cancer.csv").drop_duplicates(),
        width="stretch",
        height=320,
    )
