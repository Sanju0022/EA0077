"""Shared helpers used by every page of the Streamlit dashboard."""
import json
import joblib
import pandas as pd
import streamlit as st

DATA_PATH = "artifacts/scored_employees.csv"
RESULTS_PATH = "artifacts/model_results.json"
FEATURE_IMPORTANCE_BEST = "artifacts/feature_importance_best.csv"
FEATURE_IMPORTANCE_RF = "artifacts/feature_importance_rf.csv"
CLUSTER_PROFILES = "artifacts/cluster_profiles.csv"
BEST_MODEL_PATH = "artifacts/best_model.joblib"
ALL_MODELS_PATH = "artifacts/all_models.joblib"
SCHEMA_PATH = "artifacts/feature_schema.joblib"

PRIMARY = "#5B4FE9"
DANGER = "#E9536B"
WARN = "#F0A54A"
SAFE = "#3FBF7F"
MUTED = "#8A8FA3"

RISK_COLORS = {"High Risk": DANGER, "Medium Risk": WARN, "Low Risk": SAFE}
CRIT_COLORS = {"Critical / Hard to Replace": "#C7458B", "Important": "#5B4FE9", "Standard": MUTED}


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


@st.cache_data
def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_importance(best=True):
    path = FEATURE_IMPORTANCE_BEST if best else FEATURE_IMPORTANCE_RF
    return pd.read_csv(path)


@st.cache_data
def load_cluster_profiles():
    return pd.read_csv(CLUSTER_PROFILES)


@st.cache_resource
def load_best_model():
    return joblib.load(BEST_MODEL_PATH)


@st.cache_resource
def load_all_models():
    return joblib.load(ALL_MODELS_PATH)


@st.cache_resource
def load_schema():
    return joblib.load(SCHEMA_PATH)


def kpi_card(label, value, help_text=None, delta=None):
    st.metric(label, value, delta=delta, help=help_text)


def readable_feature(name: str) -> str:
    """Turn 'OverTime_Yes' into 'OverTime = Yes' for chart labels."""
    for cat in ["BusinessTravel_", "Department_", "EducationField_", "Gender_",
                "JobRole_", "MaritalStatus_", "OverTime_"]:
        if name.startswith(cat):
            return f"{cat[:-1]} = {name[len(cat):]}"
    return name


def inject_css():
    st.markdown("""
    <style>
    .stMetric {
        background: rgba(91, 79, 233, 0.06);
        border: 1px solid rgba(91, 79, 233, 0.15);
        border-radius: 12px;
        padding: 14px 16px 6px 16px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    .risk-pill {
        display:inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; color: white;
    }
    </style>
    """, unsafe_allow_html=True)


def risk_pill_html(label, color):
    return f'<span class="risk-pill" style="background:{color}">{label}</span>'
