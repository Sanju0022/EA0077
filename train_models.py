"""
train_models.py
================
Employee Attrition — full training pipeline.

What this script does (all from the real EA.csv, nothing invented):
1. Loads and cleans data (drops constant columns that carry zero information).
2. Engineers two business-facing scores used later in the dashboard:
      - CriticalityScore  -> how hard/costly this employee would be to replace
      - (Attrition probability is produced by the trained model, not hand-waved)
3. Splits the data 80/20 with STRATIFICATION on the target, so the class
   balance (Yes/No) is preserved identically in train and test -> no sampling bias.
4. Trains 5 different classifiers inside a Pipeline that:
      - one-hot encodes categoricals + scales numerics
      - applies SMOTE to the TRAINING fold only (never touches test data,
        which would leak information and fake the scores)
   Models: Logistic Regression, Random Forest, Gradient Boosting,
           K-Nearest Neighbors, Decision Tree.
5. Evaluates every model on the untouched 20% test set: accuracy, precision,
   recall, F1, ROC-AUC, and the full confusion matrix.
6. Picks the best model by F1-score on the minority ("Yes"/leaver) class,
   since plain accuracy is misleading on an imbalanced dataset like this one.
7. Runs KMeans clustering (unsupervised, no target used) to segment employees
   into behavioural personas for the "why are they leaving" narrative.
8. Scores every employee in the full dataset with the winning model, joins
   the criticality score and cluster label, and saves everything the
   Streamlit app needs so the app never has to retrain on every run.

Run:  python train_models.py
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------------------
df = pd.read_csv("data/EA.csv")

# These 3 columns are constant across every single row in this dataset
# (verified: EmployeeCount==1, Over18=='Y', StandardHours==80 for all 1470 rows)
# -> zero predictive information, so they're dropped rather than hallucinating meaning.
CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"]
df = df.drop(columns=[c for c in CONSTANT_COLS if c in df.columns])

df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

ID_COL = "EmployeeNumber"
TARGET = "Attrition"

CATEGORICAL = ["BusinessTravel", "Department", "EducationField", "Gender",
               "JobRole", "MaritalStatus", "OverTime"]
NUMERIC = [c for c in df.columns if c not in CATEGORICAL + [TARGET, ID_COL]]

print(f"Rows: {len(df)} | Attrition rate: {df[TARGET].mean()*100:.2f}%")
print(f"Numeric features ({len(NUMERIC)}): {NUMERIC}")
print(f"Categorical features ({len(CATEGORICAL)}): {CATEGORICAL}")

# ---------------------------------------------------------------------------
# 2. Engineered business scores (rule-based, transparent, not a black box)
# ---------------------------------------------------------------------------
def z(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)

# Scarcity: how rare is this exact (JobRole, JobLevel) combination in the company?
# Rarer combination -> harder to backfill quickly -> more "irreplaceable".
combo_counts = df.groupby(["JobRole", "JobLevel"])[ID_COL].transform("count")
scarcity = 1 / combo_counts
scarcity_z = z(scarcity)

criticality_raw = (
    0.28 * z(df["JobLevel"]) +
    0.22 * z(df["TotalWorkingYears"]) +
    0.18 * z(df["YearsInCurrentRole"]) +
    0.12 * z(df["PerformanceRating"]) +
    0.10 * z(df["JobInvolvement"]) +
    0.10 * scarcity_z
)
# Rescale to an intuitive 0-100 "how costly to lose" score
crit_min, crit_max = criticality_raw.min(), criticality_raw.max()
df["CriticalityScore"] = ((criticality_raw - crit_min) / (crit_max - crit_min) * 100).round(1)

def crit_band(v):
    if v >= 70: return "Critical / Hard to Replace"
    if v >= 40: return "Important"
    return "Standard"
df["CriticalityBand"] = df["CriticalityScore"].apply(crit_band)

# ---------------------------------------------------------------------------
# 3. Stratified 80/20 split (identical class ratio in both folds -> unbiased)
# ---------------------------------------------------------------------------
X = df[NUMERIC + CATEGORICAL]
y = df[TARGET]

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print(f"\nTrain size: {len(X_train)}  (attrition rate {y_train.mean()*100:.2f}%)")
print(f"Test size:  {len(X_test)}  (attrition rate {y_test.mean()*100:.2f}%)")

# ---------------------------------------------------------------------------
# 4. Preprocessing + models, each wrapped with SMOTE fit on TRAIN fold only
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])

model_defs = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=8, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
}

results = {}
fitted_pipelines = {}

for name, clf in model_defs.items():
    pipe = ImbPipeline(steps=[
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, target_names=["No", "Yes"], output_dict=True)

    results[name] = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_yes": round(precision_score(y_test, y_pred), 4),
        "recall_yes": round(recall_score(y_test, y_pred), 4),
        "f1_yes": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": cm,   # rows=actual [No,Yes], cols=predicted [No,Yes]
        "classification_report": report,
    }
    fitted_pipelines[name] = pipe
    print(f"{name:22s} | F1(Yes)={results[name]['f1_yes']:.3f} "
          f"| ROC-AUC={results[name]['roc_auc']:.3f} | Acc={results[name]['accuracy']:.3f}")

# Best model = highest F1 on the minority class (attrition = Yes)
best_model_name = max(results, key=lambda k: results[k]["f1_yes"])
best_pipeline = fitted_pipelines[best_model_name]
print(f"\nBest model selected: {best_model_name}")

# ---------------------------------------------------------------------------
# 5. Feature importance / drivers of attrition (for the "why" narrative)
# ---------------------------------------------------------------------------
feature_names = (
    NUMERIC +
    list(best_pipeline.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
)

importance_rows = []
best_clf = best_pipeline.named_steps["clf"]
if hasattr(best_clf, "feature_importances_"):
    importances = best_clf.feature_importances_
    for f, imp in zip(feature_names, importances):
        importance_rows.append({"feature": f, "importance": float(imp)})
elif hasattr(best_clf, "coef_"):
    coefs = best_clf.coef_[0]
    for f, c in zip(feature_names, coefs):
        importance_rows.append({"feature": f, "importance": float(abs(c))})

importance_df = pd.DataFrame(importance_rows).sort_values("importance", ascending=False).reset_index(drop=True)

# Also compute RF importances specifically (always useful even if RF isn't "best")
rf_pipeline = fitted_pipelines["Random Forest"]
rf_clf = rf_pipeline.named_steps["clf"]
rf_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_clf.feature_importances_
}).sort_values("importance", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 6. Score EVERY employee with the winning model (full dataset)
# ---------------------------------------------------------------------------
df["AttritionProbability"] = (best_pipeline.predict_proba(X)[:, 1] * 100).round(1)
df["PredictedAttrition"] = np.where(df["AttritionProbability"] >= 50, "Yes", "No")
df["DataSplit"] = "Train"
df.loc[idx_test, "DataSplit"] = "Test"

def risk_band(p):
    if p >= 60: return "High Risk"
    if p >= 30: return "Medium Risk"
    return "Low Risk"
df["RiskBand"] = df["AttritionProbability"].apply(risk_band)

# Retention priority = probability of leaving weighted by how costly they'd be to lose
df["RetentionPriorityScore"] = (
    (df["AttritionProbability"] / 100) * df["CriticalityScore"]
).round(1)

# ---------------------------------------------------------------------------
# 7. Clustering — unsupervised employee personas (why groups leave, in their words)
# ---------------------------------------------------------------------------
cluster_features = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
                     "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
                     "DistanceFromHome", "NumCompaniesWorked", "YearsSinceLastPromotion",
                     "OverTime_num"]
df["OverTime_num"] = (df["OverTime"] == "Yes").astype(int)

scaler_cluster = StandardScaler()
X_cluster = scaler_cluster.fit_transform(df[cluster_features])

kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_cluster)

pca = PCA(n_components=2, random_state=RANDOM_STATE)
pca_coords = pca.fit_transform(X_cluster)
df["PCA1"], df["PCA2"] = pca_coords[:, 0], pca_coords[:, 1]

# Auto-name clusters based on their profile relative to the overall population
cluster_summary = df.groupby("Cluster")[cluster_features + ["AttritionProbability"]].mean()
overall_mean = df[cluster_features].mean()

cluster_names = {}
for c in cluster_summary.index:
    row = cluster_summary.loc[c]
    tags = []
    if row["OverTime_num"] > overall_mean["OverTime_num"] + 0.1: tags.append("frequent overtime")
    if row["JobSatisfaction"] < overall_mean["JobSatisfaction"] - 0.15: tags.append("low satisfaction")
    if row["YearsAtCompany"] < overall_mean["YearsAtCompany"] - 1: tags.append("early tenure")
    if row["YearsAtCompany"] > overall_mean["YearsAtCompany"] + 1: tags.append("veteran")
    if row["MonthlyIncome"] < overall_mean["MonthlyIncome"] - 500: tags.append("lower pay")
    if row["WorkLifeBalance"] < overall_mean["WorkLifeBalance"] - 0.15: tags.append("poor work-life balance")
    if row["NumCompaniesWorked"] > overall_mean["NumCompaniesWorked"] + 0.5: tags.append("job hopper history")
    if not tags:
        tags.append("stable / balanced profile")
    cluster_names[c] = ", ".join(tags[:3]).capitalize()

df["ClusterLabel"] = df["Cluster"].map(cluster_names)

cluster_profile_out = cluster_summary.copy()
cluster_profile_out["ClusterLabel"] = cluster_profile_out.index.map(cluster_names)
cluster_profile_out["EmployeeCount"] = df["Cluster"].value_counts().sort_index()

# ---------------------------------------------------------------------------
# 8. Save everything the Streamlit app needs
# ---------------------------------------------------------------------------
joblib.dump(best_pipeline, "artifacts/best_model.joblib")
joblib.dump(fitted_pipelines, "artifacts/all_models.joblib")
joblib.dump({"numeric": NUMERIC, "categorical": CATEGORICAL, "feature_names": feature_names},
            "artifacts/feature_schema.joblib")

with open("artifacts/model_results.json", "w") as f:
    json.dump({
        "results": results,
        "best_model_name": best_model_name,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_attrition_rate": round(float(y_train.mean()) * 100, 2),
        "test_attrition_rate": round(float(y_test.mean()) * 100, 2),
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
    }, f, indent=2)

importance_df.to_csv("artifacts/feature_importance_best.csv", index=False)
rf_importance_df.to_csv("artifacts/feature_importance_rf.csv", index=False)
cluster_profile_out.to_csv("artifacts/cluster_profiles.csv")
df.to_csv("artifacts/scored_employees.csv", index=False)

print("\nSaved artifacts to ./artifacts/")
print("Done.")
