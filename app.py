import streamlit as st
import plotly.express as px
import pandas as pd
from utils import load_data, load_results, inject_css, PRIMARY, DANGER, WARN, SAFE

st.set_page_config(page_title="Attrition Command Center", page_icon="🧭", layout="wide")
inject_css()

df = load_data()
results = load_results()

st.title("🧭 Employee Attrition — Manager Command Center")
st.caption(
    "⚠️ Demo dataset (IBM HR Analytics sample, 1,470 synthetic employee records) — "
    "for training/demonstration purposes only. Not real employee data."
)

# ---------------------------------------------------------------------------
# Top KPI row
# ---------------------------------------------------------------------------
total_employees = len(df)
actual_attrition_rate = (df["Attrition"] == "Yes").mean() * 100
retention_rate = 100 - actual_attrition_rate
high_risk_count = (df["RiskBand"] == "High Risk").sum()
critical_at_risk = ((df["RiskBand"] == "High Risk") & (df["CriticalityBand"] == "Critical / Hard to Replace")).sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Employees", f"{total_employees:,}")
c2.metric("Historical Attrition Rate", f"{actual_attrition_rate:.1f}%")
c3.metric("Historical Retention Rate", f"{retention_rate:.1f}%")
c4.metric("Predicted High-Risk Employees", f"{high_risk_count:,}",
          help="Model-predicted probability of leaving ≥ 60%")
c5.metric("🚨 Critical Talent at High Risk", f"{critical_at_risk:,}",
          help="High risk of leaving AND flagged as hard-to-replace (senior, tenured, high performing, or in a scarce role)")

st.divider()

col_left, col_right = st.columns([1.3, 1])

with col_left:
    st.subheader("Attrition by Department")
    dept = df.groupby("Department")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
    dept.columns = ["Department", "Attrition Rate (%)"]
    fig = px.bar(dept.sort_values("Attrition Rate (%)", ascending=True), x="Attrition Rate (%)", y="Department",
                 orientation="h", color="Attrition Rate (%)", color_continuous_scale=["#3FBF7F", "#F0A54A", "#E9536B"],
                 text=dept.sort_values("Attrition Rate (%)", ascending=True)["Attrition Rate (%)"].round(1))
    fig.update_layout(showlegend=False, height=280, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(fig, width='stretch')

with col_right:
    st.subheader("Predicted Risk Distribution")
    risk_counts = df["RiskBand"].value_counts().reindex(["High Risk", "Medium Risk", "Low Risk"]).reset_index()
    risk_counts.columns = ["Risk Band", "Count"]
    fig2 = px.pie(risk_counts, names="Risk Band", values="Count", hole=0.55,
                  color="Risk Band", color_discrete_map={"High Risk": DANGER, "Medium Risk": WARN, "Low Risk": SAFE})
    fig2.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig2, width='stretch')

st.divider()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Overtime vs Attrition")
    ot = df.groupby("OverTime")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
    ot.columns = ["OverTime", "Attrition Rate (%)"]
    fig3 = px.bar(ot, x="OverTime", y="Attrition Rate (%)", color="OverTime",
                  color_discrete_sequence=[SAFE, DANGER], text="Attrition Rate (%)")
    fig3.update_traces(texttemplate="%{text:.1f}%")
    fig3.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig3, width='stretch')

with c2:
    st.subheader("Attrition by Job Level")
    jl = df.groupby("JobLevel")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
    jl.columns = ["Job Level", "Attrition Rate (%)"]
    fig4 = px.bar(jl, x="Job Level", y="Attrition Rate (%)", color="Attrition Rate (%)",
                  color_continuous_scale=["#3FBF7F", "#F0A54A", "#E9536B"], text="Attrition Rate (%)")
    fig4.update_traces(texttemplate="%{text:.1f}%")
    fig4.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(fig4, width='stretch')

st.divider()
st.subheader("📌 Navigate the dashboard")
nc1, nc2, nc3, nc4 = st.columns(4)
nc1.info("**📊 Insights**\n\nWhy are people actually leaving? Drivers & correlations.")
nc2.info("**🎯 At-Risk Employees**\n\nManager view: who's at risk, why, and how critical they are.")
nc3.info("**🧩 Employee Personas**\n\nUnsupervised clusters — behavioural groups of leavers.")
nc4.info("**🤖 Model Performance**\n\nConfusion matrices & comparison across 5 classifiers.")
st.info("**🎛️ Retention Simulator** (see left sidebar) — test what-if interventions on any employee and see the retention rate move in real time.")
