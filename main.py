import pandas as pd
import streamlit as st
import numpy as np
import shap
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


@st.cache_resource
def train_model():

    data=pd.read_csv("recruitment_data.csv")

    y=data["HiringDecision"].astype(int)
    X=data[["Age","Gender","EducationLevel","ExperienceYears","PreviousCompanies","DistanceFromCompany","InterviewScore","SkillScore","PersonalityScore","RecruitmentStrategy"]]

    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

    model=xgb.XGBClassifier(eval_metric="logloss",random_state=42,use_label_encoder=False)
    model.fit(X_train,y_train)

    hiring_rate = y.mean()


    return model, X_train,hiring_rate

model,X_background,hiring_rate=train_model()

explainer=shap.Explainer(model.predict,X_background)

st.sidebar.header("🧑 Candidate Details")

age = st.sidebar.number_input("Age", 20, 50, 40)
gender = st.sidebar.selectbox("Gender (locked)", [0, 1])
education = st.sidebar.number_input("Education Level", 1, 3, 2)   #bachelor(type1) , bachelor(type2), masters
experience = st.sidebar.number_input("Experience Years", 0, 30, 2)
prev_companies = st.sidebar.number_input("Previous Companies", 0, 10, 1)
distance = st.sidebar.number_input("Distance From Company (km)", 0, 100, 10)
interview = st.sidebar.slider("Interview Score", 0.0, 100.0, 50.0)
skill = st.sidebar.slider("Skill Score", 0.0, 100.0, 50.0)
personality = st.sidebar.slider("Personality Score", 0.0, 100.0, 50.0)
strategy = st.sidebar.number_input("Recruitment Strategy", 0, 3, 1)


input_df = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "EducationLevel": education,
    "ExperienceYears": experience,
    "PreviousCompanies": prev_companies,
    "DistanceFromCompany": distance,
    "InterviewScore": interview,
    "SkillScore": skill,
    "PersonalityScore": personality,
    "RecruitmentStrategy": strategy
}])


proba = model.predict_proba(input_df)[0][1]

threshold = st.sidebar.slider(
    "Hiring Threshold",
    0.0, 1.0, hiring_rate, step=0.05
)

decision = "HIRED ✅" if proba >= threshold else "REJECTED ❌"

st.subheader("📊 Model Decision")
st.metric("Decision", decision)
st.metric("Selection Probability", f"{proba:.2f}")

st.subheader("🔍 Model Explanation (SHAP)")

shap_values = explainer(input_df)

fig, ax = plt.subplots()
shap.plots.waterfall(shap_values[0],show=False)
st.pyplot(fig)

st.caption(
    "SHAP explains the model's reasoning (correlation-based), "
    "not real-world causal effects."
)

st.subheader("🔄 Causally Valid Counterfactuals")

THRESHOLD = hiring_rate

max_experience = max(0, age - 18)


if decision.startswith("REJECTED"):
    st.subheader("🧭 Minimum Improvements Needed to Get Hired")

    base_df = input_df.copy()
    base_proba = model.predict_proba(base_df)[0][1]

    actionable_features = {
        "InterviewScore": 0.5,
        "SkillScore": 0.5,
        "PersonalityScore": 0.5,
        "ExperienceYears": 1.0
    }

    best_feature = None
    best_cf = None
    best_delta = float("inf")

    for feature, step in actionable_features.items():
        original = base_df[feature].values[0]

        for i in range(1, 200):
            new_value = original + i * step

            # Feasibility constraint
            if feature == "ExperienceYears" and new_value > max_experience:
                break

            cf = base_df.copy()
            cf[feature] = new_value

            proba = model.predict_proba(cf)[0][1]

            if proba >= THRESHOLD:
                delta = new_value - original

                if delta < best_delta:
                    best_delta = delta
                    best_feature = feature
                    best_cf = cf.copy()

                break

    if best_cf is not None:
        final_proba = model.predict_proba(best_cf)[0][1]

        st.markdown("### 🔧 Smallest single change that would flip the decision")

        summary_df = pd.DataFrame({
            "Feature": [best_feature],
            "Current Value": [base_df[best_feature].values[0]],
            "Required Value": [best_cf[best_feature].values[0]],
            "Increase Needed": [best_delta]
        })

        st.table(summary_df)

        st.markdown(
            f"**Selection probability:** `{base_proba:.2f}` → `{final_proba:.2f}`  \n"
            f"**Hiring threshold:** `{THRESHOLD:.2f}`"
        )

        st.caption(
            "The recommendation represents the smallest feasible improvement "
            "to a single controllable attribute. Age, gender, and other fixed "
            "attributes are held constant."
        )
    else:
        st.warning(
            "No single feasible improvement is sufficient to meet the hiring "
            "threshold under current policy constraints."
        )

else:
    st.success(
        f"Candidate already meets the hiring standard "
        f"(threshold = {THRESHOLD:.2f})."
    )

st.subheader("🎛️ What-If Analysis")

what_if_interview = st.slider(
    "Adjust Interview Score",
    0.0, 100.0, interview
)

what_if_df = input_df.copy()
what_if_df["InterviewScore"] = what_if_interview

what_if_proba = model.predict_proba(what_if_df)[0][1]

st.write(f"Updated Selection Probability: **{what_if_proba:.2f}**")
