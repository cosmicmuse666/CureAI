# app.py
import streamlit as st
import pandas as pd
import joblib

# Load model + preprocessor
preprocessor = joblib.load("preprocessor.pkl")
clf = joblib.load("baseline_model.pkl")
final_features = [...]  # must be saved from training

st.title("🦴 Osteoporosis Risk Prediction App")

with st.form("risk_form"):
    # Numerical
    age = st.number_input("Age", min_value=18, max_value=100, value=50)
    
    calcium_in = st.number_input("Calcium Intake (mg/day)", min_value=0, max_value=3000, value=800)

    # Binary (Yes/No converted later)
    
    fhistory = st.selectbox("Family History of Osteoporosis", ["Yes", "No"])
    fractures = st.selectbox("Previous Fractures", ["Yes", "No"])

    # Categorical from dataset
    weight = st.selectbox("Weight",["Underweight", "Normal", "Overweight"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    hormone = st.selectbox("Hormone","Normal", "Postmenopausal")
    race = st.selectbox("Race", ["Asian", "Caucasian"," African American"])
    activity = st.selectbox("Activity Level", ["Active", "Sedentary"])
    smoking = st.selectbox("Smoking Status", ["Yes", "No"])
    med_condition = st.selectbox("Medical Condition", ["None", "Rheumatoid Arthritis", "Diabetes", "Other"])
    medications = st.selectbox("Medications", ["None", "Corticosteroids", "HRT", "Other"])

    submit = st.form_submit_button("Predict")

if submit:
    # Build patient dict
    patient_dict = {
        "Age": age,
        "Weight": weight,
        "CalciumIn": calcium_in,
        "Hormone": hormone,
        "FHistory": fhistory,
        "Fractures": fractures,
        "Gender": gender,
        "Race": race,
        "Activity": activity,
        "Smoking": smoking,
        "MedCondition": med_condition,
        "Medications": medications
    }

    # Convert to DataFrame
    patient_df = pd.DataFrame([patient_dict])

    # Transform with preprocessor
    processed = pd.DataFrame(preprocessor.transform(patient_df), columns=final_features)

    # Predict
    prob = clf.predict_proba(processed)[:, 1][0]
    pred = "🟥 High Risk" if prob > 0.5 else "🟩 Low Risk"

    st.subheader("Prediction Result")
    st.write(f"**{pred}** (Probability: {prob:.2f})")
