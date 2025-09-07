# app.py
import streamlit as st
import pandas as pd
import joblib
# Load model + preprocessor
preprocessor = joblib.load("preprocessor.pkl")
clf = joblib.load("baseline_model.pkl")
final_features = joblib.load("final_features.pkl")  # load from file

st.title("🦴 Osteoporosis Risk Prediction App")

with st.form("risk_form"):
    # Numerical
    age = st.number_input("Age", min_value=18, max_value=100, value=50)
    
    calcium_in = st.selectbox("Calcium Intake", ["Low", "Adequate", "High"])

    # Binary (Yes/No converted later)
    fhistory = st.selectbox("Family History of Osteoporosis", ["No", "Yes"])
    fractures = st.selectbox("Previous Fractures", ["No", "Yes"])

    # Categorical from dataset
    weight = st.selectbox("Weight", ["Underweight", "Normal", "Overweight"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    hormone = st.selectbox("Hormone", ["Normal", "Postmenopausal"])
    race = st.selectbox("Race", ["Asian", "Caucasian", "African American"])
    activity = st.selectbox("Activity Level", ["Sedentary", "Moderate", "Active"])
    smoking = st.selectbox("Smoking Status", ["No", "Yes"])
    med_condition = st.selectbox("Medical Condition", ["None", "Rheumatoid Arthritis", "Hyperthyroidism"])
    medications = st.selectbox("Medications", ["None", "Corticosteroids"])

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
