
import streamlit as st
import pickle
import numpy as np

with open("model_linreg.pkl", "rb") as f:
    model_lr = pickle.load(f)
with open("scaler_linreg.pkl", "rb") as f:
    scaler_lr = pickle.load(f)
with open("model_nb_smote.pkl", "rb") as f:
    model_nb = pickle.load(f)
with open("scaler_cls.pkl", "rb") as f:
    scaler_nb = pickle.load(f)

st.sidebar.title("Navigasi")
page = st.sidebar.radio("Pilih Halaman", ["Prediksi Glucose (Regresi)", "Klasifikasi Diabetes (Naive Bayes)"])

if page == "Prediksi Glucose (Regresi)":
    st.title("Prediksi Kadar Glucose Pasien")
    st.markdown("Masukkan data klinis pasien untuk memprediksi kadar glukosa.")

    with st.form("form_lr"):
        pregnancies    = st.number_input("Pregnancies", 0, 20, 1)
        blood_pressure = st.number_input("BloodPressure (mmHg)", 0.0, 200.0, 70.0)
        bmi            = st.number_input("BMI", 10.0, 60.0, 25.0)
        hba1c          = st.number_input("HbA1c (%)", 3.0, 15.0, 5.5)
        ldl            = st.number_input("LDL (mg/dL)", 50.0, 300.0, 120.0)
        hdl            = st.number_input("HDL (mg/dL)", 20.0, 100.0, 50.0)
        triglycerides  = st.number_input("Triglycerides (mg/dL)", 50.0, 500.0, 150.0)
        age            = st.number_input("Age", 10, 100, 40)
        waist          = st.number_input("WaistCircumference (cm)", 50.0, 200.0, 85.0)
        hip            = st.number_input("HipCircumference (cm)", 50.0, 200.0, 95.0)
        whr            = st.number_input("WHR", 0.5, 2.0, 0.9)
        family_history = st.selectbox("FamilyHistory", [0, 1])
        diet_type      = st.selectbox("DietType", [0, 1, 2])
        hypertension   = st.selectbox("Hypertension", [0, 1])
        medication_use = st.selectbox("MedicationUse", [0, 1])
        outcome        = st.selectbox("Outcome", [0, 1])
        submitted = st.form_submit_button("Prediksi Glucose")

    if submitted:
        input_data = np.array([[pregnancies, blood_pressure, bmi, hba1c,
                                ldl, hdl, triglycerides, age, waist, hip, whr,
                                family_history, diet_type, hypertension,
                                medication_use, outcome]])
        input_scaled = scaler_lr.transform(input_data)
        pred = model_lr.predict(input_scaled)[0]
        st.success(f"Prediksi Kadar Glucose: {pred:.2f} mg/dL")

else:
    st.title("Klasifikasi Risiko Diabetes Pasien")
    st.markdown("Masukkan data klinis pasien untuk memprediksi status diabetes.")

    with st.form("form_nb"):
        pregnancies    = st.number_input("Pregnancies", 0, 20, 1)
        glucose        = st.number_input("Glucose (mg/dL)", 50.0, 300.0, 100.0)
        blood_pressure = st.number_input("BloodPressure (mmHg)", 0.0, 200.0, 70.0)
        bmi            = st.number_input("BMI", 10.0, 60.0, 25.0)
        hba1c          = st.number_input("HbA1c (%)", 3.0, 15.0, 5.5)
        ldl            = st.number_input("LDL (mg/dL)", 50.0, 300.0, 120.0)
        hdl            = st.number_input("HDL (mg/dL)", 20.0, 100.0, 50.0)
        triglycerides  = st.number_input("Triglycerides (mg/dL)", 50.0, 500.0, 150.0)
        age            = st.number_input("Age", 10, 100, 40)
        waist          = st.number_input("WaistCircumference (cm)", 50.0, 200.0, 85.0)
        hip            = st.number_input("HipCircumference (cm)", 50.0, 200.0, 95.0)
        whr            = st.number_input("WHR", 0.5, 2.0, 0.9)
        family_history = st.selectbox("FamilyHistory", [0, 1])
        diet_type      = st.selectbox("DietType", [0, 1, 2])
        hypertension   = st.selectbox("Hypertension", [0, 1])
        medication_use = st.selectbox("MedicationUse", [0, 1])
        submitted = st.form_submit_button("Klasifikasi")

    if submitted:
        input_data = np.array([[pregnancies, glucose, blood_pressure, bmi, hba1c,
                                ldl, hdl, triglycerides, age, waist, hip, whr,
                                family_history, diet_type, hypertension, medication_use]])
        input_scaled = scaler_nb.transform(input_data)
        pred = model_nb.predict(input_scaled)[0]
        proba = model_nb.predict_proba(input_scaled)[0]
        label = "Diabetes" if pred == 1 else "Non-Diabetes"
        prob_value = proba[1] if pred == 1 else proba[0]
        if pred == 1:
            st.error(f"Hasil Klasifikasi: {label} (Probabilitas: {prob_value:.2%})")
        else:
            st.success(f"Hasil Klasifikasi: {label} (Probabilitas: {prob_value:.2%})")
