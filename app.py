import os
import textwrap

import numpy as np
import streamlit as st

from ckd_pipeline import load_model, encode_user_input


st.set_page_config(
    page_title="CKD Predictor",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom style
st.markdown(
    """
    <style>
    .ckd-hero {
        background: radial-gradient(1000px 600px at 10% 0%, rgba(16,185,129,0.25), transparent 60%),
                    radial-gradient(800px 500px at 90% 10%, rgba(59,130,246,0.18), transparent 60%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 28px 28px 18px 28px;
        margin-bottom: 18px;
    }
    .ckd-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 16px;
    }
    .ckd-accent { color: #10B981; }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero_section():
    st.markdown("<div class='ckd-hero'>", unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.title("Chronic Kidney Disease Predictor")
        st.markdown(
            """
            Enter clinical details to estimate CKD risk. This tool uses a trained machine learning model; it does not replace professional medical advice.
            """
        )
    with right:
        st.metric("Model", "Random Forest Classifier")
        try:
            import json
            with open("feature_names.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
            st.metric("Test Accuracy", f"{meta.get('test_accuracy', 0):.2%}")
        except Exception:
            st.metric("Test Accuracy", "—")
    st.markdown("</div>", unsafe_allow_html=True)


def kidney_info():
    with st.expander("Learn about kidneys and CKD"):
        st.markdown(
            textwrap.dedent(
                """
                - Kidneys filter waste and balance fluids and electrolytes.
                - CKD is a gradual loss of kidney function. Early detection can slow progression.
                - Key risk factors: hypertension, diabetes, cardiovascular disease, family history, and age.
                - Typical warning signs: swelling (edema), fatigue, changes in urination, high blood pressure.
                - Lifestyle tips: control blood pressure and glucose, reduce salt, stay hydrated, avoid NSAID overuse.
                """
            )
        )


def input_form(columns):
    defaults = {
        "age": 45,
        "blood_pressure": 80,
        "specific_gravity": 1.015,
        "albumin": 0,
        "sugar": 0,
        "red_blood_cells": "normal",
        "pus_cell": "normal",
        "pus_cell_clumps": "notpresent",
        "bacteria": "notpresent",
        "blood_glucose_random": 100,
        "blood_urea": 30,
        "serum_creatinine": 1.0,
        "sodium": 135,
        "potassium": 4.5,
        "hemoglobin": 15.0,
        "packed_cell_volume": 40.0,
        "white_blood_cell_count": 8000.0,
        "red_blood_cell_count": 5.0,
        "hypertension": "no",
        "diabetes_mellitus": "no",
        "coronary_artery_disease": "no",
        "appetite": "good",
        "pedal_edema": "no",
        "anemia": "no",
    }

    with st.form("ckd-input"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("<div class='ckd-card'>", unsafe_allow_html=True)
            age = st.number_input("Age (years)", min_value=0, max_value=120, value=defaults["age"])
            blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=40, max_value=220, value=defaults["blood_pressure"])
            specific_gravity = st.number_input("Specific Gravity", min_value=1.0, max_value=1.03, value=defaults["specific_gravity"], step=0.001, format="%.3f")
            albumin = st.number_input("Albumin (0–5)", min_value=0, max_value=5, value=defaults["albumin"])
            sugar = st.number_input("Sugar (0–5)", min_value=0, max_value=5, value=defaults["sugar"])
            hemoglobin = st.number_input("Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, value=defaults["hemoglobin"], step=0.1)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown("<div class='ckd-card'>", unsafe_allow_html=True)
            blood_glucose_random = st.number_input("Blood Glucose Random (mg/dL)", min_value=50, max_value=500, value=defaults["blood_glucose_random"])
            blood_urea = st.number_input("Blood Urea (mg/dL)", min_value=5, max_value=300, value=defaults["blood_urea"])
            serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", min_value=0.3, max_value=15.0, value=defaults["serum_creatinine"], step=0.1)
            sodium = st.number_input("Sodium (mEq/L)", min_value=120, max_value=170, value=defaults["sodium"])
            potassium = st.number_input("Potassium (mEq/L)", min_value=2.5, max_value=7.0, value=defaults["potassium"], step=0.1)
            packed_cell_volume = st.number_input("Packed Cell Volume (%)", min_value=10.0, max_value=60.0, value=defaults["packed_cell_volume"], step=1.0)
            st.markdown("</div>", unsafe_allow_html=True)

        with c3:
            st.markdown("<div class='ckd-card'>", unsafe_allow_html=True)
            white_blood_cell_count = st.number_input("WBC Count (/cmm)", min_value=2000.0, max_value=20000.0, value=defaults["white_blood_cell_count"], step=100.0)
            red_blood_cell_count = st.number_input("RBC Count (/cmm)", min_value=2.0, max_value=10.0, value=defaults["red_blood_cell_count"], step=0.1)
            red_blood_cells = st.selectbox("Red Blood Cells", ["normal", "abnormal"], index=0)
            pus_cell = st.selectbox("Pus Cell", ["normal", "abnormal"], index=0)
            pus_cell_clumps = st.selectbox("Pus Cell Clumps", ["notpresent", "present"], index=0)
            bacteria = st.selectbox("Bacteria", ["notpresent", "present"], index=0)
            hypertension = st.selectbox("Hypertension", ["no", "yes"], index=0)
            diabetes_mellitus = st.selectbox("Diabetes Mellitus", ["no", "yes"], index=0)
            coronary_artery_disease = st.selectbox("Coronary Artery Disease", ["no", "yes"], index=0)
            appetite = st.selectbox("Appetite", ["good", "poor"], index=0)
            pedal_edema = st.selectbox("Pedal Edema", ["no", "yes"], index=0)
            anemia = st.selectbox("Anemia", ["no", "yes"], index=0)
            st.markdown("</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("Predict CKD", use_container_width=True)

    features = {
        "age": age,
        "blood_pressure": blood_pressure,
        "specific_gravity": specific_gravity,
        "albumin": albumin,
        "sugar": sugar,
        "red_blood_cells": red_blood_cells,
        "pus_cell": pus_cell,
        "pus_cell_clumps": pus_cell_clumps,
        "bacteria": bacteria,
        "blood_glucose_random": blood_glucose_random,
        "blood_urea": blood_urea,
        "serum_creatinine": serum_creatinine,
        "sodium": sodium,
        "potassium": potassium,
        "hemoglobin": hemoglobin,
        "packed_cell_volume": packed_cell_volume,
        "white_blood_cell_count": white_blood_cell_count,
        "red_blood_cell_count": red_blood_cell_count,
        "hypertension": hypertension,
        "diabetes_mellitus": diabetes_mellitus,
        "coronary_artery_disease": coronary_artery_disease,
        "appetite": appetite,
        "pedal_edema": pedal_edema,
        "anemia": anemia,
    }

    return submitted, features


def main():
    hero_section()
    kidney_info()

    try:
        model, columns = load_model()
    except Exception as e:
        st.error(f"Failed to load or train model: {e}")
        return

    submitted, features = input_form(columns)

    if submitted:
        try:
            row = encode_user_input(features, columns)
            pred = model.predict(row)[0]
            proba = getattr(model, "predict_proba", None)
            conf = None
            if callable(proba):
                p = proba(row)[0]
                conf = float(np.max(p))

            result = "CKD Negative" if pred == 0 else "CKD Positive"
            color = "#ef4444" if pred == 1 else "#22c55e"
            st.markdown(f"<h3 style='color:{color}'>{result}</h3>", unsafe_allow_html=True)
            if conf is not None:
                st.caption(f"Confidence: {conf:.2%}")

            with st.expander("Entered values"):
                st.json(features)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.markdown("---")
    st.caption("This tool is for educational purposes and is not medical advice.")


if __name__ == "__main__":
    main()


