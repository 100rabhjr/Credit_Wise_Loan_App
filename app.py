import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="LoanJens", page_icon="🏦", layout="centered")

st.markdown("""
<style>
.stApp {
    background-color: #E8F1FC;
}

[data-testid="stHeader"] {
    background-color: #073B75;
}

h1, h2, h3 {
    color: #073B75;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
}

.stButton > button {
    background-color: #087E8B;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: #F5C451;
    color: #073B75;
}
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "model_bundle.pkl"

@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            "model_bundle.pkl not found. Keep it in the same folder as app.py."
        )
    return joblib.load(BUNDLE_PATH)

st.title("🏦 LoanLens")
st.caption("A machine-learning based loan approval prediction demo.")

try:
    bundle = load_bundle()
    model = bundle["model"]
    scaler = bundle["scaler"]
    ohe = bundle["onehot_encoder"]
    education_classes = list(bundle["education_classes"])
    target_classes = list(bundle["target_classes"])
    feature_names = list(bundle["feature_names"])
except Exception as exc:
    st.error(f"Could not load the saved model bundle: {exc}")
    st.stop()

st.info(
    "Enter applicant information below. This app provides an educational prediction "
    "from the trained model; it is not a real lending decision."
)

with st.form("loan_details"):
    st.subheader("Applicant details")
    c1, c2 = st.columns(2)

    with c1:
        applicant_income = st.number_input("Applicant income", min_value=0.0, value=25000.0, step=500.0)
        coapplicant_income = st.number_input("Co-applicant income", min_value=0.0, value=0.0, step=500.0)
        age = st.number_input("Age", min_value=18.0, max_value=100.0, value=30.0, step=1.0)
        dependents = st.number_input("Dependents", min_value=0.0, max_value=20.0, value=0.0, step=1.0)
        credit_score = st.number_input("Credit score", min_value=0.0, max_value=1000.0, value=650.0, step=1.0)
        existing_loans = st.number_input("Existing loans", min_value=0.0, value=0.0, step=1.0)
        dti_ratio = st.number_input("DTI ratio", min_value=0.0, value=0.30, step=0.01, format="%.2f")

    with c2:
        savings = st.number_input("Savings", min_value=0.0, value=10000.0, step=500.0)
        collateral_value = st.number_input("Collateral value", min_value=0.0, value=20000.0, step=500.0)
        loan_amount = st.number_input("Loan amount", min_value=0.0, value=15000.0, step=500.0)
        loan_term = st.number_input("Loan term", min_value=1.0, value=36.0, step=1.0)
        employment_status = st.selectbox("Employment status", list(ohe.categories_[0]))
        marital_status = st.selectbox("Marital status", list(ohe.categories_[1]))
        loan_purpose = st.selectbox("Loan purpose", list(ohe.categories_[2]))
        property_area = st.selectbox("Property area", list(ohe.categories_[3]))
        gender = st.selectbox("Gender", list(ohe.categories_[4]))
        employer_category = st.selectbox("Employer category", list(ohe.categories_[5]))
        education_level = st.selectbox("Education level", education_classes)

    submitted = st.form_submit_button("Predict loan approval", type="primary")

if submitted:
    # Re-create the same feature engineering and encoding used in the notebook.
    raw_categories = pd.DataFrame([{
        "Employment_Status": employment_status,
        "Marital_Status": marital_status,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Gender": gender,
        "Employer_Category": employer_category,
    }])

    encoded_values = ohe.transform(raw_categories)
    encoded_df = pd.DataFrame(
        encoded_values,
        columns=ohe.get_feature_names_out(raw_categories.columns)
    )

    education_encoded = education_classes.index(education_level)

    row = {
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Age": age,
        "Dependents": dependents,
        "Existing_Loans": existing_loans,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Education_Level": education_encoded,
        "DTI_Ratio_sq": dti_ratio ** 2,
        "Credit_Score_sq": credit_score ** 2,
    }
    numeric_df = pd.DataFrame([row])
    input_df = pd.concat([numeric_df, encoded_df], axis=1)

    # Match the exact column order used when the notebook trained the model.
    try:
        input_df = input_df.reindex(columns=feature_names, fill_value=0)
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        predicted_label = target_classes[int(prediction)]

        st.subheader("Prediction")
        if str(predicted_label).strip().lower() == "yes":
            st.success("The model predicts: Loan Approved")
        else:
            st.warning("The model predicts: Loan Not Approved")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_input)[0]
            st.write("Model probability estimates:")
            for label, probability in zip(target_classes, probabilities):
                st.write(f"**{label}:** {probability:.1%}")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.caption("Please check that model_bundle.pkl was saved from the latest notebook run.")
