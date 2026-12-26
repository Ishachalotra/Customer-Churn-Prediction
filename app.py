

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "Model" / "churn_model.pkl"

model_data = joblib.load(MODEL_PATH)

model = model_data["pipeline"]
threshold = model_data["threshold"]


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.main-title {
    font-size: 36px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    font-size: 23px;
    font-weight: 600;
    margin-top: 15px;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="main-title">📊 Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An intelligent Machine Learning application '
    'to estimate customer churn probability.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Enter the customer's information and service details "
    "to estimate whether they are likely to discontinue "
    "their telecom subscription."
)

st.divider()


# ==========================================
# 4. CUSTOMER INFORMATION FORM
# ==========================================

with st.form("customer_form"):

    # --------------------------------------
    # PERSONAL INFORMATION
    # --------------------------------------

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Basic demographic and household information "
        "recorded in the customer's profile."
    )

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
            help="Gender category recorded in the customer dataset."
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            help="Indicates whether the customer is classified "
                 "as a senior citizen in the dataset."
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"],
            help="Does the customer have a spouse or life partner? "
                 "This does not mean someone sharing the subscription."
        )

    with col2:

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"],
            help="Does the customer have dependents, such as "
                 "children or other people who depend on them?"
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12,
            help="How many months has the customer been using "
                 "the company's services?"
        )

    st.divider()


    # --------------------------------------
    # PHONE SERVICES
    # --------------------------------------

    st.markdown(
        '<div class="section-title">☎️ Phone Services</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Information about the customer's telephone connection."
    )

    col1, col2 = st.columns(2)

    with col1:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"],
            help="Does the customer subscribe to the company's "
                 "telephone service?"
        )

    with col2:

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"],
            help="Does the customer have more than one telephone "
                 "line through this company? Select No phone service "
                 "if they do not have the company's phone service."
        )

    st.divider()


    # --------------------------------------
    # INTERNET SERVICES
    # --------------------------------------

    st.markdown(
        '<div class="section-title">🌐 Internet Services</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Select the internet connection and additional "
        "internet-related services used by the customer."
    )

    col1, col2 = st.columns(2)

    with col1:

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
            help="DSL and Fiber optic are types of internet "
                 "connections. Select No if the customer does "
                 "not subscribe to the company's internet service."
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"],
            help="Does the customer subscribe to the company's "
                 "additional online security service?"
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"],
            help="Does the customer subscribe to the company's "
                 "online data backup service?"
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"],
            help="Does the customer subscribe to the company's "
                 "device protection service?"
        )

    with col2:

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"],
            help="Does the customer subscribe to the company's "
                 "additional technical support service?"
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"],
            help="Does the customer subscribe to the company's "
                 "TV streaming service?"
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"],
            help="Does the customer subscribe to the company's "
                 "movie streaming service?"
        )

    st.divider()


    # --------------------------------------
    # CONTRACT AND BILLING
    # --------------------------------------

    st.markdown(
        '<div class="section-title">📄 Contract & Billing</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Information about the customer's contract, "
        "billing preferences and payment method."
    )

    col1, col2 = st.columns(2)

    with col1:

        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"],
            help="How long is the customer's service agreement?"
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"],
            help="Does the customer receive bills electronically "
                 "instead of printed paper bills?"
        )

    with col2:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ],
            help="How does the customer pay their telecom bill?"
        )

    st.divider()


    # --------------------------------------
    # CHARGES
    # --------------------------------------

    st.markdown(
        '<div class="section-title">💳 Customer Charges</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Enter the customer's monthly and accumulated charges "
        "using the same units as the original dataset."
    )

    col1, col2 = st.columns(2)

    with col1:

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0,
            help="The amount currently charged to the customer "
                 "each month."
        )

    with col2:

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            step=1.0,
            help="The total accumulated amount charged to the "
                 "customer over their subscription period."
        )

    st.divider()

    # --------------------------------------
    # SUBMIT BUTTON
    # --------------------------------------

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# ==========================================
# 5. PREDICTION
# ==========================================

if submitted:

    # Create input DataFrame with original
    # training feature names

    customer_data = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges

    }])

    # Get churn probability

    churn_probability = model.predict_proba(
        customer_data
    )[0][1]

    # Apply selected threshold

    prediction = int(churn_probability >= threshold)

    st.divider()

    st.markdown(
        '<div class="section-title">📈 Prediction Results</div>',
        unsafe_allow_html=True
    )

    # Display probability

    st.metric(
        label="Estimated Churn Probability",
        value=f"{churn_probability * 100:.2f}%"
    )

    st.progress(float(churn_probability))

    st.caption(
        f"Selected prediction threshold: {threshold * 100:.0f}%"
    )

    # Display prediction

    if prediction == 1:

        st.warning(
            "⚠️ This customer is predicted as likely to churn."
        )

        st.write(
            "The model estimates that the customer's churn "
            "probability has reached or exceeded the selected "
            "prediction threshold."
        )

    else:

        st.success(
            "✅ This customer is predicted as unlikely to churn."
        )

        st.write(
            "The model estimates that the customer's churn "
            "probability is below the selected prediction threshold."
        )

    # Additional information

    st.subheader("Understanding the result")

    st.write(
        f"The model estimated a churn probability of "
        f"**{churn_probability * 100:.2f}%**."
    )

    st.write(
        "This is a statistical prediction based on patterns "
        "learned from the training dataset. It does not guarantee "
        "that the customer will or will not leave."
    )


# ==========================================
# 6. FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Project"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn and Streamlit."
)

st.caption(
    "For educational purposes. Predictions should not be "
    "treated as confirmed customer decisions."
)

#cd App
#C:\Users\hp\anaconda3\envs\myenv\python.exe -m streamlit run app.py