import streamlit as st
import requests

from model_loader import load_trained_model
from ui_components import (
    render_sidebar_inputs,
    display_prediction_results
)
from ai_advisor import generate_ai_recommendation


# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide"
)

st.markdown("""
<div style='
background:white;
padding:25px;
border-radius:18px;
box-shadow:0px 5px 18px rgba(0,0,0,.08);
margin-bottom:20px;'>

<h3 style='color:#2563EB;'>💼 Smart Loan Risk Assessment</h3>

<p style='font-size:17px;'>

This AI-powered system predicts whether a customer is likely to default
using a trained <b>Random Forest Model</b>, then generates personalized
recommendations using <b>Cohere AI</b> to assist bank officers in making
better lending decisions.

</p>

</div>
""", unsafe_allow_html=True)

# ============================================
# Header
# ============================================

st.markdown("""
<div style='
background:linear-gradient(90deg,#2563EB,#06B6D4);
padding:30px;
border-radius:20px;
text-align:center;
color:white;
margin-bottom:20px;'>

<h1>🏦 Loan Default Risk Prediction System</h1>

<h4>
AI-Powered Decision Support System for Loan Officers
</h4>

</div>
""",unsafe_allow_html=True)

st.markdown("""
### AI-powered Decision Support System for Loan Officers

This system predicts whether a loan applicant is likely to default
using a trained Machine Learning model and generates AI-powered
financial recommendations.
""")

st.divider()


# ============================================
# Load Model
# ============================================

model = load_trained_model("best_model.pkl")

if model is None:

    st.stop()


# ============================================
# Sidebar
# ============================================

input_df = render_sidebar_inputs(model)


# ============================================
# Applicant Summary
# ============================================

st.subheader("📋 Applicant Summary")

st.dataframe(
    input_df.T,
    use_container_width=True
)

# ============================================
# Prediction Button
# ============================================

# ============================================
# Prediction Button (Direct Model Inference)
# ============================================

if st.button(
    "🔍 Analyze Application",
    use_container_width=True,
    type="primary"
):

    # 1. التوقع المباشر من الموديل بدلاً من requests.post
    prediction = model.predict(input_df)[0]
    
    try:
        prediction_proba = model.predict_proba(input_df)[0]
    except AttributeError:
        prediction_proba = None

    # 2. عرض النتائج والتوصيات
    display_prediction_results(
        prediction,
        prediction_proba
    )

    generate_ai_recommendation(
        input_df,
        prediction
    )

# ============================================
# Footer
# ============================================

st.divider()

st.caption(
    "Developed using Random Forest • Streamlit • Cohere AI"
)