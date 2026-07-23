import streamlit as st
import pandas as pd
import plotly.graph_objects as go


# -----------------------------
# Sidebar Inputs
# -----------------------------
def render_sidebar_inputs(model=None):

    st.sidebar.title("🏦 Loan Application")

    st.sidebar.markdown("### Personal Information")

    age = st.sidebar.slider("Age",18,80,30)

    income = st.sidebar.number_input(
        "Annual Income ($)",
        min_value=1000.0,
        value=50000.0,
        step=1000.0
    )

    months = st.sidebar.slider(
        "Months Employed",
        0,
        480,
        60
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("### Loan Information")

    loan_amount = st.sidebar.number_input(
        "Loan Amount ($)",
        min_value=500.0,
        value=15000.0,
        step=500.0
    )

    interest = st.sidebar.slider(
        "Interest Rate %",
        1.0,
        30.0,
        10.0
    )

    loan_purpose = st.sidebar.selectbox(
        "Loan Purpose",
        {
            1:"Auto",
            2:"Business",
            3:"Education",
            4:"Home",
            5:"Other"
        }.keys(),
        format_func=lambda x:{
            1:"🚗 Auto",
            2:"💼 Business",
            3:"🎓 Education",
            4:"🏠 Home",
            5:"📦 Other"
        }[x]
    )

    credit_lines = st.sidebar.slider(
        "Number of Credit Lines",
        1,
        15,
        4
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown("### Credit Information")

    credit_score = st.sidebar.slider(
        "Credit Score",
        300,
        850,
        650
    )

    dti = st.sidebar.slider(
        "Debt To Income Ratio",
        0.00,
        1.00,
        0.25
    )

    # ------------------------
    # Engineered Features
    # ------------------------

    monthly_payment = (
        loan_amount*(1+interest/100)
    )/12

    credit_risk = interest/credit_score

    employment_ratio = months/(age*12)

    features = {

        "Income":income,

        "LoanAmount":loan_amount,

        "InterestRate":interest,

        "Estimated_Monthly_Payment":monthly_payment,

        "Credit_Risk_Interaction":credit_risk,

        "CreditScore":credit_score,

        "DTIRatio":dti,

        "Employment_Stability_Ratio":employment_ratio,

        "Age":age,

        "MonthsEmployed":months,

        "LoanPurpose":loan_purpose,

        "NumCreditLines":credit_lines

    }

    df=pd.DataFrame([features])

    if model is not None:

        cols=model.feature_names_in_

        df=df[cols]

    return df

# ------------------------------------
# Prediction Result
# ------------------------------------

def display_prediction_results(prediction, prediction_proba):

    st.markdown("---")

    st.subheader("🎯 Prediction Result")

    c1, c2 = st.columns(2)

    confidence = float(max(prediction_proba))*100

    with c1:

        if prediction == 1:

            st.error("### 🔴 High Default Risk")

        else:

            st.success("### 🟢 Low Default Risk")

    with c2:

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

    # ----------------------------
    # Risk Gauge
    # ----------------------------

    probability = float(prediction_proba[1])*100

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=probability,

            number={"suffix":"%"},

            title={"text":"Default Probability"},

            gauge={

                "axis":{"range":[0,100]},

                "bar":{"color":"darkblue"},

                "steps":[

                    {"range":[0,30],"color":"green"},

                    {"range":[30,60],"color":"orange"},

                    {"range":[60,100],"color":"red"}

                ]

            }

        )

    )

    fig.update_layout(height=350)

    st.plotly_chart(fig,use_container_width=True)

    # ----------------------------
    # Applicant Summary
    # ----------------------------

    st.subheader("📋 Application Summary")

    summary = pd.DataFrame({

        "Metric":[

            "Prediction",

            "Confidence",

            "Default Probability"

        ],

        "Value":[

            "High Risk" if prediction==1 else "Low Risk",

            f"{confidence:.2f}%",

            f"{probability:.2f}%"

        ]

    })

    st.dataframe(summary,use_container_width=True)

    # ----------------------------
    # Progress Bar

    # ----------------------------

    st.subheader("📊 Risk Level")

    st.progress(min(probability/100,1.0))

    if probability<30:

        st.success("Applicant appears financially safe.")

    elif probability<60:

        st.warning("Applicant needs additional review.")

    else:

        st.error("Applicant has a high probability of default.")