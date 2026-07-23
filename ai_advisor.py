import streamlit as st
import cohere
import os


def generate_ai_recommendation(input_df, prediction):
    st.markdown("---")
    st.subheader("💡 AI Financial Advisor Recommendations")

    applicant_data = input_df.iloc[0].to_dict()
    risk_status = "High Risk (Potential Default)" if prediction == 1 else "Low Risk (Safe Applicant)"

    try:
        co = cohere.ClientV2(api_key="Sx35Yc7jOH0ueE4B3Oc7KQK5J1yH65dVayAikuCN")

        prompt = f"""
        You are an expert financial analyst advising bank loan officers.
        Analyze the following loan applicant data and provide 3 concise, highly relevant financial recommendations or decision reasons.

        Applicant Risk Status: {risk_status}
        Applicant Details: {applicant_data}

        Provide the output in clear, professional bullet points in English.
        """

        with st.spinner("Analyzing applicant profile and generating recommendations..."):
            response = co.chat(
                model="command-r-08-2024",
                messages=[{"role": "user", "content": prompt}]
            )

        recommendation_text = response.message.content[0].text
        st.markdown(f"""
<div style="
background:linear-gradient(135deg,#f8fafc,#eef6ff);
padding:25px;
border-radius:18px;
border:1px solid #dbeafe;
box-shadow:0 8px 20px rgba(0,0,0,.12);
">

<h3 style="margin-bottom:15px;">
🤖 AI Recommendation
</h3>

<div style="
font-size:17px;
line-height:1.9;
color:#334155;
white-space:pre-wrap;
">

{recommendation_text}

</div>

</div>
""", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error generating recommendation: {e}")