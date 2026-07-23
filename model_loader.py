import joblib
import streamlit as st

@st.cache_resource
def load_trained_model(model_path="best_model.pkl"):
    """
    Loads the trained model from a pickle file.
    """
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"⚠️ Unable to load model '{model_path}': {e}")
        return None