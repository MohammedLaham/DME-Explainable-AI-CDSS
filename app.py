import os
import streamlit as st
import pandas as pd
from PIL import Image
from model_loader import load_models
from inference import predict_structured

st.set_page_config(page_title="DME Explainable AI CDSS", page_icon="👁️", layout="wide")

st.title("DME Explainable AI – Clinical Decision Support Prototype")
st.caption("Research prototype for eye-level classification of the dataset-defined Continue Injection (CI) label.")

st.warning(
    "Research use only. This prototype is not a medical device and must not be used "
    "to make clinical decisions. CI represents the dataset-coded treatment-management "
    "label, not a universal measure of biological treatment response."
)

with st.sidebar:
    st.header("Model status")
    st.write("Models are loaded from a private Hugging Face repository.")
    st.write("Structured-only inference is enabled after input validation.")
    st.write("OCT and multimodal inference are not enabled until the original evaluation image preprocessing is verified.")

@st.cache_resource
def get_models():
    return load_models()

try:
    models = get_models()
    st.success("Model artifacts loaded.")
except Exception as e:
    models = None
    st.error(f"Could not load model artifacts: {e}")

st.subheader("Structured-only model")
st.write("Enter the nine structured inputs used by the saved clinical preprocessor.")

with st.form("structured_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=0.0, max_value=120.0, value=60.0)
        gender = st.selectbox("Gender (encoded)", [1, 2])
        anti_vegf = st.selectbox("Anti-VEGF category (encoded)", [1, 2, 3])
    with c2:
        preva = st.number_input("Pre-treatment VA (PreVA)", value=0.5)
        precst = st.number_input("Pre-treatment CST (PreCST)", value=350.0)
        preirf = st.selectbox("PreIRF", [0, 1])
    with c3:
        presrf = st.selectbox("PreSRF", [0, 1])
        preped = st.selectbox("PrePED", [0, 1])
        prehrf = st.selectbox("PreHRF", [0, 1])
    submitted = st.form_submit_button("Run Structured-Only Prediction")

if submitted:
    if models is None:
        st.error("Models are unavailable. Check the Hugging Face token and repository.")
    else:
        try:
            result = predict_structured(models["rf"], models["preprocessor"], {
                "age": age, "preva": preva, "precst": precst,
                "gender": gender, "anti-vegf": anti_vegf,
                "preirf": preirf, "presrf": presrf,
                "preped": preped, "prehrf": prehrf
            })
            st.metric("Predicted class", "CI = 1 (recorded continuation)" if result["class"] == 1 else "CI = 0 (no recorded continuation)")
            st.metric("Model probability for CI = 1", f'{result["probability_ci1"]:.3f}')
            st.caption("This is a model output for the dataset-defined label, not a treatment recommendation.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.divider()
st.subheader("OCT-only and Multimodal models")
st.info(
    "The trained OCT and multimodal weights are hosted, but image inference is intentionally "
    "disabled in this initial deployment until the exact evaluation preprocessing pipeline "
    "(including resize, padding, normalization and channel handling) is confirmed against the training notebook."
)
st.file_uploader("OCT image (preview only; no prediction)", type=["png", "jpg", "jpeg"], disabled=False)
