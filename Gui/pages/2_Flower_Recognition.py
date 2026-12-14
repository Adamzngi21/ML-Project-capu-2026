
import streamlit as st
from PIL import Image
from services.flower_service import predict_flower
from utils.styles import apply_global_styles

apply_global_styles()

st.set_page_config(
    page_title="Flower Recognition | NEXUS AI",
    page_icon="🌸",
    layout="wide"
)


st.markdown("""
<div class="hero">
    <h1>Flower Recognition</h1>
    <p>Discover the flower behind every image using Machine Learning.</p>
</div>
""", unsafe_allow_html=True)


left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.subheader("🌷 Upload your flower")
    st.write("Choose an image and let NEXUS AI identify the flower.")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)


with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("🧠 AI Analysis")

    if uploaded_file:
        if st.button("Identify Flower", use_container_width=True):
            try:
                with st.spinner("Analyzing your image..."):
                    prediction, confidence, results = predict_flower(image)

                st.session_state["flower_result"] = {
                    "prediction": prediction,
                    "confidence": confidence,
                    "results": results
                }

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    else:
        st.info("Upload a flower image to start the analysis.")

    st.markdown('</div>', unsafe_allow_html=True)


result = st.session_state.get("flower_result")

if result:
    st.markdown("---")
    st.markdown(
        f"""
        <div class="result">
            <p class="small-text">PREDICTION RESULT</p>
            <h2>🌸 {result['prediction']}</h2>
            <p>Confidence: {result['confidence'] * 100:.2f}%</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("📊 Class Probabilities")

    sorted_results = sorted(
        result["results"].items(),
        key=lambda item: item[1],
        reverse=True
    )

    for flower, probability in sorted_results:
        st.write(f"**{flower.capitalize()}** — {probability * 100:.2f}%")
        st.progress(probability)
