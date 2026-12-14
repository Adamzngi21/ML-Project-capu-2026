
import streamlit as st
from services.text_service import classify_news
from utils.styles import apply_global_styles

apply_global_styles()



st.markdown("""
<div class="hero">
    <h1>News Classification</h1>
    <p>Turn any news article into an intelligent category prediction.</p>
</div>
""", unsafe_allow_html=True)


left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("📰 Your News Article")
    st.write("Paste a headline or a full news article.")

    news_text = st.text_area(
        "News content",
        height=260,
        placeholder="Paste your news article here..."
    )

    classify_clicked = st.button(
        "Analyze News",
        use_container_width=True
    )

    st.markdown('</div>', unsafe_allow_html=True)


with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("🧠 AI Analysis")

    st.markdown("""
    <p class="muted">
        NEXUS AI analyzes the text using TF-IDF and Logistic Regression
        to identify its most likely category.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("""
    **Available categories**

    - Culture
    - Finance
    - Medical
    - Politics
    - Sports
    - Tech
    """)

    st.markdown('</div>', unsafe_allow_html=True)


if classify_clicked:
    if not news_text.strip():
        st.warning("Please enter some news text first.")
    else:
        try:
            with st.spinner("Analyzing your article..."):
                prediction, confidence, probabilities = classify_news(news_text)

            st.session_state["news_result"] = {
                "prediction": prediction,
                "confidence": confidence,
                "probabilities": probabilities
            }

        except Exception as e:
            st.error(f"Classification failed: {e}")


result = st.session_state.get("news_result")

if result:
    st.markdown("---")

    st.markdown(
        f"""
        <div class="result">
            <p class="muted">PREDICTION RESULT</p>
            <h2>📰 {result['prediction']}</h2>
            <p>Confidence: {result['confidence'] * 100:.2f}%</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("📊 Category Probabilities")

    sorted_results = sorted(
        result["probabilities"].items(),
        key=lambda item: item[1],
        reverse=True
    )

    for category, probability in sorted_results:
        st.write(f"**{category}** — {probability * 100:.2f}%")
        st.progress(probability)
