
import streamlit as st

st.set_page_config(
    page_title="NEXUS AI | Machine Learning Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080B16;
    --surface: rgba(255,255,255,0.055);
    --border: rgba(167,139,250,0.18);
    --purple: #A78BFA;
    --blue: #60A5FA;
    --muted: #A5ACC7;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 12% 15%, rgba(91,52,180,.20), transparent 38%),
        radial-gradient(ellipse at 88% 75%, rgba(37,99,235,.17), transparent 38%),
        var(--bg);
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0D1222;
    border-right: 1px solid #202942;
}

[data-testid="stSidebar"] p {
    color: var(--muted);
}

[data-testid="stSidebar"] h1 {
    color: white;
    font-size: 25px;
    font-weight: 800;
}

[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
    padding-top: 1rem;
}

[data-testid="stSidebar"] a {
    border-radius: 9px;
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    padding: 65px 55px;
    border-radius: 28px;
    background:
        radial-gradient(circle at 90% 20%, rgba(96,165,250,.22), transparent 35%),
        linear-gradient(120deg, #171B3A, #251A4B 55%, #102D48);
    border: 1px solid rgba(167,139,250,.25);
    margin-bottom: 45px;
}

.hero-tag {
    color: var(--purple);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    color: white;
    font-size: clamp(34px, 5vw, 54px);
    font-weight: 800;
    line-height: 1.15;
    margin: 20px 0;
}

.hero p {
    color: #C2C9DC;
    font-size: 16px;
    max-width: 650px;
    line-height: 1.8;
}

.section-title {
    font-size: 26px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 8px;
}

.section-subtitle {
    color: #8490A8;
    margin-bottom: 28px;
}

/* Application cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    transition: border-color .25s ease, transform .25s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--purple);
    transform: translateY(-4px);
}

.app-icon {
    font-size: 34px;
    margin-bottom: 15px;
}

.app-description {
    color: var(--muted);
    min-height: 55px;
    line-height: 1.7;
}

.app-category {
    color: var(--purple);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.3px;
    margin-top: 18px;
}

.stButton button, .stLinkButton a {
    background: linear-gradient(100deg, #7047EB, #397CEB);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: .2s ease;
}

.stButton button:hover, .stLinkButton a:hover {
    border: 1px solid #A78BFA;
    transform: translateY(-2px);
}

hr {
    border-color: #263149;
    margin: 35px 0;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# Sidebar branding: Streamlit handles page navigation automatically.
with st.sidebar:
    st.markdown("# ✦ NEXUS AI")
    st.caption("MACHINE LEARNING STUDIO")
    st.divider()
    st.caption("AI310 | FALL 2026")
    st.caption("Machine Learning Project")


# Hero
st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ INTELLIGENCE MEETS INNOVATION</div>
    <h1>Explore the Power<br>of Machine Learning.</h1>
    <p>
        Three intelligent applications. One unified experience.
        Predict vehicle prices, recognize flower species,
        and discover insights from news articles.
    </p>
</div>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="section-title">Explore Applications</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-subtitle">Choose an AI application to get started.</div>',
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3, gap="medium")

apps = [
    {
        "icon": "🚗",
        "title": "Car Price Prediction",
        "description": "Estimate vehicle prices using a trained machine learning model.",
        "category": "REGRESSION · PREDICTION",
        "page": "pages/1_Car_Price.py"
    },
    {
        "icon": "🌸",
        "title": "Flower Recognition",
        "description": "Identify flower species through image-based classification.",
        "category": "COMPUTER VISION · CLASSIFICATION",
        "page": "pages/2_Flower_Recognition.py"
    },
    {
        "icon": "📰",
        "title": "News Classification",
        "description": "Analyze written content and predict its news category.",
        "category": "NLP · TEXT CLASSIFICATION",
        "page": "pages/3_News_Classification.py"
    }
]

for column, app in zip([col1, col2, col3], apps):
    with column:
        with st.container(border=True):
            st.markdown(
                f'<div class="app-icon">{app["icon"]}</div>',
                unsafe_allow_html=True
            )
            st.markdown(f"### {app['title']}")
            st.markdown(
                f'<div class="app-description">{app["description"]}</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="app-category">{app["category"]}</div>',
                unsafe_allow_html=True
            )
            st.page_link(
                app["page"],
                label="Explore Model →",
                use_container_width=True
            )


st.divider()

st.markdown("""
<div class="footer">
    NEXUS AI © 2026 · Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
