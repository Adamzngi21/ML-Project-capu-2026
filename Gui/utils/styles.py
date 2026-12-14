
import streamlit as st


def apply_global_styles():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #090d1c;
        --panel: rgba(255,255,255,0.055);
        --border: rgba(255,255,255,0.12);
        --muted: #a5acc7;
        --purple: #a78bfa;
        --blue: #60a5fa;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 12%, #25205a 0%, transparent 34%),
            radial-gradient(circle at 88% 82%, #172e55 0%, transparent 34%),
            var(--bg);
        color: #f4f5ff;
        font-family: 'Inter', sans-serif;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        color: #f8fafc;
        font-weight: 800;
    }

    p, label, .stMarkdown {
        color: #e2e8f0;
    }

    [data-testid="stSidebar"] {
        background: rgba(10, 14, 30, 0.96);
        border-right: 1px solid var(--border);
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 8px;
    }

    div[data-testid="stButton"] button {
        background: linear-gradient(100deg, #7047eb, #397ceb);
        color: white;
        border: 0;
        border-radius: 12px;
        min-height: 48px;
        font-weight: 700;
        transition: 0.2s ease;
    }

    div[data-testid="stButton"] button:hover {
        border: 1px solid #a78bfa;
        box-shadow: 0 0 22px rgba(124, 58, 237, 0.3);
        transform: translateY(-2px);
    }

    input, textarea, [data-baseweb="select"] > div {
        background-color: rgba(255,255,255,0.045) !important;
        border-color: rgba(167,139,250,0.25) !important;
        border-radius: 10px !important;
    }

    .nexus-tag {
        color: var(--purple);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .nexus-title {
        font-size: 2.8rem;
        line-height: 1.15;
        font-weight: 800;
        background: linear-gradient(90deg, var(--purple), var(--blue));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 10px 0;
    }

    .nexus-description {
        color: var(--muted);
        font-size: 1.05rem;
        margin-bottom: 28px;
    }

    .nexus-result {
        background: linear-gradient(
            120deg,
            rgba(124,58,237,0.22),
            rgba(37,99,235,0.18)
        );
        border: 1px solid rgba(167,139,250,0.3);
        border-radius: 20px;
        padding: 28px;
        margin-top: 24px;
    }

    .nexus-result-label {
        color: #c4b5fd;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1.5px;
    }

    .nexus-result-value {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 10px 0;
    }

    .nexus-muted {
        color: var(--muted);
    }

    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #7047eb, #397ceb);
    }
    /* Support existing page components */
.hero {
    text-align: center;
    padding: 25px 15px 35px;
}

.hero h1 {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #a5acc7;
    font-size: 1.05rem;
}

.panel {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 25px;
}

.result, .result-card {
    background: linear-gradient(120deg, rgba(124,58,237,0.22), rgba(37,99,235,0.18));
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 20px;
    padding: 28px;
    margin-top: 24px;
}

.result {
    text-align: center;
}

.result h2 {
    color: #c4b5fd;
    font-size: 2rem;
    text-transform: capitalize;
}

.result-label, .small-text {
    color: #c4b5fd;
}

.result-price {
    color: white;
    font-size: 2.4rem;
    font-weight: 800;
    margin: 12px 0;
}

.page-tag {
    color: #a78bfa;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.page-title {
    font-size: 2.8rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 10px 0;
}

.page-description {
    color: #a5acc7;
    margin-bottom: 30px;
}
    </style>
    """, unsafe_allow_html=True)
