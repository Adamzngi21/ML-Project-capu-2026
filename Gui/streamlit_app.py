"""Streamlit GUI for the ML Project Prediction Tool (Part D).

Run from the repository root:
    streamlit run Gui/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Gui.predictors import get_numeric_schema, load_bundle, predict  # noqa: E402
from Gui.registry import ModelSpec, list_models  # noqa: E402

st.set_page_config(
    page_title="ML Project Prediction Tool",
    page_icon="🤖",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading model...")
def cached_load_bundle(model_id: str):
    return load_bundle(model_id)


@st.cache_data
def cached_numeric_schema():
    return get_numeric_schema()


def render_numeric_ui(spec: ModelSpec) -> None:
    schema = cached_numeric_schema()
    tab_single, tab_csv = st.tabs(["Single Car Listing", "Batch CSV"])

    with tab_single:
        brands = schema["brands"] or ["Kia", "Hyundai", "Chevrolet", "Nissan", "Toyota"]
        default_brand_idx = brands.index("Kia") if "Kia" in brands else 0
        brand = st.selectbox("Brand", brands, index=default_brand_idx)

        models_for_brand = schema["models_by_brand"].get(brand, [])
        if models_for_brand:
            default_model_idx = (
                models_for_brand.index("Rio") if "Rio" in models_for_brand else 0
            )
            car_model = st.selectbox("Model", models_for_brand, index=default_model_idx)
        else:
            car_model = st.text_input("Model", value="Rio")

        col1, col2 = st.columns(2)
        fuels = schema["fuels"]
        transmissions = schema["transmissions"]
        with col1:
            year = st.number_input("Year", min_value=1960, max_value=2026, value=2013, step=1)
            fuel = st.selectbox("Fuel", fuels, index=fuels.index("Gas") if "Gas" in fuels else 0)
        with col2:
            km_unknown = st.checkbox("Mileage unknown", value=False)
            km = st.number_input(
                "Mileage (km)",
                min_value=0,
                max_value=1_000_000,
                value=122_000,
                step=5_000,
                disabled=km_unknown,
            )
            transmission = st.selectbox(
                "Transmission",
                transmissions,
                index=transmissions.index("Automatic") if "Automatic" in transmissions else 0,
            )

        if st.button("Predict Price", type="primary", key=f"btn_num_{spec.id}"):
            payload = {
                "brand": brand,
                "model": car_model,
                "year": int(year),
                "km": None if km_unknown else float(km),
                "fuel": fuel,
                "transmission": transmission,
            }
            try:
                res = predict(spec.id, payload)
                st.metric(spec.output_label, res.prediction)
                with st.expander("Preprocessed features sent to model"):
                    st.json(res.details.get("cleaned_input", {}))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with tab_csv:
        uploaded_csv = st.file_uploader("Upload listings CSV", type=["csv"], key=f"csv_{spec.id}")
        sample_csv = PROJECT_ROOT / "part_a_numerical" / "test_snippet.csv"

        use_sample = False
        if sample_csv.exists():
            use_sample = st.checkbox(
                "Use sample file (part_a_numerical/test_snippet.csv)",
                value=uploaded_csv is None,
            )

        df_input = None
        if uploaded_csv is not None:
            df_input = pd.read_csv(uploaded_csv)
        elif use_sample and sample_csv.exists():
            df_input = pd.read_csv(sample_csv)

        if df_input is not None:
            st.caption(f"Loaded {len(df_input)} rows")
            st.dataframe(df_input.head(10), width="stretch")
            if st.button("Predict Batch CSV", type="primary", key=f"btn_csv_{spec.id}"):
                try:
                    res = predict(spec.id, df_input)
                    if "table" in res.details:
                        out_df = res.details["table"]
                        st.success(res.prediction)
                        st.dataframe(out_df, width="stretch")
                        st.download_button(
                            "Download predictions.csv",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                    else:
                        st.metric(spec.output_label, res.prediction)
                except Exception as exc:
                    st.error(f"Batch prediction failed: {exc}")


def render_image_ui(spec: ModelSpec) -> None:
    uploaded_img = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"img_{spec.id}",
    )
    if uploaded_img is None:
        st.info("Upload a `.jpg` or `.png` flower image to classify.")
        return

    st.image(uploaded_img, caption="Uploaded Image", width=280)
    if st.button("Classify Flower", type="primary", key=f"btn_img_{spec.id}"):
        try:
            uploaded_img.seek(0)
            res = predict(spec.id, uploaded_img)

            col1, col2 = st.columns(2)
            col1.metric(spec.output_label, res.prediction)
            if res.confidence is not None:
                label = (
                    "Cluster Class Share"
                    if "cluster" in res.details
                    else "Confidence"
                )
                col2.metric(label, f"{res.confidence:.1%}")

            if "cluster" in res.details:
                st.info(
                    f"Assigned to **Cluster #{res.details['cluster']}**, "
                    f"which maps to **{res.prediction}**."
                )

            if res.probabilities:
                prob_df = pd.DataFrame(
                    {
                        "Species": list(res.probabilities.keys()),
                        "Probability": list(res.probabilities.values()),
                    }
                ).set_index("Species")
                st.bar_chart(prob_df)
        except Exception as exc:
            st.error(f"Image prediction failed: {exc}")


def render_text_ui(spec: ModelSpec) -> None:
    sample_texts = {
        "Custom input": "",
        "Sample: Sports": "حقق منتخب مصر الفوز في مباراة كرة القدم ضمن تصفيات البطولة",
        "Sample: Finance": "ارتفعت اسعار الاسهم في البورصة المصرية مع زيادة حجم التداول اليومي",
        "Sample: Medical": "اكدت وزارة الصحة اهمية الفحص المبكر والوقاية من الامراض المزمنة",
        "Sample: Tech": "اطلقت الشركة هاتفا ذكيا جديدا يعمل بتقنيات الذكاء الاصطناعي",
    }
    preset = st.selectbox("Quick sample (optional)", list(sample_texts.keys()), key=f"preset_{spec.id}")

    # uploaded_txt = st.file_uploader("Or upload a .txt article", type=["txt"], key=f"txt_{spec.id}")
    # if uploaded_txt is not None:
    #     text_value = uploaded_txt.read().decode("utf-8", errors="replace")
    # else:
    #     text_value = sample_texts[preset]
    if preset is "Custom input":
        user_text = st.text_area(
            "Arabic news article text",
            height=180,
            placeholder="اكتب أو الصق نص الخبر هنا...",
            key=f"area_{spec.id}",
        )
    else:
        user_text = sample_texts[preset]
        

    if st.button("Classify Article", type="primary", key=f"btn_txt_{spec.id}"):
        try:
            res = predict(spec.id, user_text)
            col1, col2 = st.columns(2)
            col1.metric(spec.output_label, res.prediction)
            if res.confidence is not None:
                col2.metric("Confidence", f"{res.confidence:.1%}")
            else:
                col2.caption("Linear SVM uses decision margins (no probabilities).")

            if res.probabilities:
                prob_df = pd.DataFrame(
                    {
                        "Category": list(res.probabilities.keys()),
                        "Probability": list(res.probabilities.values()),
                    }
                ).set_index("Category")
                st.bar_chart(prob_df)

            with st.expander("Preprocessed text preview"):
                st.write(res.details.get("cleaned_preview", ""))
        except Exception as exc:
            st.error(f"Text prediction failed: {exc}")


def main() -> None:
    st.title("ML Project Prediction Tool")
    st.caption("Select any trained model across Part A (Cars), Part B (Flowers), or Part C (Arabic News).")

    models = list_models(include_unavailable=False)

    with st.sidebar:
        st.header("Model Selection")
        type_filter = st.radio(
            "Filter by input type",
            ["All", "numeric", "image", "text"],
            horizontal=True,
        )
        filtered = [
            m for m in models if type_filter == "All" or m.input_type == type_filter
        ]
        spec = st.selectbox(
            "Choose a model",
            filtered,
            format_func=lambda m: f"[{m.input_type}] {m.name}",
        )
        st.markdown(f"**Input type:** `{spec.input_type}`")
        st.markdown(f"**Output:** {spec.output_label}")
        st.caption(spec.description)

    # Warm the bundle cache once when a model is selected.
    cached_load_bundle(spec.id)

    st.subheader(spec.name)
    if spec.input_type == "numeric":
        render_numeric_ui(spec)
    elif spec.input_type == "image":
        render_image_ui(spec)
    elif spec.input_type == "text":
        render_text_ui(spec)


if __name__ == "__main__":
    main()
