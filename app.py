import os
import streamlit as st

from detector import NewsDetector, models_exist
from generator import NewsGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Fake News Generator and Detector",
    page_icon="📰",
    layout="centered",
)


# ---------------------------------------------------------------
# Cache heavy objects so they load only ONCE per session, not on
# every button click / rerun.
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading detection model...")
def get_detector():
    return NewsDetector()


@st.cache_resource(show_spinner="Loading GPT-2 generator (first run may take a while)...")
def get_generator():
    return NewsGenerator()


st.title("📰 Fake News Generator and Detector")

tab1, tab2 = st.tabs(["🧪 Generate Fake News", "🔍 Detect Fake / Real News"])

# ---------------------------------------------------------------
# TAB 1: Generator
# ---------------------------------------------------------------
with tab1:
    st.subheader("Generate a fake news sample")
    st.write("Type a short headline or topic, and GPT-2 will continue it.")

    prompt = st.text_input("Headline / topic", value="Scientists confirm that")
    length = st.slider("Length of generated text", min_value=40, max_value=200, value=100, step=10)

    if st.button("Generate", type="primary"):
        with st.spinner("Generating text with GPT-2..."):
            generator = get_generator()
            results = generator.generate(prompt, max_length=length)
        st.success("Generated text:")
        st.write(results[0])
        st.caption("Note: this text is AI-generated and NOT real news. It is created only for demo/testing purposes.")

# ---------------------------------------------------------------
# TAB 2: Detector
# ---------------------------------------------------------------
with tab2:
    st.subheader("Check if a news article is FAKE or REAL")

    if not models_exist():
        st.error(
            "No trained model found.\n\n"
            "Please open a terminal in this project folder and run:\n\n"
            "```\npython train_model.py\n```\n\n"
            "Then restart this app."
        )
    else:
        news_text = st.text_area(
            "Paste a news headline or article here",
            height=150,
            placeholder="e.g. RBI increases repo rate by 25 basis points...",
        )

        if st.button("Check News", type="primary"):
            if not news_text.strip():
                st.warning("Please paste some text first.")
            else:
                detector = get_detector()
                label, confidence = detector.predict(news_text)

                if label == "FAKE":
                    st.error(f"Prediction: **FAKE** ({confidence}% confidence)")
                else:
                    st.success(f"Prediction: **REAL** ({confidence}% confidence)")

st.divider()
st.caption("Created By Pratyush Kumar Shukla", text_alignment='center')
