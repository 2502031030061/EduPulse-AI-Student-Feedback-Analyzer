import streamlit as st
import joblib
import re
from pathlib import Path

st.set_page_config(page_title="Student Feedback Analyzer", page_icon="📊", layout="centered")

MODEL_PATH = Path(__file__).parent / "sentiment_model.joblib"
DATA_PATH = Path(__file__).parent / "data" / "feedback.csv"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        from train_model import train
        train()
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("📊 AI Student Feedback Analyzer")
st.write("An educational Machine Learning + NLP project that classifies student feedback as Positive, Negative, or Neutral.")

st.info("Demo note: this model is trained on a small sample dataset. Treat predictions as a learning demonstration, not an official evaluation of teachers or courses.")

text = st.text_area("Enter student feedback", placeholder="Example: The practical sessions are useful and the trainer explains clearly...", height=130)

if st.button("Analyze Feedback", type="primary", use_container_width=True):
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 4:
        st.warning("Please enter a little more feedback.")
    else:
        prediction = model.predict([cleaned])[0]
        probabilities = model.predict_proba([cleaned])[0]
        confidence = float(max(probabilities))
        st.subheader("Analysis result")
        col1, col2 = st.columns(2)
        col1.metric("Predicted sentiment", prediction)
        col2.metric("Model confidence", f"{confidence:.1%}")
        if prediction == "Positive":
            st.success("The feedback sounds positive. Keep maintaining the practices students appreciate.")
        elif prediction == "Negative":
            st.error("The feedback sounds negative. Review the concern and look for practical improvements.")
        else:
            st.warning("The feedback sounds neutral or mixed. More specific comments may help.")
        st.caption("Confidence is the model's estimated probability, not a guarantee that the prediction is correct.")

st.divider()
st.subheader("How this project works")
st.markdown("""
1. **Input:** A student enters a feedback sentence.
2. **NLP preprocessing:** TF-IDF converts words into numerical features.
3. **Machine Learning:** Logistic Regression predicts the sentiment class.
4. **Output:** The app displays the predicted sentiment and confidence.
""")
with st.expander("View sample dataset information"):
    import pandas as pd
    df = pd.read_csv(DATA_PATH)
    st.write(f"Training examples: **{len(df)}**")
    st.dataframe(df.head(10), use_container_width=True)
    st.caption("The included dataset is a small, manually prepared demonstration dataset. Add more correctly labelled examples to improve the model.")
