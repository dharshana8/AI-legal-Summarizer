import streamlit as st
import tempfile
import os
from dotenv import load_dotenv
from src.data_extractor import extract_text_from_pdf, clean_text
from src.summarizer import LegalSummarizer
from src.outcome_predictor import train_predictor, remove_conclusion

load_dotenv()

st.set_page_config(page_title="Legal AI Assistant", layout="wide")

st.title("⚖️ AI Legal Document Summarizer & Case Outcome Predictor")

@st.cache_resource
def load_models():
    """Loads summarizer and trains the outcome predictor on startup."""
    with st.spinner("Loading AI Models... This might take a minute."):
        summarizer = LegalSummarizer()
        
        # Train or load the predictor (training on the fly for MVP)
        data_file = os.getenv("DATA_FILE", "processed_data.csv")
        try:
            clf, vectorizer = train_predictor(data_file)
        except Exception as e:
            st.error(f"Could not load predictor: {e}")
            clf, vectorizer = None, None
            
    return summarizer, clf, vectorizer

summarizer, clf, vectorizer = load_models()

st.write("Upload a PDF of a legal judgment to get a summary and predicted outcome.")

uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Processing PDF..."):
        # Save uploaded file to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        # 1. Extract Text
        raw_text = extract_text_from_pdf(tmp_path)
        cleaned_text = clean_text(raw_text)
        
        # Cleanup temp file
        os.unlink(tmp_path)
        
        st.subheader("Document Statistics")
        st.write(f"**Total Words:** {len(cleaned_text.split())}")
        
        col1, col2 = st.columns(2)
        
        # 2. Summarize
        with col1:
            st.subheader("📝 AI Summary")
            with st.spinner("Generating summary..."):
                summary = summarizer.chunk_and_summarize(cleaned_text)
                st.info(summary)
        
        # 3. Predict Outcome
        with col2:
            st.subheader("🔮 Predicted Outcome")
            if clf and vectorizer:
                with st.spinner("Predicting outcome..."):
                    pred_text = remove_conclusion(cleaned_text)
                    X_vec = vectorizer.transform([pred_text])
                    prediction = clf.predict(X_vec)[0]
                    probabilities = clf.predict_proba(X_vec)[0]
                    
                    if prediction == "Allowed":
                        st.success(f"**{prediction}**")
                    else:
                        st.error(f"**{prediction}**")
                        
                    st.write(f"Confidence (Allowed): {probabilities[0]:.2f}")
                    st.write(f"Confidence (Dismissed): {probabilities[1]:.2f}")
            else:
                st.warning("Predictor model not available.")
        
        with st.expander("View Original Text (Snippet)"):
            st.text(cleaned_text[:2000] + "...")
