from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.document_classifier.classifier import classify_document
from src.document_classifier.config import BERT_MODEL_DIR, DEEP_MODEL_DIR, MODEL_PATH
from src.document_classifier.bert_model import BertTextClassifier
from src.document_classifier.deep_model import DeepLearningTextClassifier
from src.document_classifier.extractor import extract_text
from src.document_classifier.genai import generate_classification_explanation
from src.document_classifier.labels import DEFAULT_LABELS
from src.document_classifier.preprocessing import clean_text, trim_text


try:
    from dotenv import load_dotenv

    load_dotenv()
except ModuleNotFoundError:
    pass

st.set_page_config(page_title="Document Classifier", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 2rem;
        max-width: 1180px;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6e8ee;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #4b5563;
    }
    .status-pill {
        display: inline-block;
        border: 1px solid #d8dce6;
        border-radius: 999px;
        padding: 0.18rem 0.55rem;
        font-size: 0.82rem;
        color: #374151;
        background: #f8fafc;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    .ready {
        border-color: #b7e4c7;
        color: #14532d;
        background: #f0fdf4;
    }
    .missing {
        border-color: #f1d4a7;
        color: #7c2d12;
        background: #fff7ed;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def model_status() -> tuple[str, list[tuple[str, bool]]]:
    statuses = [
        ("BERT", BertTextClassifier(BERT_MODEL_DIR).exists),
        ("Keras", DeepLearningTextClassifier(DEEP_MODEL_DIR).exists),
        ("Baseline", MODEL_PATH.exists()),
    ]
    active = next((name for name, exists in statuses if exists), "Zero-shot or keywords")
    return active, statuses


def readable_size(size: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{size} B"


active_model, model_statuses = model_status()

st.title("Document Classifier")
st.caption("Upload a document, extract its text, and classify it against your selected labels.")

with st.sidebar:
    st.header("Classifier")
    st.metric("Active model", active_model)
    for name, exists in model_statuses:
        state_class = "ready" if exists else "missing"
        state_text = "ready" if exists else "not trained"
        st.markdown(
            f'<span class="status-pill {state_class}">{name}: {state_text}</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.header("Labels")
    labels_text = st.text_area(
        "Document classes",
        value="\n".join(DEFAULT_LABELS),
        height=180,
    )
    labels = [label.strip() for label in labels_text.splitlines() if label.strip()]
    enable_genai = st.toggle("GenAI explanation", value=False)

    if not labels:
        st.warning("Add at least one class label.")

upload_col, info_col = st.columns([0.58, 0.42], vertical_alignment="center")

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload document",
        type=["txt", "pdf", "docx", "png", "jpg", "jpeg"],
    )

with info_col:
    st.subheader("Current Setup")
    st.write(f"Model: **{active_model}**")
    st.write(f"Classes: **{len(labels)}**")
    st.write("Supported files: TXT, PDF, DOCX, PNG, JPG")

if uploaded_file is None:
    st.info("Upload a document to see the prediction, confidence, and extracted text.")
elif labels:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        temp_path = Path(temp_file.name)

    try:
        raw_text = extract_text(temp_path)
    except ModuleNotFoundError as error:
        missing_package = error.name or "a required package"
        st.error(
            f"Missing dependency: {missing_package}. "
            "Install the project requirements, then restart Streamlit."
        )
        st.code("pip install -r requirements.txt", language="powershell")
    except RuntimeError as error:
        st.error(str(error))
    else:
        text = trim_text(clean_text(raw_text))

        if not text:
            st.error("No readable text was found in this document.")
        else:
            with st.spinner("Classifying document..."):
                result = classify_document(text=text, labels=labels)

            st.divider()

            st.subheader("Result")
            metric_cols = st.columns(4)
            metric_cols[0].metric("Document type", result.label)
            metric_cols[1].metric("Confidence", f"{result.score:.1%}")
            metric_cols[2].metric("File", uploaded_file.name)
            metric_cols[3].metric("Size", readable_size(uploaded_file.size))

            score_col, detail_col = st.columns([0.42, 0.58])

            with score_col:
                st.subheader("Class Scores")
                for label, score in result.scores:
                    st.progress(score, text=f"{label}: {score:.1%}")

            with detail_col:
                text_tab, explanation_tab = st.tabs(["Extracted Text", "Explanation"])

                with text_tab:
                    st.text_area("Preview", value=text, height=340)

                with explanation_tab:
                    if enable_genai:
                        with st.spinner("Generating explanation..."):
                            explanation = generate_classification_explanation(
                                text=text,
                                predicted_label=result.label,
                                confidence=result.score,
                            )
                        st.write(explanation)
                    else:
                        st.info(
                            "Turn on GenAI explanation in the sidebar to generate a narrative reason."
                        )
    finally:
        temp_path.unlink(missing_ok=True)
