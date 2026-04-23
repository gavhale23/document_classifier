# Document Classifier System

A deep-learning and generative-AI starter project for classifying documents such as resumes, invoices, legal documents, medical records, academic papers, and business reports.

## Features

- Upload `.txt`, `.pdf`, `.docx`, `.png`, `.jpg`, and `.jpeg` files
- Extract text from documents
- Classify documents using a fine-tuned BERT model when trained
- Fall back to a lightweight baseline or BERT-family zero-shot transformer model
- Optional GenAI explanation when `OPENAI_API_KEY` is configured
- Simple Streamlit user interface
- Clean Python package structure for future training and deployment

## Project Structure

```text
document-classifier/
  app.py
  requirements.txt
  .env.example
  data/
    sample_documents/
  src/
    document_classifier/
      __init__.py
      classifier.py
      config.py
      extractor.py
      genai.py
      labels.py
      preprocessing.py
  scripts/
    train_bert.py
    train_baseline.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For BERT classification:

```bash
pip install -r requirements-deep-learning.txt
```

For a trainable Keras deep-learning model:

```bash
pip install -r requirements-deep-learning-tensorflow.txt
```

For GenAI explanations:

```bash
pip install -r requirements-genai.txt
```

Optional: copy `.env.example` to `.env` and add your API key if you want GenAI explanations.

```bash
copy .env.example .env
```

## Run The App

```bash
streamlit run app.py
```

## Train On Your Dataset

Your CSV should contain `text` and `label` columns.

BERT model:

```bash
python scripts/train_bert.py --data "C:\Users\saksh\Downloads\document_classification_dataset.csv"
```

The BERT model is saved to `models/bert_document_classifier`, and the app will use it automatically.

Keras deep-learning model:

```bash
python scripts/train_deep_learning.py --data "C:\Users\saksh\Downloads\document_classification_dataset.csv"
```

The deep-learning model is saved to `models/deep_document_classifier`, and the app will use it automatically.

Lightweight fallback model:

```bash
python scripts/train_baseline.py --data "C:\Users\saksh\Downloads\document_classification_dataset.csv"
```

The fallback model is saved to `models/document_classifier.json`.

## How It Works

1. The user uploads a document.
2. Text is extracted from the file.
3. Text is cleaned and shortened to fit model limits.
4. The app uses the first available classifier in this order:
   - Fine-tuned BERT model from `models/bert_document_classifier`
   - Keras deep-learning model from `models/deep_document_classifier`
   - Lightweight baseline model from `models/document_classifier.json`
   - BERT-family zero-shot transformer model
   - Keyword fallback
5. If enabled, a GenAI model explains why the document belongs to that class.

## Custom Labels

Edit `src/document_classifier/labels.py` to change the document classes.

## Notes

- If transformer dependencies are not installed, the app uses the trained lightweight baseline or keyword fallback so the project still runs.
- The first BERT training or transformer run may download a model from Hugging Face.
- Image OCR requires Tesseract installed locally for best results.
- The included baseline training script is for future supervised training when you collect labeled data.
