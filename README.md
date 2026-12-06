# Amazon Review Sentiment Analyzer

A Streamlit application that predicts an Amazon product review's star rating (1–5) and maps it to a sentiment label.

## Features

- Enter a review in a Streamlit interface.
- Apply the text-cleaning steps used in the model-building notebook.
- Transform the cleaned text with the saved TF-IDF vectorizer.
- Predict a 1–5 star rating with the saved classifier.
- Display Positive (4–5), Neutral (3), or Negative (1–2).
- Display per-rating model probabilities when the classifier supports `predict_proba`.

## Project structure

```text
NLP_model/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── models/
│   ├── sentiment_model.pkl
│   └── vectorizer.pkl
└── NLP_Model/
    └── Text Data Modelling/
        ├── EDA and Feature Engineering.ipynb
        └── Model _Building and Evaluation.ipynb
```

The original notebooks and original artifact copies are retained under `NLP_Model/Text Data Modelling/`. The deployment app uses the copies in `models/`.

## Run locally

Use Python 3.11 or another Python version supported by the pinned dependencies.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/
2. Choose **Create app**.
3. Select this repository and the `main` branch.
4. Set **Main file path** to `app.py`.
5. Deploy.

## Important model-artifact notes

- `sentiment_model.pkl` and `vectorizer.pkl` must come from the same training run.
- The app checks that the model's expected feature count matches the vectorizer vocabulary size.
- The preprocessing function intentionally mirrors the `clean_text` function in the model-building notebook. The previous app applied stopword removal and stemming, which did not match that notebook's model-training preprocessing.
- The dependency pins preserve the versions specified in the existing project requirements. If the pickle files were trained with a different scikit-learn version, regenerate both artifacts in the pinned environment or update the pin to the actual training version.
- Only load pickle/joblib artifacts from a source you trust. These formats can execute code when loaded.
- The original Amazon review dataset is not required to run predictions because the trained model and vectorizer are included.

## Model interpretation

The classifier predicts one of the original 1–5 review scores. Sentiment is derived from that score:
- 1 or 2 → Negative
- 3 → Neutral
- 4 or 5 → Positive

The output is a model estimate and should not be treated as a guaranteed assessment of a review.
