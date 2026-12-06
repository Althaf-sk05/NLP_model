import re


def preprocess_text(text: str) -> str:
    """
    Clean review text using the same steps shown in the model-building notebook:
    lowercase, remove HTML and URLs, replace non-letters, and normalize spaces.

    Do not add stemming or stopword removal here unless the vectorizer is retrained
    with that exact same preprocessing pipeline.
    """
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
