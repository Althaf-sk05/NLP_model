from pathlib import Path

import joblib
import streamlit as st

from src.preprocessing import preprocess_text

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"


st.set_page_config(
    page_title="Amazon Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the trained NLP model...")
def load_artifacts():
    """Load the model and its matching TF-IDF vectorizer once per app session."""
    model_path = MODEL_DIR / "sentiment_model.pkl"
    vectorizer_path = MODEL_DIR / "vectorizer.pkl"

    missing = [str(path.relative_to(ROOT_DIR)) for path in (model_path, vectorizer_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    model_features = getattr(model, "n_features_in_", None)
    vocabulary = getattr(vectorizer, "vocabulary_", None)
    vectorizer_features = len(vocabulary) if vocabulary is not None else None

    if (
        model_features is not None
        and vectorizer_features is not None
        and int(model_features) != int(vectorizer_features)
    ):
        raise ValueError(
            "The saved model and TF-IDF vectorizer do not match: "
            f"model expects {model_features} features, but the vectorizer has "
            f"{vectorizer_features}. Re-export both artifacts from the same training run."
        )

    return model, vectorizer


def sentiment_label(rating: int) -> str:
    if rating in (4, 5):
        return "Positive"
    if rating in (1, 2):
        return "Negative"
    return "Neutral"


def main():
    st.title("🛍️ Amazon Review Sentiment Analyzer")
    st.caption("NLP-powered review rating prediction using your trained machine-learning model.")

    with st.sidebar:
        st.header("About this app")
        st.write(
            "Enter an Amazon-style product review to estimate its star rating "
            "and sentiment category."
        )
        st.divider()
        st.markdown("**Rating interpretation**")
        st.markdown("- ⭐ 1–2: Negative\n- ⭐ 3: Neutral\n- ⭐ 4–5: Positive")
        st.caption("Predictions are estimates from a machine-learning model, not verified customer opinions.")

    try:
        model, vectorizer = load_artifacts()
    except Exception as exc:
        st.error("The model could not be loaded.")
        st.exception(exc)
        st.info(
            "Check that both files exist in the models/ folder and were exported "
            "together using a compatible scikit-learn version."
        )
        st.stop()

    st.subheader("Analyze a product review")
    with st.form("review_form"):
        review = st.text_area(
            "Paste your review",
            placeholder="Example: The product quality is excellent and delivery was quick...",
            height=160,
            max_chars=5000,
        )
        submitted = st.form_submit_button("Analyze review", type="primary", use_container_width=True)

    if submitted:
        if not review.strip():
            st.warning("Please enter a review before analyzing.")
            return

        cleaned_review = preprocess_text(review)
        if not cleaned_review:
            st.warning("The review contains no usable text after preprocessing. Please try another review.")
            return

        try:
            features = vectorizer.transform([cleaned_review])
            if features.nnz == 0:
                st.warning(
                    "The review contains no words recognized by the trained vocabulary. "
                    "The prediction may be unreliable."
                )

            prediction = int(model.predict(features)[0])
            if prediction not in (1, 2, 3, 4, 5):
                st.error(f"The model returned an unexpected rating: {prediction}. Expected a rating from 1 to 5.")
                return

            sentiment = sentiment_label(prediction)
            st.divider()
            st.subheader("Prediction")
            left, middle, right = st.columns(3)
            left.metric("Predicted rating", f"{prediction}/5")
            middle.metric("Sentiment", sentiment)
            right.metric("Review length", f"{len(review.split())} words")

            st.markdown(f"### {'⭐' * prediction}  {sentiment}")
            st.progress(prediction / 5, text=f"Rating scale: {prediction} out of 5 stars")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)[0]
                classes = getattr(model, "classes_", range(1, len(probabilities) + 1))
                probability_data = [
                    {"Rating": f"{int(label)} stars", "Probability": float(probability)}
                    for label, probability in zip(classes, probabilities)
                ]
                st.markdown("**Model probability by rating**")
                st.dataframe(probability_data, use_container_width=True, hide_index=True)
                st.bar_chart(
                    {
                        "Rating": [row["Rating"] for row in probability_data],
                        "Probability": [row["Probability"] for row in probability_data],
                    },
                    x="Rating",
                    y="Probability",
                    y_label="Probability",
                )

            with st.expander("See the text used by the model"):
                st.write(cleaned_review)

            st.caption(
                "This is an automated estimate. A predicted rating or sentiment may differ "
                "from a human reader's interpretation."
            )
        except Exception as exc:
            st.error("Prediction failed.")
            st.exception(exc)


if __name__ == "__main__":
    main()
