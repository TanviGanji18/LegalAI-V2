
"""
Independent LegalAI inference engine.

No TensorFlow, Joblib, training data,
or pickle deserialization required.
"""

import json
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer


DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models" / "v2" / "release"
)

MAX_TEXT_LENGTH = 200000


class LegalAIClassifier:

    def __init__(self, model_dir=None):

        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else DEFAULT_MODEL_DIR
        )

        self.metadata = json.loads(
            (self.model_dir / "metadata.json")
            .read_text(encoding="utf-8")
        )

        vocabulary = json.loads(
            (self.model_dir / "vocabulary.json")
            .read_text(encoding="utf-8")
        )

        self.classes = self.metadata["classes"]

        config = self.metadata["vectorizer_config"].copy()

        config["ngram_range"] = tuple(
            config["ngram_range"]
        )

        self.vectorizer = TfidfVectorizer(
            **config,
            vocabulary=vocabulary,
            dtype=np.float32
        )

        with np.load(
            self.model_dir / "weights.npz",
            allow_pickle=False
        ) as weights:

            idf = weights["idf"]
            self.coefficients = weights["coefficients"]
            self.intercept = weights["intercept"]

        feature_count = len(vocabulary)
        class_count = len(self.classes)

        if sorted(vocabulary.values()) != list(
            range(feature_count)
        ):
            raise ValueError("Invalid vocabulary indices.")

        if idf.shape != (feature_count,):
            raise ValueError("Invalid IDF dimensions.")

        if self.coefficients.shape != (
            class_count, feature_count
        ):
            raise ValueError("Invalid coefficient dimensions.")

        if self.intercept.shape != (class_count,):
            raise ValueError("Invalid intercept dimensions.")

        for array in [
            idf, self.coefficients, self.intercept
        ]:

            if not np.isfinite(array).all():
                raise ValueError("Invalid model weights.")

        self.vectorizer.idf_ = idf

    def predict(self, text, top_k=3):

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        text = text.strip()

        if not text:
            raise ValueError("Input text cannot be empty.")

        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError("Input exceeds maximum length.")

        if not isinstance(top_k, int) or not (
            1 <= top_k <= len(self.classes)
        ):
            raise ValueError("Invalid top_k value.")

        features = self.vectorizer.transform([text])

        if features.nnz == 0:

            return {
                "status": "insufficient_input",
                "predicted_label": None,
                "message": (
                    "No recognized vocabulary was found."
                ),
                "requires_human_review": True
            }

        scores = np.asarray(
            features @ self.coefficients.T
            + self.intercept
        )[0]

        ranked_indices = np.argsort(
            -scores, kind="stable"
        )

        best_index = ranked_indices[0]

        alternatives = [
            {
                "label": self.classes[index],
                "decision_score": round(
                    float(scores[index]), 6
                )
            }
            for index in ranked_indices[:top_k]
        ]

        margin = float(
            scores[ranked_indices[0]]
            - scores[ranked_indices[1]]
        )

        return {
            "status": "success",
            "model": "LegalAI",
            "version": self.metadata["version"],
            "predicted_label": self.classes[best_index],
            "top_predictions": alternatives,
            "decision_margin": round(margin, 6),
            "score_type": "uncalibrated_svm_decision_score",
            "input_word_count": len(text.split()),
            "requires_human_review": True,
            "disclaimer": (
                "Experimental citation relationship prediction. "
                "Not a legal verdict or legal advice."
            )
        }

    def get_model_info(self):

        return self.metadata


if __name__ == "__main__":

    model = LegalAIClassifier()

    sample = (
        "The court followed the principles established "
        "in the previous judgment."
    )

    result = model.predict(sample)

    print(json.dumps(result, indent=4))
