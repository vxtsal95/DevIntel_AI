
import csv
import json
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from core import DATA


# ==========================================
# Classifier Training
# ==========================================

def train():

    # Load dataset
    with (DATA / "classifier.csv").open(
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    X = [row["question"] for row in rows]
    y = [int(row["label"]) for row in rows]

    # ==========================================
    # Dataset Splitting (60:20:20)
    # ==========================================

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        stratify=y,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=42
    )

    # ==========================================
    # Hyperparameter Tuning
    # ==========================================

    best = None

    for C in [0.1, 1, 10]:

        model = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2)
            ),
            LogisticRegression(
                C=C,
                max_iter=1000
            )
        )

        # Train model
        model.fit(X_train, y_train)

        # Validation prediction
        val_predictions = model.predict(X_val)

        # Calculate macro F1-score
        score = classification_report(
            y_val,
            val_predictions,
            output_dict=True,
            zero_division=0
        )["macro avg"]["f1-score"]

        # Select best model
        if best is None or score > best[0]:
            best = (score, C, model)

    # ==========================================
    # Best Model Selection
    # ==========================================

    score, C, model = best

    # Test prediction
    predictions = model.predict(X_test)

    # ==========================================
    # Save Trained Model
    # ==========================================

    joblib.dump(
        model,
        DATA / "classifier.joblib"
    )

    # ==========================================
    # Evaluation Report
    # ==========================================

    report = {
        "C": C,

        "validation_macro_f1": score,

        "test": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).tolist(),

        "split_sizes": [
            len(X_train),
            len(X_val),
            len(X_test)
        ]
    }

    # Save evaluation report
    (DATA / "classifier_results.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # Display evaluation report
    print(json.dumps(report, indent=2))


# ==========================================
# Main Execution
# ==========================================

if __name__ == "__main__":
    train()
