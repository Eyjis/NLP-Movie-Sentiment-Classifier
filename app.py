import argparse
import os
import sys

import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = {
    "unigram": os.path.join(BASE_DIR, "models", "unigram_model.pkl"),
    "bigram": os.path.join(BASE_DIR, "models", "bigram_model.pkl"),
}

LABEL_MAP = {
    "pos": "Positive",
    "positive": "Positive",
    "neg": "Negative",
    "negative": "Negative",
}


def load_models(paths):
    models = {}
    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model file not found: {path}\n"
                "Ensure unigram_model.pkl and bigram_model.pkl are placed inside models/."
            )
        try:
            models[name] = joblib.load(path)
        except Exception as err:  # damaged file or incompatible library version
            raise RuntimeError(
                f"Could not load {path} ({type(err).__name__}: {err}).\n"
                "Download the file again from the repository and install the pinned libraries "
                "with: pip install -r requirements.txt"
            ) from err
    return models


def normalize_label(raw_label):
    return LABEL_MAP.get(str(raw_label).strip().lower(), str(raw_label))


def predict_review(model, text):
    vectorizer = model.steps[0][1]
    classifier = model.steps[1][1]

    X = vectorizer.transform([text])
    raw_pred = classifier.predict(X)[0]
    probs = classifier.predict_proba(X)[0]

    label = normalize_label(raw_pred)
    confidence = float(np.max(probs)) * 100

    classes_norm = [normalize_label(c) for c in classifier.classes_]
    pos_idx = classes_norm.index("Positive")
    neg_idx = classes_norm.index("Negative")

    feature_names = vectorizer.get_feature_names_out()
    nonzero_indices = X.nonzero()[1]
    if len(nonzero_indices) == 0:
        # None of the words were seen in training: the model has no evidence,
        # so report "Unknown" instead of the 50/50 tie-break label.
        label = "Unknown"
    if len(nonzero_indices) > 0:
        log_odds = (
            classifier.feature_log_prob_[pos_idx, nonzero_indices]
            - classifier.feature_log_prob_[neg_idx, nonzero_indices]
        )
        ranked = sorted(
            zip(feature_names[nonzero_indices], log_odds),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:4]
        top_cues = [f"{word} ({score:+.2f})" for word, score in ranked]
    else:
        top_cues = ["No known vocabulary features matched"]

    return {
        "label": label,
        "confidence": confidence,
        "pos_prob": float(probs[pos_idx]) * 100,
        "neg_prob": float(probs[neg_idx]) * 100,
        "top_cues": top_cues,
    }


def display_result(title, result):
    print(f"\n--- {title} ---")
    if result["label"] == "Unknown":
        print("Sentiment    : Unknown (no word in this text was seen during training)")
    else:
        print(f"Sentiment    : {result['label']} ({result['confidence']:.2f}% confidence)")
    print(f"Probabilities: Positive = {result['pos_prob']:.2f}% | Negative = {result['neg_prob']:.2f}%")
    print(f"Key Features : {', '.join(result['top_cues'])}")


def compare_models(models, review):
    res_u = predict_review(models["unigram"], review)
    res_b = predict_review(models["bigram"], review)
    display_result("Unigram Model", res_u)
    display_result("Bigram Model", res_b)

    print("\n--- Comparison Summary ---")
    if res_u["label"] == res_b["label"]:
        print(f"Agreement: Both models predict [{res_b['label']}].")
    else:
        print(
            f"Disagreement: Unigram predicts [{res_u['label']}] "
            f"while Bigram predicts [{res_b['label']}]."
        )


def main():
    parser = argparse.ArgumentParser(description="Label a movie review as Positive or Negative.")
    parser.add_argument(
        "--review",
        help='Classify one review and exit, e.g. python app.py --review "A brilliant film."',
    )
    args = parser.parse_args()

    # Never crash on characters the terminal cannot show (e.g. emoji in some Windows consoles)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    print("=" * 60)
    print("Movie Review Sentiment Classifier (Unigram vs. Bigram)")
    print("=" * 60)

    try:
        models = load_models(MODEL_PATHS)
        print("Models loaded successfully from 'models/'.\n")
    except (FileNotFoundError, RuntimeError) as err:
        print(f"[Error] {err}")
        return

    if args.review is not None:
        if not args.review.strip():
            print("Review text cannot be empty.")
            return
        print(f"Review: {args.review.strip()}")
        compare_models(models, args.review.strip())
        return

    try:
        run_menu(models)
    except EOFError:  # input closed (e.g. Ctrl+Z / Ctrl+D)
        print("\nExiting Sentiment Classifier. Goodbye!")


def run_menu(models):
    while True:
        print("\nChoose mode:")
        print("  [1] Unigram Model")
        print("  [2] Bigram Model")
        print("  [3] Compare Both Models Side-by-Side")
        print("  [q] Quit")

        choice = input("\nEnter your choice (1/2/3/q): ").strip().lower()
        if choice == "q":
            print("Exiting Sentiment Classifier. Goodbye!")
            break

        if choice not in {"1", "2", "3"}:
            print("Invalid choice. Please enter 1, 2, 3, or q.")
            continue

        review = input("\nEnter movie review text: ").strip()
        if not review:
            print("Review text cannot be empty. Please try again.")
            continue

        if choice == "1":
            res_u = predict_review(models["unigram"], review)
            display_result("Unigram Model", res_u)

        elif choice == "2":
            res_b = predict_review(models["bigram"], review)
            display_result("Bigram Model", res_b)

        elif choice == "3":
            compare_models(models, review)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C at any point
        print("\nExiting Sentiment Classifier. Goodbye!")
