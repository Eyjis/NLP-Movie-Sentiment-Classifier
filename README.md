# Movie Review Sentiment Classifier: Comparing Bag-of-Words and Bigram Features with Naive Bayes

A sentiment analysis project comparing **Unigram (Bag-of-Words)** and **Bigram** feature representations using Multinomial Naive Bayes on the NLTK Movie Reviews dataset.

Course project for **CS1763 Natural Language Processing**, Al-Baha University (Problem A2: Review sentiment).

## Team Members
* **Ibrahem Khaled AL-Ghamdi**: Data Preparation & Preprocessing
* **Abdullah Ibrahim Alzahrani**: Unigram Model Implementation
* **Yazeed Alzahrani**: Bigram Model Implementation
* **Mohammed Abdullah Al-Zahrani**: Model Evaluation & Error Analysis
* **Essa Fayez Al-Zahrani**: Prediction Interface (`app.py`) & Project Documentation

---

## Task Definition

| | |
| :--- | :--- |
| **Input** | The raw text of one English movie review |
| **Output** | The label `positive` or `negative` |
| **Main metric** | Accuracy on 400 held-out test reviews, plus macro precision, recall, F1 and the confusion matrix |
| **Question** | Do bigram features help Naive Bayes more than single words, and where does it still fail? |

---

## Dataset

| | |
| :--- | :--- |
| **Name** | Sentiment Polarity Dataset v2.0, loaded as the NLTK `movie_reviews` corpus |
| **Authors** | Bo Pang and Lillian Lee (Cornell University) |
| **Source** | https://www.cs.cornell.edu/people/pabo/movie-review-data/ |
| **Version** | v2.0, released June 2004 |
| **Size** | 2,000 reviews: 1,000 positive and 1,000 negative |
| **Terms of use** | No formal license is attached. The authors publish the data for use in sentiment-analysis experiments and ask users to cite the dataset version (Pang & Lee, 2004). NLTK redistributes it with the authors' permission. We use it for non-commercial coursework only. |
| **Download** | `nltk.download("movie_reviews")`, first recorded on 2026-12-07 in `data/dataset_info.json` |

**Data check** (`notebooks/data_cleaning.ipynb`). No missing labels, no empty reviews, no duplicate reviews (exact or after lower-casing and collapsing spaces), and no texts with conflicting labels. The shortest review has 17 words (`neg/cv506_17521.txt`); it is a real, complete review, so it was kept.

**Cleaning.** Lower-casing, keeping only letters, digits and apostrophes, and collapsing spaces. The result is saved as the `clean_text` column of `data/cleaned_dataset.csv`. The models apply `CountVectorizer` to the original text, which already lower-cases and ignores punctuation; training them on `clean_text` instead gives the same test accuracy (82.00% and 86.00%).

**Split.** One stratified 80/20 split with **random seed 42**: 1,600 training reviews (800 / 800) and 400 test reviews (200 / 200). The split is saved in `data/train_test_split.csv`, and both model notebooks check that they use exactly this split.

![Dataset Analysis](results/dataset_analysis.png)

---

## Method

| Model | Features | Settings |
| :--- | :--- | :--- |
| **Majority baseline** | none | Always predicts the most common training label. The training data is balanced (800 / 800), so the tie goes to the first label alphabetically: `negative` |
| **Unigram (delivered)** | single words, raw counts | `CountVectorizer()`, `MultinomialNB(alpha=2.0)` |
| **Unigram (same settings)** | single words | Exactly the bigram settings below. Only the n-gram range differs (one-change experiment) |
| **Bigram (delivered)** | single words + word pairs | `CountVectorizer(ngram_range=(1, 2), binary=True)`, `MultinomialNB(alpha=1.0)` |

* The bigram settings were chosen in `bigram_model.ipynb` with **5-fold cross-validation on the training data only**, from a grid of 36 settings (`min_df`, stop words, binary vs. counts, `alpha`). See `data/bigram_experiment_results.csv`. Because `alpha = 1.0` is the largest value in that grid, the notebook also checks larger values on the training data (1.5: 87.00%, 2.0: 86.06% CV accuracy). The differences are smaller than the spread between folds (standard deviation 1.0 to 1.6 points), so the setting was kept.
* The **test set was used only for the final scores**. No setting was chosen by looking at test results.
* The two delivered models differ in more than the n-gram range (counting and smoothing too). The **same settings** unigram model removes those differences, so its gap to the bigram model measures the effect of bigram features alone.

---

## Evaluation Results (400 Test Reviews)

| Model | CV Accuracy (train) | Test Accuracy | Precision | Recall | F1-Score | Confusion Matrix (TN / FP / FN / TP) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority baseline | 50.00% | 50.00% | 25.00% | 50.00% | 0.3333 | 200 / 0 / 200 / 0 | 200 |
| Unigram (delivered) | 82.88% | 82.00% | 82.05% | 82.00% | 0.8199 | 160 / 40 / 32 / 168 | 72 |
| Unigram (same settings) | 84.25% | 82.75% | 82.76% | 82.75% | 0.8275 | 167 / 33 / 36 / 164 | 69 |
| **Bigram (delivered)** | **86.44%** | **86.00%** | **86.29%** | **86.00%** | **0.8597** | **163 / 37 / 19 / 181** | **56** |

Precision, recall and F1 are macro averages over the two classes.

**Key findings**
* Both Naive Bayes models beat the baseline by more than 30 percentage points.
* **Delivered models:** bigram features raise accuracy from 82.00% to 86.00% (+4.0 percentage points) and cut errors from 72 to 56, mostly false negatives (32 to 19). On the reviews where the two models disagree, the bigram model fixes 22 and breaks 6 (exact McNemar test, p = 0.004).
* **One-change experiment (only the n-gram range changes):** the gain is +3.25 percentage points (82.75% to 86.00%). The bigram model fixes 22 reviews and breaks 9 (p = 0.029). The same gap appears in cross-validation on the training data (84.25% vs. 86.44%), and even the best unigram setting from the same grid (84.56% CV) stays below the bigram model.

![Confusion Matrices Comparison](results/confusion_matrices_comparison.png)

### Most informative features

Naive Bayes features that point most strongly to each class (bigram model, features seen in at least 20 training reviews; full lists in `results/top_features.csv`):

* **Positive:** *is terrific, outstanding, finest, marvelous, magnificent, everything from, the finest, of war, wonderfully, is great*
* **Negative:** *this mess, ludicrous, not funny, as bad, boring and, turkey, waste of, insulting, idiotic, stupidity*

Pairs like *not funny* and *waste of* cannot be represented by single-word features.

---

## Error Analysis Summary

Across the 400 test reviews, **78 reviews** were misclassified by at least one of the two delivered models:
* **50 reviews** were misclassified by both models.
* **22 reviews** were misclassified by Unigram only (fixed by Bigram).
* **6 reviews** were misclassified by Bigram only.

We drew a sample of **20 misclassified reviews** with seed 42 (10 wrong for both models, 5 wrong for Unigram only, 5 wrong for Bigram only), read each one, and gave it an error type and a written reason (`data/error_analysis_sample_20_annotated.csv`):

| Error Category | Count | Percentage |
| :--- | :---: | :---: |
| Mixed sentiment / contrast | 12 | 60.0% |
| Sarcasm / irony | 3 | 15.0% |
| Negation / contextual polarity | 3 | 15.0% |
| Sentiment reversal / temporal shift | 2 | 10.0% |

Among the 5 sampled reviews that only the Unigram model got wrong, 2 were negation / contextual polarity cases, 1 sarcasm, 1 sentiment reversal and 1 mixed sentiment. Mixed sentiment is the most common problem for both models: long reviews that praise some parts of a film and criticise others.

![Manual Error Types Distribution](results/manual_error_types_distribution.png)

---

## Example: the Tool on New Reviews

```text
$ python app.py --review "A brilliant film with wonderful acting and a moving story."

--- Unigram Model ---
Sentiment    : Positive (93.57% confidence)
Probabilities: Positive = 93.57% | Negative = 6.43%
Key Features : brilliant (+0.99), wonderful (+0.96), moving (+0.43), acting (-0.25)

--- Bigram Model ---
Sentiment    : Positive (99.92% confidence)
Probabilities: Positive = 99.92% | Negative = 0.08%
Key Features : and moving (+1.89), brilliant film (+1.33), brilliant (+1.02), wonderful (+0.83)

--- Comparison Summary ---
Agreement: Both models predict [Positive].
```

**One thing that does not work:** *"I expected to hate it, but honestly it was not bad."* is labelled **Negative** by both models (Unigram 84.46%, Bigram 91.06%). The tool's *Key Features* show why: the single word *bad* pulls strongly towards negative in both models (−1.15 and −0.73), and the bigram model also reads *but honestly* (−1.16) and *expected to* (−0.63) as negative. The pair *not bad* is almost neutral in the bigram model (+0.02), so the negation does not cancel *bad*. Word pairs capture some negation (*not funny* is strongly negative), but not all of it.

---

## Repository Structure
```text
├── app.py                                        # Prediction tool (interactive, or --review "text")
├── requirements.txt                              # Python dependencies
├── README.md                                     # This file
├── .gitignore                                    # Ignores Python and Jupyter cache folders
├── data/
│   ├── dataset_info.json                         # Dataset source, version, terms of use, download date
│   ├── cleaned_dataset.csv                       # All 2,000 reviews: original text, cleaned text, label
│   ├── train_test_split.csv                      # Saved split (seed 42): train / test for every review
│   ├── baseline_predictions.csv                  # Majority-baseline test predictions
│   ├── unigram_predictions.csv                   # Unigram (delivered) test predictions (400 reviews)
│   ├── bigram_predictions.csv                    # Bigram test predictions (400 reviews)
│   ├── unigram_same_settings_predictions.csv     # One-change unigram test predictions
│   ├── bigram_experiment_results.csv             # Cross-validation grid, unigram + bigram features
│   ├── unigram_experiment_results.csv            # Cross-validation grid, unigram features only
│   ├── comparison_results.csv                    # Baseline, Unigram and Bigram test metrics
│   ├── error_analysis_results.csv                # All 78 misclassified reviews with error cues
│   ├── all_misclassified_reviews_with_text.csv   # The same 78 reviews with their error group
│   ├── unigram_only_errors.csv                   # 22 reviews misclassified only by Unigram
│   ├── bigram_only_errors.csv                    # 6 reviews misclassified only by Bigram
│   ├── error_analysis_sample_20.csv              # The 20 sampled errors (before manual labelling)
│   ├── error_analysis_sample_20_annotated.csv    # The 20 errors with manual error types and reasons
│   └── manual_error_summary.csv                  # Breakdown of manual error categories
├── models/
│   ├── unigram_model.pkl                         # Trained Unigram pipeline (vectorizer + Naive Bayes)
│   └── bigram_model.pkl                          # Trained Bigram pipeline (vectorizer + Naive Bayes)
├── notebooks/
│   ├── data_cleaning.ipynb                       # 1. Data check, cleaning, statistics, saved split, dataset source
│   ├── bigram_model.ipynb                        # 2. Bigram tuning (CV), bigram model and its predictions
│   ├── baseline_unigram_and_comparison.ipynb     # 3. Baseline, unigram models, one-change test, significance, features
│   ├── evaluation.ipynb                          # 4. Metrics table and confusion matrices
│   └── error_analysis.ipynb                      # 5. Automatic and manual error analysis
└── results/
    ├── results_summary.csv                       # CV and test scores of all four models
    ├── mcnemar_tests.csv                         # Significance tests
    ├── top_features.csv                          # Most informative features per class
    ├── dataset_analysis.png                      # Class distribution and review lengths
    ├── confusion_matrices_comparison.png         # Side-by-side confusion matrices
    └── manual_error_types_distribution.png       # Distribution of manual error categories
```

---

## How to Run Locally

**Requires Python 3.11 or newer** (check with `python --version`): the models were saved with scikit-learn 1.9.1, which is pinned in `requirements.txt` and is not available for Python 3.10 or older. scikit-learn 1.9.1 has ready-made packages for Windows, macOS and Linux on Python 3.11 to 3.14.

Tested from a fresh copy of this repository on Python 3.11, 3.12 and 3.13, with the newest libraries and with older ones (NumPy 1.26, pandas 2.1): every notebook runs without errors and gives the same predictions and results.

1. **Install dependencies** in a clean virtual environment, so other Python projects on your computer cannot interfere:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate             # Windows (Command Prompt)
   source .venv/bin/activate          # macOS / Linux
   python -m pip install -r requirements.txt
   ```
   On Windows, if `python` is not recognised, use `py` instead. If `jupyter` is not recognised in the next step, write `python -m jupyter` instead of `jupyter`.

2. **Reproduce all results from scratch** (about 7 minutes; run in this order):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/data_cleaning.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/bigram_model.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/baseline_unigram_and_comparison.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/error_analysis.ipynb
   ```
   You can also open the notebooks in Jupyter and choose *Run All* in the same order. Each notebook reads the files written by the ones before it (see the next section), so the order matters.

3. **Launch the prediction tool:**
   ```bash
   python app.py
   ```
   Choose a model, then type any movie review. To label one review without the menu:
   ```bash
   python app.py --review "A brilliant film with wonderful acting and a moving story."
   ```

---

## How the Files Connect

Only `data_cleaning.ipynb` downloads the corpus. Every later step reads the files written by the step before it, and the two model notebooks check that they use exactly the saved split.

```mermaid
flowchart TD
    NLTK[("NLTK movie_reviews corpus")] --> DC["data_cleaning.ipynb (step 1)"]
    DC --> CD["data/cleaned_dataset.csv<br/>data/train_test_split.csv"]
    CD --> BG["bigram_model.ipynb (step 2)"]
    BG --> BO["models/bigram_model.pkl<br/>data/bigram_predictions.csv<br/>data/bigram_experiment_results.csv"]
    CD --> CMP["baseline_unigram_and_comparison.ipynb (step 3)"]
    BO --> CMP
    CMP --> UO["models/unigram_model.pkl<br/>data/unigram_predictions.csv<br/>data/baseline_predictions.csv<br/>results/results_summary.csv"]
    UO --> EV["evaluation.ipynb (step 4)"]
    BO --> EV
    UO --> EA["error_analysis.ipynb (step 5)"]
    BO --> EA
    CD --> EA
    MAN["data/error_analysis_sample_20_annotated.csv<br/>written by hand"] --> EA
    UO --> APP["app.py (prediction tool)"]
    BO --> APP
```

`error_analysis_sample_20_annotated.csv` is the only file written by hand: the team read the 20 reviews in `error_analysis_sample_20.csv` and added an error type and a reason to each.

---

## References
* Pang, B. and Lee, L. (2004). A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts. *Proceedings of the ACL*. (Dataset v2.0)
* Pang, B., Lee, L. and Vaithyanathan, S. (2002). Thumbs up? Sentiment Classification using Machine Learning Techniques. *Proceedings of EMNLP*.
* Bird, S., Klein, E. and Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly. (NLTK)
* Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

## AI Tool Declaration
We used Claude (Anthropic) to review this repository against the course requirements, to write `notebooks/baseline_unigram_and_comparison.ipynb`, to connect the notebooks so each reads the previous step's files (removing sample, failed and Google Drive cells and fixing file names and paths in the data-cleaning, bigram, evaluation and error-analysis notebooks), to add step-by-step explanations and read-only checks to the bigram notebook, to update `app.py` (the `--review` option, the "Unknown" result and handling of wrong input), and to draft this README. Every number above comes from running the code in this repository. We are responsible for the content and quality of the submitted work.
