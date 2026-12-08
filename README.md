# DevMatch AI - ML Pipeline (Project 2)

Predicts whether a public GitHub repository is **beginner-friendly** (it has at least one
open "good first issue") using an end-to-end Scikit-learn pipeline. The saved model is used
by a Streamlit app that can score a single repository or rank live GitHub search results.


## Team

| Role | Work |
|---|---|
| Member 1 (Hira Nadeem) | Data collection, target and features, train/test split, preprocessing, `Pipeline`, `GridSearchCV`, model comparison |
| Member 2 (Noor Alishba) | Test-set evaluation, confusion matrix, saving the model, loading it in the app (`predict.py`, `app.py`), README run steps |
| Both | Defining the target label and avoiding features that leak it |

## Project structure

```
src/extract.py                    fetch repositories from the GitHub REST API
src/predict.py                    load the saved model and predict for any repository
notebooks/project2.ipynb          Member 1: data, pipeline, GridSearchCV, model comparison
notebooks/member2_evaluation.ipynb  Member 2: test evaluation, confusion matrix, saved model
app.py                            Streamlit app
models/                           saved model (devmatch_model.joblib) and metrics.json
data/raw/repos_raw.csv            dataset of 1200 repositories
requirements.txt                  pinned dependencies
```

## Data and target

- **Source:** GitHub REST API, 8 languages (Python, JavaScript, Java, TypeScript, C++, Go, Rust, C#), repositories with 50 to 10,000 stars.
- **Target:** `is_beginner_friendly = good_first_issue_count >= 1`. The count itself is never used as a feature.
- **Excluded columns:** `open_issues` (it includes good first issues, so it would leak the target) and `watchers` (identical to `stars`).
- **Class balance:** 630 beginner-friendly and 570 other repositories (52.5% / 47.5%).

## ML pipeline

- **Features:** stars, forks, size, repository age, days since the last push, topics count, description length, wiki/projects/discussions/license flags, language.
- **Split:** stratified 80/20 split (960 training rows, 240 test rows), `random_state=42`.
- **Preprocessing (`ColumnTransformer`):**
  - numeric: `SimpleImputer(median)` + `StandardScaler`
  - binary: `SimpleImputer(most_frequent)`
  - language: `SimpleImputer(most_frequent)` + `OneHotEncoder`
- **Model selection:** `Pipeline` + `GridSearchCV` (5-fold stratified CV, scoring = F1) over Logistic Regression and Random Forest.
- **Best model:** Random Forest with `n_estimators=300`, `max_depth=None`, `min_samples_leaf=1` (CV F1 about 0.815).
- **Final evaluation:** the held-out test set is used only once, after the model is chosen.

## Results

### Model comparison (5-fold CV on the training set)

| Model | Accuracy | F1 |
|---|---|---|
| Majority-class baseline | 0.525 +/- 0.002 | 0.689 +/- 0.002 |
| Logistic Regression | 0.639 +/- 0.046 | 0.662 +/- 0.034 |
| Random Forest (default) | 0.793 +/- 0.029 | 0.805 +/- 0.024 |
| Random Forest (tuned) | 0.802 +/- 0.023 | 0.815 +/- 0.018 |

The baseline reaches a high F1 only because it predicts "beginner-friendly" for every
repository (recall 1.0), so accuracy is the fairer comparison. Random Forest beats
Logistic Regression by about 16 accuracy points, and tuning gave only a small gain over
the default Random Forest.

### Held-out test set (240 repositories)

| Metric | Score |
|---|---|
| Accuracy | 0.821 |
| Precision | 0.812 |
| Recall | 0.857 |
| F1 | 0.834 |

The exact values are saved in `models/metrics.json` and are shown in the app's Insights tab.
The majority-class baseline accuracy on the same test set is 0.525.

### Leakage check: effect of `open_issues` (5-fold CV, training set)

| Feature set | Accuracy | F1 |
|---|---|---|
| With `open_issues` | 0.819 | 0.830 |
| Without `open_issues` | 0.799 | 0.811 |

Removing `open_issues` lowers F1 by only about 0.02, so the model does not depend on it
and learns from the other repository characteristics as well. The final model leaves it out.

### Feature importance

Stars is the strongest predictor, followed by repository size, age, forks, days since the
last push, description length and topics count. The projects and wiki flags add almost
nothing. Importance shows how much a feature helped the model, not the direction of its effect.

## Streamlit app

- **Check a repo:** enter `owner/repo` or a GitHub URL and get a gauge score, a verdict and a link to the repository's "good first issue" list.
- **Discover repos:** choose a language and a star range; live GitHub search results are scored by the model and ranked, with a bar chart, a scatter plot and a table.
- **Insights:** test metrics, confusion matrix and dataset charts (class balance, beginner-friendly share by language, stars distribution).

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install matplotlib seaborn jupyter ipykernel
```

Python 3.11 or newer is needed for the pinned `pandas` version. Create a `.env` file in the
project root with a GitHub personal access token (no scopes needed):

```
GITHUB_TOKEN=your_token_here
```

## How to run

```
python src/extract.py                    # optional: rebuilds data/raw/repos_raw.csv (about 20 minutes)
jupyter notebook                         # open the two notebooks in notebooks/ and run all cells
python src/predict.py pallets/flask      # predict for one repository from the terminal
streamlit run app.py                     # launch the app (run from the project root)
```

The dataset CSV is already in the repository, so the notebooks run without fetching again.
Running `extract.py` collects new data, so the results will change slightly.

## Using the saved model

```python
import joblib
model = joblib.load("models/devmatch_model.joblib")
# X is a DataFrame with the 12 feature columns listed above (language as text)
probability = model.predict_proba(X)[:, 1]
```

The saved object is the whole pipeline (imputation, scaling, encoding and the classifier),
so it accepts raw feature values. `src/predict.py` shows how the features are built from the
GitHub API response.

## Deployment

The app can be deployed on Streamlit Community Cloud from this repository
(main file: `app.py`). Add the token in the app's Secrets as `GITHUB_TOKEN = "..."`.

## Limitations

- About half of the sampling queries used the `good-first-issues:>0` filter, so beginner-friendly repositories are over-represented (52.5%) compared with GitHub as a whole.
- Only 1200 repositories; the test set has 240 rows, so scores carry roughly +/-4% noise.
- The model was trained on repositories with 50 to 10,000 stars. Predictions outside this range (for example very large projects) are unreliable.
- The label depends only on the `good first issue` tag, which maintainers apply inconsistently.
- Hyperparameter tuning gave only a small gain over the default Random Forest.