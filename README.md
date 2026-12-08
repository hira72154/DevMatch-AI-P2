# DevMatch AI - ML Pipeline (Project 2)

Predicts whether a public GitHub repository is **beginner-friendly** (it has open
"good first issue" issues) using an end-to-end Scikit-learn pipeline. The model is
served through a Streamlit app that can score a single repository or rank live
GitHub search results.

Project 1 (ETL + EDA) is a separate repository and was not modified. Its dataset was
too small for reliable precision, so this project fetches a larger dataset (1200
repositories) directly from the GitHub REST API.

## Results

Final model: Random Forest, trained **without** the `open_issues` feature.

| Metric    | Held-out test set (240 repos) | Repeated 5-fold CV, 3 repeats (1200 repos) |
| --------- | ----------------------------- | ------------------------------------------ |
| Accuracy  | 0.821                         | 0.819 +/- 0.037                            |
| Precision | 0.812                         | 0.826 +/- 0.042                            |
| Recall    | 0.857                         | 0.832 +/- 0.035                            |
| F1        | 0.834                         | 0.829 +/- 0.033                            |

Test and cross-validation scores are close, so the model is not overfitting.

### Model comparison (5-fold CV on the training set)

| Model                   | Accuracy        | F1              |
| ----------------------- | --------------- | --------------- |
| Majority-class baseline | 0.525 +/- 0.002 | 0.689 +/- 0.002 |
| Logistic Regression     | 0.686 +/- 0.031 | 0.695 +/- 0.016 |
| Random Forest (default) | 0.824 +/- 0.026 | 0.833 +/- 0.026 |
| Random Forest (tuned)   | 0.827 +/- 0.023 | 0.838 +/- 0.023 |

The baseline reaches a high F1 only because it predicts "beginner-friendly" for every
repository (recall 1.0), so accuracy is the fairer comparison. Random Forest beats
Logistic Regression by about 14 accuracy points. Tuning gave almost no gain over the
default Random Forest.

### Ablation: effect of `open_issues`

`open_issues` counts good first issues too, so it partly overlaps with the target.

| Feature set           | Accuracy        | F1              |
| --------------------- | --------------- | --------------- |
| With `open_issues`    | 0.827 +/- 0.023 | 0.838 +/- 0.023 |
| Without `open_issues` | 0.781 +/- 0.028 | 0.796 +/- 0.025 |

The score dropped by only about 4 points, so the model learns from other repository
characteristics as well. The final model leaves `open_issues` out to avoid leakage.
The earlier model is kept as `models/devmatch_model_v1_with_open_issues.joblib`.

### Feature importance (final model)

Stars is the strongest predictor (about 0.27), followed by repository size, age, forks,
days since last push, description length and topics count (each roughly 0.08 to 0.12).
Discussions has a small effect (about 0.05), while the projects and wiki flags add almost
nothing. Importance shows how much a feature helped the model, not the direction of
its effect.

## Project structure

```
src/extract.py            fetch repositories from the GitHub REST API
notebooks/project2.ipynb  cleaning, pipeline, GridSearchCV, evaluation
src/predict.py            load the saved model and predict for any repository
app.py                    Streamlit app
models/                   saved model and metrics.json
.streamlit/config.toml    app theme
```

## ML pipeline

- **Target:** `is_beginner_friendly = good_first_issue_count >= 1`. The count itself is never used as a feature.
- **Features:** stars, forks, size, repository age, days since last push, topics count, description length, wiki/projects/discussions/license flags, language.
- **Preprocessing (`ColumnTransformer`):**
  - numeric: `SimpleImputer(median)` + `StandardScaler`
  - binary: `SimpleImputer(most_frequent)`
  - language: `SimpleImputer(most_frequent)` + `OneHotEncoder`
- **Model selection:** `Pipeline` + `GridSearchCV` (5-fold stratified CV, scoring = F1) over Logistic Regression and Random Forest.
- **Evaluation:** stratified 80/20 split; the test set is used only once, at the end. Accuracy, precision, recall, F1 and a confusion matrix are reported.
- **Output:** the fitted pipeline is saved with `joblib`, and the notebook writes `models/metrics.json`, which the app reads.

## Streamlit app

- **Check a repo:** enter `owner/repo` or a GitHub URL and get a gauge score, a verdict and a link to the repository's "good first issue" list.
- **Discover repos:** choose a language and a star range; live GitHub search results are scored by the model and ranked, with a bar chart, a scatter plot and a table.
- **Insights:** test metrics, confusion matrix and dataset charts (class balance, beginner-friendly share by language, stars distribution).

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with a GitHub personal access token (no scopes needed):

```
GITHUB_TOKEN=your_token_here
```

## Run

```
python src/extract.py                 # builds data/raw/repos_raw.csv (about 20 minutes)
jupyter notebook                      # open notebooks/project2.ipynb and run all cells
streamlit run app.py                  # launch the app
python src/predict.py pallets/flask   # single prediction from the terminal
```

The dataset CSV is not committed (see `.gitignore`), so run `extract.py` first. The
dataset charts in the app's Insights tab need that file.

## Limitations

- About half of the sampling queries used the `good-first-issues:>0` filter, so beginner-friendly repositories are over-represented (52.5%) compared with GitHub as a whole.
- Only 1200 repositories; the test set has 240 rows, so scores carry roughly +/-4% noise.
- The model was trained on repositories with 50 to 10,000 stars. Predictions outside this range (for example very large projects) are unreliable.
- The label depends only on the `good first issue` tag, which maintainers apply inconsistently.
- Hyperparameter tuning gave no clear gain over the default Random Forest.
