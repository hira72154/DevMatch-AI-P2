# DevMatch AI - ML Pipeline (Project 2)

Predicts whether a public GitHub repository is **beginner-friendly** (it has open
"good first issue" issues) using an end-to-end Scikit-learn pipeline.

Project 1 (ETL + EDA) is a separate repository and was not modified. Its dataset was
too small for reliable precision, so this project fetches a larger dataset (1200
repositories) directly from the GitHub REST API.

## Project structure

```
src/extract.py            fetch repositories from the GitHub REST API
notebooks/project2.ipynb  data preparation, preprocessing, pipeline, GridSearchCV
```

## Data and target

- Source: GitHub REST API, 8 languages, repositories with 50 to 10,000 stars.
- Target: `is_beginner_friendly = good_first_issue_count >= 1`. The count itself is never used as a feature.
- The `open_issues` column is excluded from the features because it includes good first issues and would leak the target.

## ML pipeline

- **Features:** stars, forks, size, repository age, days since last push, topics count, description length, wiki/projects/discussions/license flags, language.
- **Split:** stratified 80/20 train/test split.
- **Preprocessing (`ColumnTransformer`):**
  - numeric: `SimpleImputer(median)` + `StandardScaler`
  - binary: `SimpleImputer(most_frequent)`
  - language: `SimpleImputer(most_frequent)` + `OneHotEncoder`
- **Model selection:** `Pipeline` + `GridSearchCV` (5-fold stratified CV, scoring = F1) over Logistic Regression and Random Forest.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install matplotlib seaborn jupyter ipykernel
```

Create a `.env` file with a GitHub personal access token (no scopes needed):

```
GITHUB_TOKEN=your_token_here
```

## Run

```
python src/extract.py        # builds data/raw/repos_raw.csv (about 20 minutes)
jupyter notebook             # open notebooks/project2.ipynb
```

## Status

Evaluation on the held-out test set, model saving and the app integration are in progress.
