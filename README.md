# SIGNAL | Disaster Intelligence Prototype

## Run locally
1. Install Python 3.10 or newer.
2. In a terminal, enter this folder and run `python -m venv .venv` then activate it.
3. Install dependencies: `pip install -r requirements.txt`.
4. Start the interactive app: `streamlit run app.py`.

The Streamlit app offers an executive overview, interactive charts, searchable dataset records, and one post at a time classification. For an offline in-browser demo, open `outputs/disaster_tweet_dashboard.html`. Neither app ingests live social media posts.

## Model and evaluation
- Dataset: 7,613 labeled rows, fields `id, keyword, location, text, target`.
- Labels: 0 non-disaster (4,342), 1 disaster (3,271).
- Split: stratified 80/20, seed 2026. Settings selected by 3-fold cross-validation on training data.
- Pipeline: tweet text plus supplied keyword, TF-IDF unigrams and bigrams, logistic regression (C=2).
- Test accuracy 81.22%; disaster precision 82.51%; recall 71.41%; F1 76.56%; ROC-AUC 0.868.
- Confusion matrix (actual rows 0/1, predicted columns 0/1): [[770, 99], [187, 467]].

## Limitations
The measured holdout accuracy is below 90%; do not claim otherwise. Historical benchmark data, not a live Twitter/X connection. False positives and missed events remain possible. Do not use predictions alone to make emergency decisions. Check dataset licensing and organizational privacy requirements before external deployment.
