# Disaster Intelligence
## Disaster Tweet Classification Prototype

**Company briefing · 15 December 2026**

## Executive summary

This project analyzes public post text and estimates whether a tweet describes a real disaster. The supplied CSV contains 7,613 labeled posts. A TF-IDF logistic regression pipeline uses tweet text plus the provided keyword. Cross-validation selects model settings using training data, followed by a separate stratified holdout evaluation.

The holdout accuracy is **81.2%**. For disaster posts, precision is **82.5%**, recall is **71.4%**, and F1 is **76.6%**. The dashboard includes interactive dataset charts and a browser based classifier. The Streamlit app adds record search and filters.

The results do not meet a 90% accuracy target. This is a prototype for human triage, not a verified emergency alert system.

## Business question

Can short, noisy social posts be prioritized for a human reviewer when their language resembles a disaster report? The model provides a statistical estimate. People must verify the source and situation before action.

## Dataset profile

| Measure | Value |
|---|---:|
| Supplied labeled posts | 7,613 |
| Non-disaster | 4,342 (57.0%) |
| Disaster-related | 3,271 (43.0%) |
| Missing keyword | 61 |
| Missing location | 2,534 (33.3%) |
| Duplicate records | 0 |

The project brief refers to 10,000 tweets, while the provided file contains 7,613. The analysis uses every available record. Location is omitted because one third of values are missing. Model features come from tweet text and the supplied keyword.

## Method

The dataset is split with stratification into 6,090 training posts and 1,523 holdout posts. The holdout is kept separate while 3-fold stratified cross-validation on the training portion selects regularization strength and class weighting by accuracy. The final selected settings are logistic regression with C=2 and no class weighting.

Text preprocessing lowercases words, removes English stop words, and builds TF-IDF unigram and bigram features. Terms must occur in at least two training documents. The model pipeline and training script are included in the project package.

## Holdout results

| Metric | Result |
|---|---:|
| Cross-validation accuracy | 79.4% |
| Accuracy | 81.2% |
| Disaster precision | 82.5% |
| Disaster recall | 71.4% |
| Disaster F1 | 76.6% |
| ROC-AUC | 0.868 |

Confusion matrix, actual rows and predicted columns:

| | Predicted non-disaster | Predicted disaster |
|---|---:|---:|
| Actual non-disaster | 770 | 99 |
| Actual disaster | 187 | 467 |

At the default 0.50 threshold, the model correctly flags 467 of 654 disaster posts and misses 187. It raises 99 false alarms among 869 non-disaster posts. An operational threshold should reflect the cost of missed reports and review capacity.

## Demonstration and deployment

Open the standalone HTML dashboard for interactive charts and in-browser tweet scoring. For the full local app, extract the project ZIP, install `requirements.txt`, then run `streamlit run app.py` (or double-click `run_app.bat` on Windows). The app filters the supplied records and classifies pasted text. It does not connect to a live Twitter/X feed.

## Limits and next steps

The data is a fixed historical sample. One holdout cannot establish performance across future events, regions, or changing language. A 90%+ claim is not supported by the supplied data and this evaluation. Do not tune on the holdout or inflate the score to meet a target.

Before operational use, evaluate on newer independently labeled posts, assess performance by event and region, review false negatives with response specialists, and set escalation thresholds with human reviewers. Live data access, source verification, privacy controls, alert routing, hosting, and ongoing drift monitoring still need to be designed and approved.
