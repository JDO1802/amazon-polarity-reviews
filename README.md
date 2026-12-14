# Amazon Polarity — Which reviews should we inspect first?

**Juan Diego Ortega Lasso**  
MS in Business Analytics · Suffolk University  
ISOM 835: Predictive Analytics and Machine Learning · Solo final project · December 14, 2026

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JDO1802/amazon-polarity-review-triage/blob/main/JuanDiegoOrtega_notebook.ipynb)

## Project summary

A customer-experience manager has an assumed capacity of 50 review inspections per day. This project predicts negative sentiment at submission using the review title and body, ranks incoming reviews by the estimated probability of negative sentiment, and compares the top 50 against an arrival-order baseline. Human reviewers remain responsible for follow-up.

## Objectives

- Build a reproducible, leakage-aware text classification workflow.
- Compare a first TF-IDF logistic regression model and a tuned, sigmoid-calibrated model.
- Evaluate the policies against the actual business decision: negatives found per 50 inspections.
- Explain predictions with SHAP, examine error rates by review length, and quantify illustrative business value.

## Dataset and method

[Amazon Polarity (Hugging Face)](https://huggingface.co/datasets/fancyzhx/amazon_polarity) supplies review titles, bodies, and binary sentiment labels derived from ratings. Neutral reviews are excluded. The development sample uses 5,000 reviews: 3,000 for training and tuning, 1,000 for calibration, and 1,000 for the previous milestone evaluation. Another 1,000 previously unused reviews from the official test partition provide the final assessment. Exact normalized duplicate texts are removed across partitions. The data lacks timestamps and customer identifiers, and both samples are convenience samples.

TF-IDF and logistic regression are fitted in a scikit-learn pipeline. RandomizedSearchCV compares 12 configurations across three stratified training folds; sigmoid calibration uses the separate calibration set. The final official test is reserved for evaluation.

## Final results

| Evaluation (negatives found per 50 inspections) | Arrival order | First model | Tuned model |
|---|---:|---:|---:|
| Historical milestone test | 21 | 50 | 50 |
| Fresh official test | 33 | 50 | 50 |
| Official-test simulation, 10% negative inbox | 4.83 | 25.83 | 26.52 |

The tuned model found an average of **21.69 additional negative reviews** per day compared with simulated arrival order at a 10% negative rate. At an illustrative $2 of value per additional negative review surfaced early, the gross daily value is **$43.38 before costs**. The simulation assumes 400 arrivals per day over 200 simulated days; the same held-out reviews can recur across simulated days.

![Simulated daily review queue comparison](visualizations/daily_queue_comparison.png)

On the fresh test, the tuned model had an average precision of 0.9194. Brier score improved from 0.1155 to 0.1122 after calibration. Review-length error slices and the three SHAP examples are in the notebook. All four Session 12 verification checks passed.

## Project files

| File | Purpose |
|---|---|
| [Final notebook](JuanDiegoOrtega_notebook.ipynb) | Executed notebook, code, interpretations, evaluation, verification checklist and model card |
| [Decision memo (PDF)](JuanDiegoOrtega_memo.pdf) | Two-page memo to the proposed decision owner |
| [Final presentation (PowerPoint)](JuanDiegoOrtega_final_presentation.pptx) | Executive presentation |
| [Visualizations](visualizations/) | Six plots extracted from the notebook outputs |
| [Requirements](requirements.txt) | Python packages for local reproduction |

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/github/JDO1802/amazon-polarity-review-triage/blob/main/JuanDiegoOrtega_notebook.ipynb), or download it and upload it to Colab.
2. The notebook includes a dependency check and downloads the public training and test Parquet files (about 360 MB in total).
3. Select **Runtime > Run all**. No API keys are required.

For local execution with Python 3.12 and Jupyter, use:

```bash
python -m pip install -r requirements.txt
```

Tools: Python, pandas, NumPy, scikit-learn, TF-IDF, logistic regression, RandomizedSearchCV, sigmoid calibration, SHAP, Matplotlib, PyArrow and Google Colab.

## Visualizations

- [Calibration plot](visualizations/calibration.png)
- [Daily queue comparison](visualizations/daily_queue_comparison.png)
- [SHAP confident positive](visualizations/shap_positive.png)
- [SHAP confident negative](visualizations/shap_negative.png)
- [SHAP ambiguous review](visualizations/shap_ambiguous.png)
- [Errors by review length](visualizations/errors_by_length.png)
  

## Decision and limitations

The proposed next step is a limited pilot with the same 50-review inspection budget, using recent timestamped reviews that include neutral feedback. The dataset does not measure actual financial outcomes, and benchmark probabilities may not be well calibrated for a live inbox with a different negative rate. Sarcasm, mixed sentiment, near duplicates, and missing dates and customer identifiers are important limitations. The customer-experience manager should monitor precision at 50, missed complaints, review-length error rates, and follow-up costs before expanding the pilot.


Course brief: [ISOM 835 final project](https://isom-835.vercel.app/project/).


## AI assistance

ChatGPT assisted with notebook organization, code preparation and checking, and interpretation of the evaluation. See the disclosure in the notebook.

