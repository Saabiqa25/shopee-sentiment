# Shopee review sentiment: supervised model vs VADER

Scraped 9,097 multilingual Shopee Malaysia reviews, built a human-labelled test set, and showed a simple supervised model beats the off-the-shelf VADER lexicon by 19 macro-F1 points.

![F1 by class, VADER vs supervised](figures/E_fig_f1_by_class_vader_vs_supervised.png)

## Problem

Shopee Malaysia gets reviews in English, Malay and Mandarin across app stores and social platforms. Off-the-shelf sentiment tools are cheap, but are they accurate enough to steer business decisions?

## Approach

1. **Collection and cleaning:** reviews crawled with Apify, translated to English, de-duplicated and cleaned (`01_cleaning_and_translation.ipynb`).
2. **Labelling:** a five-annotator pilot to agree labelling rules (Fleiss' kappa), then 929 training texts and 300 independent test texts (`02_sampling_for_labelling.ipynb`).
3. **Supervised model:** logistic regression on TF-IDF features, chosen by 5-fold cross-validation on the training texts only (`03_supervised_vs_vader.ipynb`).
4. **Baseline:** VADER on the same test set (`src/vader_analysis.py`), compared with bootstrap confidence intervals and McNemar's test.
5. **Insight:** themes of dissatisfaction by platform.

## Results (300-text test set, used once)

| | Supervised | VADER |
|---|---|---|
| Macro-F1 | 0.733 | 0.542 |
| Accuracy | 0.730 (95% CI 0.680–0.780) | 0.563 (95% CI 0.507–0.617) |

- Annotator agreement in the pilot: Fleiss' kappa 0.723.
- McNemar's exact test: p < 0.0001. Full numbers are in [`results/key_numbers.txt`](results/key_numbers.txt).

![Negative share by platform, two methods](figures/F_fig_negative_by_platform_dumbbell.png)

## Data

The full scraped dataset is not included. [`data/sample_predictions.csv`](data/sample_predictions.csv) holds 300 example rows (150 from the test set) with human labels and both methods' predictions; review URLs are removed and emails, phone numbers and @handles are masked.

## How to run

```bash
pip install -r requirements.txt
```

The notebooks were run on Google Colab and read the full dataset from Google Drive; point the file paths at your own copy to rerun them. `src/vader_analysis.py` runs on any CSV with a `text_vader` column.

## My role

Group project (5 people). I performed the sentiment analysis and was one of the five pilot annotators for the human-labelled test set.
