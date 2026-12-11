# India Meta Political & Issue Ads: Spend vs Reach

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://meta-ads-india-analysis.streamlit.app)

End-to-end data science project on advertising in Meta's **political and issue ads** category in India: data collection via the Meta Ad Library API, cleaning, EDA, statistical testing, ML models, over/under-performer detection and a Streamlit dashboard.

**Live app:** https://meta-ads-india-analysis.streamlit.app (free tier, so it may take ~30 seconds to wake up)

**Headline result:** spend explains most of reach (Spearman 0.78), yet 404 ads with spend of ₹1,000 or less still reached 100k+ impressions.

## Question
How does an advertiser's spend relate to the reach it gets, and which ads get far more (or far less) reach than their budget predicts?

## Data
10,000 ads pulled from the Meta Ad Library API (India, `POLITICAL_AND_ISSUE_ADS`, Nov 2024 to Mar 2026). Meta publishes **ranges** for spend and impressions, so values are analysed at band midpoints. Analysis uses the 9,115 INR ads whose impressions band is not open-ended (1M+), then sets aside one high-volume advertiser (below), leaving **7,550 ads from 1,805 advertisers**.

**Scope note:** the pull used the search term "technology", so this is a keyword sample of political and issue advertising (government, media, education, business, politicians), not every political ad in India. See [docs/limitations.md](docs/limitations.md).

**High-volume advertiser:** the page "Hasib Khan" (two page IDs, same paying byline) runs 1,565 ads, 17% of the sample, mostly repeated creatives, with a median cost of ₹28.9 per 1,000 impressions against ₹17.6 for everyone else. It is excluded from model training and from the app by default (a sidebar checkbox adds it back). Including it changes the best model's R² from 0.722 to 0.733, so the conclusions do not depend on it.

## Pipeline
`src/extract_ads.py` (API pull) → `src/clean.py` (bands → numbers, demographics, language, advertiser type) → `src/model.py` (topics, stats, models, anomalies) → `app.py` (Streamlit).

## Results
| Finding | Value |
|---|---|
| Spend vs impressions (Spearman) | 0.78 |
| Median cost per 1,000 impressions (CPM) | ₹17.6; 5th to 95th percentile ₹2.3 to ₹99.7 |
| CPM differs by advertiser type (Kruskal-Wallis) | p < 0.001. Median: media ₹12.0, politicians and parties ₹14.7, education ₹15.5, individuals and other ₹19.9, government ₹27.2, business ₹33.0 |
| Ads with spend ≤ ₹1,000 reaching ≥100k impressions | 404 of 6,162 (10 reached ≥500k) |

**Models** (target: log10 impressions, 5-fold CV grouped by advertiser):

| Model | R² | Typical error |
|---|---|---|
| Spend only (linear baseline) | 0.587 | ×2.7 |
| Ridge, all features | 0.664 | ×2.4 |
| Random forest | 0.713 | ×2.2 |
| Gradient boosting | 0.722 | ×2.1 |

Spend dominates (SHAP); audience age and gender mix, hashtags and text length add smaller signal. Predicting CPM is much harder (best R² 0.36), so most variation in cost efficiency is not explained by the available features. Out-of-fold residuals flag 201 over-performers and 194 under-performers (more than 2 standard deviations from expected reach); Isolation Forest gives a second anomaly flag.

## What this does not show
Correlation, not causation. Meta gives ranges, not exact values, and no information on targeting cost, creative quality or organic reach.

## Run it
```bash
pip install -r requirements.txt
python src/clean.py && python src/model.py
streamlit run app.py
```
To re-pull data: copy `.env.example` to `.env`, add your token, then `python src/extract_ads.py --terms bjp congress election`. `.env` is git-ignored, so never commit your token.

## Deploy
Hosted on Streamlit Community Cloud (repo → `app.py`). To host your own copy: fork, then share.streamlit.io → New app → select `app.py`.

MIT License. Author: Arman Khan, LPU.
