# Methodology
1. **Collect:** Meta Ad Library API (`ads_archive`), India, political and issue ads.
2. **Clean:** parse range strings to low/high/midpoint, flag open-ended bands, derive age and gender shares from `demographic_distribution`, detect script/language, canonical page names, de-duplicate by ad id.
3. **Features:** log spend, platform flags, audience mix, text length, hashtags, duration, month, language, advertiser type, text topic (TF-IDF, SVD, k-means, k=8).
4. **Statistics:** Spearman (spend vs impressions); Kruskal-Wallis (CPM by advertiser type).
5. **Models:** linear baseline, ridge, random forest, gradient boosting; GroupKFold(5) by page. Targets: log10 impressions and log10 CPM.
6. **Over/under-performers:** out-of-fold residuals beyond ±2 SD; Isolation Forest on log spend and log impressions as a second view.
