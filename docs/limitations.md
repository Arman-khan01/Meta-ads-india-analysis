# Limitations
- **Keyword sample.** Ads were fetched with the search term "technology". Results describe that sample, not all political advertising in India. About half the ads mention technology in text, page name or byline.
- **Ranges, not values.** Meta reports spend and impressions as bands (e.g. ₹0-99). Midpoints are used; the lowest band (₹0-99) holds a large share of ads, so reach multiples there are approximate.
- **Open-ended bands.** 118 INR ads have 1M+ impressions and are excluded from models, which removes some of the largest campaigns.
- **Currency.** 767 non-INR ads (mostly USD) are excluded rather than converted.
- **Advertiser type is rule-based** (keywords on page name and ad text). `individual_or_other` is a large mixed group. Treat type as approximate.
- **One advertiser dominates:** a single page accounts for about 15% of ads. Models are validated with grouped cross-validation to limit leakage.
- **Topic clusters** use TF-IDF and k-means, not language-specific embeddings.
- Observational data: no causal claims.
- **High-volume advertiser:** one page (two IDs) is 17% of ads and is excluded from training by default; see README for the sensitivity check. Pages are merged by name when only a numeric suffix differs (e.g. "_293"); other duplicate identities may remain.
