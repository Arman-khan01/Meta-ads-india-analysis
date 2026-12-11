"""Topics, statistics, models, over/under-performer detection."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "reports/figures"; SEED = 42
def build():
    d = pd.read_csv(ROOT / "data/processed/ads_clean.csv")
    d = d[d.is_inr & ~d.impr_censored & (d.impr_mid > 0)].reset_index(drop=True)   # INR only, drop 1M+ caps
    d["text"] = d["text"].fillna(""); d["log_spend"] = np.log10(d.spend_mid); d["log_impr"] = np.log10(d.impr_mid)
    d["log_cpm"] = np.log10(d.cpm)
    return d

def topics(d, k=8):
    m = d.has_text & (d.text.str.len() > 20)
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b", min_df=5, max_df=0.5, max_features=30000, sublinear_tf=True)
    X = vec.fit_transform(d.loc[m, "text"].str.lower())
    Z = TruncatedSVD(40, random_state=SEED).fit_transform(X)
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    terms = np.array(vec.get_feature_names_out()); d["topic"] = -1; d.loc[m, "topic"] = km.labels_
    info = {}
    for c in range(k):
        rows = np.where(km.labels_ == c)[0]; top = np.asarray(X[rows].mean(axis=0)).ravel().argsort()[::-1][:8]
        info[c] = {"n_ads": int(len(rows)), "top_terms": terms[top].tolist()}
    return info

def features(d):
    cols = ["log_spend", "on_facebook", "on_instagram", "female_share", "text_len", "n_hashtags", "has_text",
            "still_running", "duration_days", "age_18-24", "age_25-34", "age_35-44", "age_45-54", "age_55-64", "age_65+"]
    X = d[cols].astype(float).copy()
    X["month_idx"] = (pd.to_datetime(d.start_date).dt.to_period("M") - pd.Period("2024-11")).apply(lambda x: x.n)
    X = X.fillna(-1)
    return pd.concat([X, pd.get_dummies(d[["advertiser_type", "language", "topic"]].astype(str), dtype=float)], axis=1)

def evaluate(models, X, y, groups, name):
    cv = GroupKFold(5); res, oof = {}, {}
    for n, (mdl, cols) in models.items():
        p = cross_val_predict(mdl, X[cols], y, cv=cv, groups=groups); oof[n] = p
        res[n] = {"r2": round(r2_score(y, p), 3), "mae_log10": round(mean_absolute_error(y, p), 3),
                  "typical_error_factor": round(10 ** mean_absolute_error(y, p), 2)}
    return res, oof

def main():
    d = build(); tinfo = topics(d); X = features(d); allc = list(X.columns)
    d["dominant"] = d.groupby("page_key").id.transform("size") / len(d) > 0.05   # one advertiser > 5% of all ads
    m = ~d.dominant.values; dm = d[m].reset_index(drop=True)
    Xm, ym, gm = X[m].reset_index(drop=True), dm.log_impr, dm.page_key
    M = {"baseline: spend only (linear)": (LinearRegression(), ["log_spend"]),
         "ridge (all features)": (Ridge(1.0), allc),
         "random forest": (RandomForestRegressor(300, min_samples_leaf=5, n_jobs=-1, random_state=SEED), allc),
         "hist. gradient boosting": (HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED), allc)}
    out = {"n_ads_modelled": int(m.sum()), "n_pages": int(dm.page_key.nunique()), "n_ads_dominant_excluded": int((~m).sum()),
           "dominant_advertisers": {k: {"ads": int(v), "share_of_ads": round(v / len(d), 3)} for k, v in d[~m].page_key.value_counts().items()}}
    out["impressions_model"], oof = evaluate(M, Xm, ym, gm, "impr")
    out["sensitivity_impressions_with_dominant"], _ = evaluate(M, X, d.log_impr, d.page_key, "impr")
    Mc = {k: v for k, v in M.items() if k != "baseline: spend only (linear)"}
    Mc["baseline: advertiser-type median"] = (LinearRegression(), [c for c in allc if c.startswith("advertiser_type")])
    out["cpm_model"], _ = evaluate(Mc, Xm, dm.log_cpm, gm, "cpm")
    best = max(out["impressions_model"], key=lambda k: out["impressions_model"][k]["r2"]); out["best_impressions_model"] = best
    mdl, cols = M[best]; mdl.fit(Xm[cols], ym)
    d["pred_log_impr"] = np.nan; d.loc[m, "pred_log_impr"] = oof[best]; d.loc[~m, "pred_log_impr"] = mdl.predict(X.loc[~m, cols])
    d["resid"] = d.log_impr - d.pred_log_impr; mu, sd = d.resid[m].mean(), d.resid[m].std()
    z = (d.resid - mu) / sd; d["performance"] = np.select([z > 2, z < -2], ["over-performer", "under-performer"], "as expected")
    d["reach_multiple"] = 10 ** d.resid
    iso = IsolationForest(contamination=0.02, random_state=SEED).fit(d.loc[m, ["log_spend", "log_impr"]])
    d["iso_anomaly"] = iso.predict(d[["log_spend", "log_impr"]]) == -1
    dm = d[m]; rho = stats.spearmanr(dm.spend_mid, dm.impr_mid)
    kw = stats.kruskal(*[g_.log_cpm.values for _, g_ in dm.groupby("advertiser_type")])
    out["stats"] = {"spearman_spend_vs_impressions": round(float(rho.statistic), 3),
                    "kruskal_cpm_by_type_p": float(kw.pvalue), "kruskal_H": round(float(kw.statistic), 1)}
    out["cpm_percentiles_inr"] = {str(q): round(float(dm.cpm.quantile(q)), 1) for q in (.05, .25, .5, .75, .95)}
    out["median_cpm_by_type"] = dm.groupby("advertiser_type").cpm.median().round(1).to_dict()
    out["median_cpm_dominant_vs_rest"] = {"dominant": round(float(d[~m].cpm.median()), 1), "rest": round(float(dm.cpm.median()), 1)}
    out["performance_counts"] = dm.performance.value_counts().to_dict(); out["topics"] = tinfo
    sm = dm[dm.spend_mid <= 1000]
    out["small_budget"] = {"ads_le_1000": int(len(sm)), "reach_ge_100k": int((sm.impr_mid >= 1e5).sum()), "reach_ge_500k": int((sm.impr_mid >= 5e5).sum())}
    rf = RandomForestRegressor(300, min_samples_leaf=5, n_jobs=-1, random_state=SEED).fit(Xm, ym)
    try:
        import shap
        s = Xm.sample(1200, random_state=SEED); imp = pd.Series(np.abs(shap.TreeExplainer(rf).shap_values(s)).mean(0), index=Xm.columns).sort_values()
    except Exception:
        imp = pd.Series(rf.feature_importances_, index=Xm.columns).sort_values()
    imp.tail(12).plot.barh(figsize=(7, 4.5), color="#3b6fb6"); plt.title("Mean |SHAP|: drivers of impressions (log10)")
    plt.tight_layout(); plt.savefig(FIG / "feature_importance.png", dpi=130); plt.close()
    out["top_drivers"] = imp.tail(8)[::-1].round(3).to_dict()
    fig, ax = plt.subplots(figsize=(7, 4.5)); order = dm.groupby("advertiser_type").log_cpm.median().sort_values().index
    ax.boxplot([dm[dm.advertiser_type == t].log_cpm for t in order], showfliers=False); ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel("log10 CPM (INR per 1,000 impressions)"); ax.set_title("Cost efficiency by advertiser type"); plt.tight_layout()
    plt.savefig(FIG / "cpm_by_type.png", dpi=130); plt.close()
    c = dm.performance.map({"over-performer": "#2a9d4b", "under-performer": "#d1495b", "as expected": "#bbbbbb"})
    plt.figure(figsize=(7, 4.5)); plt.scatter(dm.spend_mid, dm.impr_mid, s=6, c=c, alpha=.6); plt.xscale("log"); plt.yscale("log")
    plt.xlabel("Spend (INR, band midpoint)"); plt.ylabel("Impressions (band midpoint)"); plt.title("Spend vs reach, over/under-performers")
    plt.tight_layout(); plt.savefig(FIG / "spend_vs_reach.png", dpi=130); plt.close()
    d.drop(columns=["text"]).assign(text_preview=d.text.str[:200]).to_csv(ROOT / "data/processed/ads_scored.csv", index=False)
    (ROOT / "reports/metrics.json").write_text(json.dumps(out, indent=2, default=str))
    return out, d

if __name__ == "__main__":
    o, d = main(); o.pop("topics"); print(json.dumps(o, indent=1))
