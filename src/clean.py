"""Clean the raw Meta Ad Library pull into an analysis-ready table."""
import ast, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/live_facebook_ads_dataset_v2.csv"
OUT = ROOT / "data/processed/ads_clean.csv"

def parse_bounds(s):
    d = ast.literal_eval(s) if isinstance(s, str) else {}
    lo = float(d.get("lower_bound", np.nan))
    hi = float(d["upper_bound"]) if "upper_bound" in d else np.nan
    return lo, hi

def add_band(df, col, name):
    b = df[col].apply(parse_bounds)
    df[f"{name}_lo"], df[f"{name}_hi"] = [x[0] for x in b], [x[1] for x in b]
    df[f"{name}_censored"] = df[f"{name}_hi"].isna()          # open-ended band e.g. "1M+"
    df[f"{name}_mid"] = np.where(df[f"{name}_censored"], df[f"{name}_lo"],
                                 (df[f"{name}_lo"] + df[f"{name}_hi"]) / 2)

AGES = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
def demographics(s):
    out = {f"age_{a}": np.nan for a in AGES} | {"female_share": np.nan}
    if not isinstance(s, str): return pd.Series(out)
    rows = ast.literal_eval(s); f = m = 0.0; ages = dict.fromkeys(AGES, 0.0)
    for r in rows:
        p = float(r["percentage"]); ages[r["age"]] = ages.get(r["age"], 0) + p
        f += p * (r["gender"] == "female"); m += p * (r["gender"] == "male")
    tot = sum(ages.values()) or 1
    out = {f"age_{a}": ages[a] / tot for a in AGES}
    out["female_share"] = f / (f + m) if f + m else np.nan
    return pd.Series(out)

SCRIPTS = {"devanagari": "\u0900-\u097F", "bengali": "\u0980-\u09FF", "gurmukhi": "\u0A00-\u0A7F",
           "gujarati": "\u0A80-\u0AFF", "tamil": "\u0B80-\u0BFF", "telugu": "\u0C00-\u0C7F",
           "kannada": "\u0C80-\u0CFF", "malayalam": "\u0D00-\u0D7F", "odia": "\u0B00-\u0B7F"}
def language(t):
    if not t: return "no_text"
    for name, rng in SCRIPTS.items():
        if re.search(f"[{rng}]", t): return name
    return "latin" if re.search("[A-Za-z]", t) else "other"

GOV = r"government|govt|department|ministry|msme|corporation|invest karnataka|vibrant|mpidc|start ?up|rising rajasthan|survey of india|authority|transformingup|india ?ai|digital india|mygov|police|municipal|skill development|mission"
MEDIA = r"\bnews|\btv\b|times|daily|media|channel|samachar|varte|vartha|khabar|patrika|\bmint\b|chasma|munsif|wevoice|\bet global|express|journal|dainik|ddnews|thenextpublic"
EDU = r"university|college|institute|school|academy|\bias\b|coaching|\biit|\biim|campus|education"
BIZ = r"pvt|ltd|private limited|technolog|software|solutions|infra|buildcon|group|industries|services|trading|elevator|energy|experium|enterprise"
PARTY = r"bjp|congress|\baap\b|party|supporters|\bmla\b|\bmp\b|politic|samiti|yuva|dr |shri|smt"
POL_TXT = r"सरकार|चुनाव|भाजपा|कांग्रेस|मोदी|विधायक|सांसद|मंत्री|मुख्यमंत्री|विधानसभा|election|\bvote|minister|\bbjp\b|congress|\bmla\b|chief minister|government"

def advertiser_type(df):
    name = df["page_name"].str.lower()
    pol_ad = df["text"].str.lower().str.contains(POL_TXT, regex=True)
    pol_share = pol_ad.groupby(df["page_id"]).transform("mean")
    t = pd.Series("individual_or_other", index=df.index)
    for label, pat in [("business", BIZ), ("politician_party", PARTY), ("education", EDU),
                       ("media", MEDIA), ("government", GOV)]:       # later rules win
        t[name.str.contains(pat, regex=True)] = label
    t[(t == "individual_or_other") & (pol_share >= 0.3)] = "politician_party"
    return t

def main():
    df = pd.read_csv(RAW)
    df = df.drop_duplicates("id").copy()
    canon = df.groupby("page_id")["page_name"].agg(lambda s: s.value_counts().index[0])
    df["page_name"] = df["page_id"].map(canon)                   # one name per page_id
    key = df["page_name"].str.lower().str.replace(r"\s*_\d+$", "", regex=True).str.strip()   # "HASIB KHAN _293" -> "hasib khan"
    df["page_key"] = key.map(df.groupby(key)["page_name"].agg(lambda s: s.value_counts().index[0]))
    df["text"] = df["ad_creative_bodies"].fillna("").str.strip("[]'\" ")
    df["has_text"] = df["text"].str.len().gt(0) & ~df["text"].str.contains("ran without a required disclaimer")
    add_band(df, "spend", "spend"); add_band(df, "impressions", "impr")
    df["is_inr"] = df["currency"].eq("INR")
    df["cpm"] = df["spend_mid"] / df["impr_mid"] * 1000
    df = pd.concat([df, df["demographic_distribution"].apply(demographics)], axis=1)
    ages = df[[f"age_{a}" for a in AGES]]
    df["top_age"] = ages.fillna(-1).idxmax(axis=1).str[4:].where(ages.notna().any(axis=1), "unknown")
    plats = df["publisher_platforms"].fillna("")
    df["on_facebook"] = plats.str.contains("facebook").astype(int)
    df["on_instagram"] = plats.str.contains("instagram").astype(int)
    df["n_platforms"] = plats.apply(lambda s: len(ast.literal_eval(s)) if s else 0)
    df["text_len"] = df["text"].str.len(); df["n_hashtags"] = df["text"].str.count("#")
    df["language"] = df["text"].apply(language)
    start = pd.to_datetime(df["ad_delivery_start_time"]); stop = pd.to_datetime(df["ad_delivery_stop_time"])
    df["start_date"] = start; df["month"] = start.dt.to_period("M").astype(str)
    df["duration_days"] = (stop - start).dt.days; df["still_running"] = stop.isna()
    df["advertiser_type"] = advertiser_type(df)
    keep = ["id", "page_id", "page_key", "page_name", "advertiser_type", "start_date", "month", "currency", "is_inr",
            "spend_lo", "spend_hi", "spend_mid", "spend_censored", "impr_lo", "impr_hi", "impr_mid",
            "impr_censored", "cpm", "on_facebook", "on_instagram", "n_platforms", "top_age", "female_share",
            *[f"age_{a}" for a in AGES], "language", "has_text", "text_len", "n_hashtags",
            "duration_days", "still_running", "text"]
    df[keep].to_csv(OUT, index=False)
    return df[keep]

if __name__ == "__main__":
    d = main(); i = d[d.is_inr]
    print(f"rows={len(d)}  INR rows={len(i)}  non-INR={len(d)-len(i)}  censored impr={int(i.impr_censored.sum())}")
    print(i.advertiser_type.value_counts().to_string())
    print(i.groupby("advertiser_type").agg(ads=("id","size"), spend=("spend_mid","sum"), impr=("impr_mid","sum"),
          med_cpm=("cpm","median")).round(1).to_string())
    print(i.language.value_counts().to_string())
