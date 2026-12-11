"""Pull ads from the Meta Ad Library API (Graph API). Needs META_ACCESS_TOKEN in .env (never commit it).
Usage: python src/extract_ads.py --terms bjp congress election --limit 5000
Note: the original dataset used the single search term 'technology' (see docs/limitations.md)."""
import argparse, os, time
from pathlib import Path
import pandas as pd, requests
from dotenv import load_dotenv

FIELDS = ("id,page_id,page_name,ad_creative_bodies,ad_delivery_start_time,ad_delivery_stop_time,spend,"
          "impressions,currency,demographic_distribution,publisher_platforms,bylines,estimated_audience_size")
URL = "https://graph.facebook.com/v19.0/ads_archive"

def pull(term, token, limit):
    params = {"access_token": token, "search_terms": term, "ad_reached_countries": "['IN']",
              "ad_type": "POLITICAL_AND_ISSUE_ADS", "fields": FIELDS, "limit": 100}
    rows, url = [], URL
    while len(rows) < limit:
        r = requests.get(url, params=params, timeout=60).json()
        if "error" in r: print("API error:", r["error"]["message"]); break
        rows += r.get("data", [])
        nxt = r.get("paging", {}).get("next")
        if not nxt: break
        url, params = nxt, {}; time.sleep(2)
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--terms", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=5000, help="max rows per term")
    ap.add_argument("--out", default="data/raw/ads_raw.csv"); a = ap.parse_args()
    load_dotenv(); token = os.environ["META_ACCESS_TOKEN"]
    df = pd.DataFrame([r for t in a.terms for r in pull(t, token, a.limit)]).drop_duplicates("id")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, index=False); print(len(df), "ads ->", a.out)
