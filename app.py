import json
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st

ROOT = Path(__file__).parent
INK, TEXT, MUTE, LINE = "#2B2F77", "#1B1D2E", "#6B6F85", "#D9DAE6"
TEAL, BRICK, AMBER, GREY = "#0F8B7D", "#C4472F", "#B7791F", "#B4B8CC"
TYPE_COLORS = {"politician_party": INK, "government": TEAL, "media": AMBER, "education": "#7A5AA6",
               "business": BRICK, "individual_or_other": GREY}
TYPE_LABELS = {"politician_party": "Politicians and parties", "government": "Government", "media": "Media",
               "education": "Education", "business": "Business", "individual_or_other": "Individuals and other"}
FONT = "IBM Plex Sans, sans-serif"

st.set_page_config(page_title="Spend vs reach: India's Meta political and issue ads", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {{ font-family: {FONT}; color: {TEXT}; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }}
#MainMenu, footer {{ visibility: hidden; }}
h1, h2, h3 {{ font-family: 'Bricolage Grotesque', {FONT}; letter-spacing: -0.015em; color: {TEXT}; }}
[data-testid="stSidebar"] {{ background: #ECECF4; border-right: 1px solid {LINE}; }}
.hero {{ border-left: 6px solid {INK}; padding: .2rem 0 .2rem 1.4rem; margin-bottom: 1.6rem; }}
.hero h1 {{ font-size: clamp(1.9rem, 4.2vw, 3.1rem); line-height: 1.08; margin: 0 0 .7rem 0; font-weight: 700; max-width: 22ch; }}
.hero p {{ color: {MUTE}; font-size: 1.02rem; max-width: 70ch; line-height: 1.55; margin: 0; }}
.ruler {{ position: relative; height: 54px; margin: 1.6rem 0 .4rem 0; max-width: 760px; }}
.ruler .track {{ position: absolute; top: 20px; left: 0; right: 0; height: 6px; background: {LINE}; border-radius: 3px; }}
.ruler .span {{ position: absolute; top: 20px; height: 6px; background: {INK}; border-radius: 3px; }}
.ruler .tick {{ position: absolute; top: 12px; width: 3px; height: 22px; background: {TEXT}; transform: translateX(-50%); }}
.ruler .lab {{ position: absolute; top: 38px; transform: translateX(-50%); font-size: .8rem; color: {TEXT}; white-space: nowrap; font-weight: 500; }}
.ruler .lab.top {{ top: -2px; color: {MUTE}; font-weight: 400; }}
.kpis {{ display: flex; flex-wrap: wrap; gap: 0; border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; margin: 1.2rem 0 1.6rem 0; }}
.kpi {{ flex: 1 1 150px; padding: .9rem 1.1rem; border-left: 1px solid {LINE}; }}
.kpi:first-child {{ border-left: none; padding-left: 0; }}
.kpi b {{ display: block; font-family: 'Bricolage Grotesque', {FONT}; font-size: 1.7rem; font-weight: 700; line-height: 1.1; }}
.kpi span {{ font-size: .85rem; color: {MUTE}; }}
button[data-baseweb="tab"] {{ font-weight: 500; font-size: 1rem; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {INK}; }}
[data-baseweb="tab-highlight"] {{ background-color: {INK} !important; height: 3px !important; }}
.note {{ color: {MUTE}; font-size: .9rem; max-width: 75ch; line-height: 1.5; }}
.callout {{ border-left: 4px solid {AMBER}; background: #FBF4E4; padding: .7rem 1rem; font-size: .92rem; max-width: 80ch; }}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load():
    return (pd.read_csv(ROOT / "data/processed/ads_scored.csv", parse_dates=["start_date"]),
            json.loads((ROOT / "reports/metrics.json").read_text()))
d, m = load()
d["type_label"] = d.advertiser_type.map(TYPE_LABELS)

def inr(v):
    return f"₹{v/1e7:,.2f} crore" if v >= 1e7 else f"₹{v/1e5:,.1f} lakh"
def k(v):
    return f"{v/1e6:,.1f}M" if v >= 1e6 else f"{v/1e3:,.0f}k"

def style(fig, h=380):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=10, t=44, b=0),
                      font=dict(family=FONT, color=TEXT, size=13), title=dict(font=dict(family="Bricolage Grotesque, " + FONT, size=17), x=0),
                      legend=dict(title=None, orientation="h", y=-0.18), hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(gridcolor="#E4E5EF", zeroline=False, linecolor=LINE); fig.update_yaxes(gridcolor="#E4E5EF", zeroline=False, linecolor=LINE)
    return fig

dom = list(m["dominant_advertisers"].items())[0]
with st.sidebar:
    st.subheader("Filters")
    chosen = st.multiselect("Advertiser type", list(TYPE_LABELS), default=list(TYPE_LABELS), format_func=TYPE_LABELS.get)
    lo, hi = d.start_date.min().date(), d.start_date.max().date()
    dates = st.slider("Ad start date", lo, hi, (lo, hi))
    include_dom = st.checkbox(f"Include {dom[0]}", value=False,
                              help=f"One page runs {dom[1]['ads']:,} of the sample's ads ({dom[1]['share_of_ads']:.0%}), mostly repeated creatives. Off by default so it doesn't dominate totals and rankings.")
    st.caption("INR ads only. Spend and impressions are Meta ranges, shown at midpoints.")

f = d[d.advertiser_type.isin(chosen) & d.start_date.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
if not include_dom: f = f[~f.dominant]
if f.empty:
    st.warning("No ads match these filters. Widen the date range or add advertiser types."); st.stop()

p5, p50, p95 = f.cpm.quantile([.05, .5, .95]); lo_imp, hi_imp = 1e6 / p95, 1e6 / p5
pos = lambda v: 100 * (np.log10(v) - 0) / np.log10(300)
st.markdown(f"""
<div class="hero">
  <h1>The same ₹1,000 buys {k(lo_imp)} to {k(hi_imp)} impressions</h1>
  <p>Across {len(f):,} political and issue ads on Meta in India, the cost of reaching 1,000 people varies about {p95/p5:,.0f}-fold between a typical cheap ad and a typical expensive one. Spend explains most of the reach, but not who gets the bargain.</p>
  <div class="ruler" aria-label="Cost per 1,000 impressions: 5th percentile {p5:.1f}, median {p50:.1f}, 95th percentile {p95:.1f} rupees">
    <div class="track"></div><div class="span" style="left:{pos(p5):.1f}%; width:{pos(p95)-pos(p5):.1f}%"></div>
    <div class="tick" style="left:{pos(p50):.1f}%"></div>
    <div class="lab top" style="left:{pos(p5):.1f}%">cheapest 5%: ₹{p5:.1f}</div>
    <div class="lab" style="left:{pos(p50):.1f}%">median ₹{p50:.1f}</div>
    <div class="lab top" style="left:{pos(p95):.1f}%">costliest 5%: ₹{p95:.0f}</div>
  </div>
  <p style="font-size:.8rem">Cost per 1,000 impressions (CPM), log scale</p>
</div>
<div class="kpis">
  <div class="kpi"><b>{len(f):,}</b><span>ads</span></div>
  <div class="kpi"><b>{f.page_key.nunique():,}</b><span>advertisers</span></div>
  <div class="kpi"><b>{inr(f.spend_mid.sum())}</b><span>estimated spend</span></div>
  <div class="kpi"><b>{f.impr_mid.sum()/1e6:,.0f}M</b><span>estimated impressions</span></div>
</div>""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["Who spends", "Spend and reach", "Over- and under-performers", "Models"])
with t1:
    g = f.groupby("type_label").agg(spend=("spend_mid", "sum"), cpm=("cpm", "median"), ads=("id", "size")).reset_index()
    cmap = {TYPE_LABELS[t]: c for t, c in TYPE_COLORS.items()}
    a, b = st.columns(2)
    a.plotly_chart(style(px.bar(g.sort_values("spend"), x="spend", y="type_label", color="type_label", color_discrete_map=cmap, orientation="h",
                   title="Estimated spend by advertiser type (₹)").update_layout(showlegend=False, yaxis_title=None, xaxis_title=None)), width="stretch")
    b.plotly_chart(style(px.bar(g.sort_values("cpm", ascending=False), x="cpm", y="type_label", color="type_label", color_discrete_map=cmap, orientation="h",
                   title="Median cost per 1,000 impressions (₹)").update_layout(showlegend=False, yaxis_title=None, xaxis_title=None)
                   .add_vline(x=f.cpm.median(), line_dash="dot", line_color=TEXT)), width="stretch")
    top = f.groupby(["page_key", "type_label"]).spend_mid.sum().nlargest(15).reset_index()
    st.plotly_chart(style(px.bar(top, x="spend_mid", y="page_key", color="type_label", color_discrete_map=cmap, orientation="h",
                   title="Top 15 advertisers by estimated spend (₹)").update_yaxes(autorange="reversed").update_layout(yaxis_title=None, xaxis_title=None), 470), width="stretch")
with t2:
    pc = {"over-performer": TEAL, "under-performer": BRICK, "as expected": GREY}
    fig = px.scatter(f, x="spend_mid", y="impr_mid", color="performance", log_x=True, log_y=True, color_discrete_map=pc, opacity=0.55,
                     hover_data={"page_key": True, "type_label": True}, title="Spend vs impressions, log scales",
                     labels={"spend_mid": "Spend (₹)", "impr_mid": "Impressions"})
    fig.update_traces(marker=dict(size=5)); st.plotly_chart(style(fig, 460), width="stretch")
    sb = m["small_budget"]
    st.markdown(f"<p class='note'>Rank correlation between spend and impressions is <b>{m['stats']['spearman_spend_vs_impressions']}</b>. Among {sb['ads_le_1000']:,} ads that spent ₹1,000 or less, {sb['reach_ge_100k']} reached 100,000 impressions or more and {sb['reach_ge_500k']} reached 500,000 or more. None reached millions.</p>", unsafe_allow_html=True)
with t3:
    kind = st.radio("Show", ["over-performer", "under-performer"], horizontal=True, format_func=lambda s: s.replace("-", " ") + "s")
    tb = f[f.performance == kind].sort_values("reach_multiple", ascending=(kind == "under-performer")).head(100)
    st.dataframe(tb[["page_key", "type_label", "spend_mid", "impr_mid", "reach_multiple", "text_preview"]], hide_index=True, width="stretch",
                 column_config={"page_key": "Advertiser", "type_label": "Type", "spend_mid": st.column_config.NumberColumn("Spend (₹)", format="₹%d"),
                                "impr_mid": st.column_config.NumberColumn("Impressions", format="%d"),
                                "reach_multiple": st.column_config.NumberColumn("Actual vs expected reach", format="%.1f×"),
                                "text_preview": st.column_config.TextColumn("Ad text", width="large")})
    st.markdown("<p class='note'>A flag means reach is more than two standard deviations from what the model expects for that ad. Spend bands are wide (₹0-99 is one band), so multiples at the lowest spend are approximate.</p>", unsafe_allow_html=True)
with t4:
    r = pd.DataFrame(m["impressions_model"]).T.rename(columns={"r2": "R²", "mae_log10": "Mean error (log10)", "typical_error_factor": "Typical error (×)"})
    st.subheader("Predicting impressions"); st.dataframe(r, width="stretch")
    st.markdown("<p class='note'>Five-fold cross-validation grouped by advertiser, so an advertiser's ads never appear in both training and test data.</p>", unsafe_allow_html=True)
    c = pd.DataFrame(m["cpm_model"]).T.rename(columns={"r2": "R²", "mae_log10": "Mean error (log10)", "typical_error_factor": "Typical error (×)"})
    st.subheader("Predicting cost per 1,000 impressions"); st.dataframe(c, width="stretch")
    dr = pd.Series(m["top_drivers"]).sort_values()
    st.plotly_chart(style(px.bar(x=dr.values, y=dr.index, orientation="h", title="What drives impressions (mean |SHAP|)", color_discrete_sequence=[INK])
                    .update_layout(xaxis_title=None, yaxis_title=None), 360), width="stretch")
    best = m["best_impressions_model"]
    st.markdown(f"<div class='callout'>Effect of the high-volume page: {dom[0]} runs {dom[1]['ads']:,} ads ({dom[1]['share_of_ads']:.0%} of the sample), with a median cost of ₹{m['median_cpm_dominant_vs_rest']['dominant']} per 1,000 impressions against ₹{m['median_cpm_dominant_vs_rest']['rest']} for everyone else. It is left out of model training by default. Including it moves the best model's R² from {m['impressions_model'][best]['r2']} to {m['sensitivity_impressions_with_dominant'][best]['r2']}, so the conclusions hold either way.</div>", unsafe_allow_html=True)
