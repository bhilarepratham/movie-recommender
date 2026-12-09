"""
CineMatch v3 - logic + UI helpers
=================================
Lives next to streamlit_app.py.

What's in here
  * prepare_catalog        - cleans the CSV, adds a weighted rating (fixes "10.0 from 12 votes" rankings)
  * filter / sort / paginate helpers
  * build_index / recommend - hybrid recommender: content (TF-IDF) + quality + popularity,
                              taste profile from your lists, hidden titles, MMR diversity,
                              per-seed variety, optional TMDB plot similarity
  * fetch_tmdb_details     - ONE TMDB call per title (exact IMDb-id match, credits, providers, similar)
  * watchlist / watched / hidden lists (+ JSON export/import)
  * movie_dialog / tv_dialog - detail pop-ups (only the title you open does any API work)
"""

import datetime as dt
import functools
import hashlib
import html
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TMDB = "https://api.themoviedb.org/3"
VIDEO_LANGS = "en,null,hi,ta,te,ml,kn,bn,mr,pa,gu,ur,or,as,bho,ko,ja,es,fr"
IMG = "https://image.tmdb.org/t/p"
WR_M = 1000                      # votes needed before a title's own rating counts fully
PAGE_SIZE = 12
SERIES_TYPES = {"tvseries", "tvminiseries", "tv"}

SORT_OPTIONS = {
    "Best overall (weighted)": ("wr", False),
    "Most popular (votes)": ("numVotes", False),
    "Highest raw rating": ("averageRating", False),
    "Newest first": ("startYear", False),
    "Title A-Z": ("primaryTitle", True),
}

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
CSS = """
<style>
:root { --primary:#FF6B6B; --secondary:#4ECDC4; --accent:#FFE66D; }
.stApp { background: linear-gradient(135deg,#0a0e27 0%,#1a1f3a 100%) !important; color:#e8e8e8 !important; }
.header { background:linear-gradient(135deg,#FF6B6B 0%,#4ECDC4 100%); padding:1.6rem 2rem; border-radius:18px;
          margin-bottom:1.5rem; box-shadow:0 15px 50px rgba(255,107,107,.25); }
.header h1 { color:#fff; font-size:2.2rem; font-weight:800; margin:0; }
.header p  { color:rgba(255,255,255,.95); margin:.3rem 0 0 0; font-size:1rem; }
.stat-card { background:linear-gradient(135deg,rgba(255,107,107,.15),rgba(78,205,196,.1));
             border:1px solid rgba(255,107,107,.3); padding:.8rem .5rem; border-radius:12px; text-align:center; }
.stat-value { color:#FF6B6B; font-size:1.5rem; font-weight:800; white-space:nowrap; line-height:1.2; }
.stat-label { color:#9ca3af; font-size:.78rem; margin-top:.2rem; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] > div.element-container .mc-title), div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .mc-title) {
  background:linear-gradient(180deg,#1a1f3a,#0f1429); border:1px solid rgba(255,107,107,.25); border-radius:12px; }
.mc-title { color:#FF6B6B; font-weight:700; font-size:.95rem; line-height:1.25; min-height:2.4em;
            display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
.mc-meta { color:#FFE66D; font-size:.8rem; margin-top:.15rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.mc-sub  { color:#9ca3af; font-size:.76rem; margin-top:.15rem; min-height:1.1em;
           overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.chip { display:inline-block; background:rgba(78,205,196,.18); color:#4ECDC4; padding:3px 10px; border-radius:6px;
        margin:0 6px 6px 0; font-size:.85rem; border:1px solid rgba(78,205,196,.4); }
.meta-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:.6rem; margin:.6rem 0 1rem 0; }
.meta-box { background:rgba(255,107,107,.1); padding:.55rem .8rem; border-radius:10px; border-left:3px solid #FF6B6B; }
.meta-label { color:#FFE66D; font-weight:700; font-size:.72rem; }
.meta-value { color:#e8e8e8; font-size:.9rem; margin-top:.15rem; }
.plot { color:#b4bac5; line-height:1.7; background:rgba(255,107,107,.05); padding:1rem 1.2rem; border-radius:10px;
        border-left:3px solid #4ECDC4; margin:.4rem 0 1rem 0; }
.big-title { color:#FF6B6B; font-size:1.7rem; font-weight:800; line-height:1.2; }
.big-rating { color:#FFE66D; font-size:1.1rem; font-weight:700; margin:.3rem 0; }
.placeholder { background:linear-gradient(135deg,#FF6B6B,#4ECDC4); min-height:260px; display:flex; align-items:center;
               justify-content:center; font-size:3rem; border-radius:12px; }
[data-testid="stMain"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] label p { color:#cbd5e1 !important; }
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 { color:#f1f5f9 !important; }
div[data-testid="stTextInput"] input { background:rgba(255,255,255,.06) !important; border:1.5px solid rgba(255,107,107,.35) !important;
  border-radius:10px !important; color:#e8e8e8 !important; }
@media (max-width: 640px) { .header h1 { font-size:1.6rem; } .big-title { font-size:1.3rem; } }

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp input, .stApp textarea,
.stApp button, .stApp li, .stApp a { font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif; }
[data-testid="stIconMaterial"], [class*="material-symbols"] { font-family:'Material Symbols Rounded' !important; }
::-webkit-scrollbar { width:10px; height:10px; } ::-webkit-scrollbar-track { background:#0a0e27; }
::-webkit-scrollbar-thumb { background:linear-gradient(#FF6B6B,#4ECDC4); border-radius:8px; }
@keyframes mcFadeUp { from { opacity:0; transform:translateY(14px); } to { opacity:1; transform:none; } }
@keyframes mcShift { 0% { background-position:0% 50%; } 50% { background-position:100% 50%; } 100% { background-position:0% 50%; } }
@keyframes mcPop { from { opacity:0; transform:translateY(24px) scale(.97); } to { opacity:1; transform:none; } }
@keyframes mcGlow { 0%,100% { box-shadow:0 0 0 0 rgba(255,107,107,.0); } 50% { box-shadow:0 0 22px 2px rgba(255,107,107,.25); } }
.block-container { animation:mcFadeUp .45s ease both; max-width:1240px; }
.header { background:linear-gradient(120deg,#FF6B6B,#c471ed,#4ECDC4,#FF6B6B) !important; background-size:300% 300% !important;
          animation:mcShift 14s ease infinite; position:relative; overflow:hidden; }
.header::after { content:""; position:absolute; inset:0; background:radial-gradient(circle at 85% 20%,rgba(255,255,255,.22),transparent 45%); pointer-events:none; }
.header h1 { letter-spacing:-.02em; text-shadow:0 2px 14px rgba(0,0,0,.25); }
/* cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] > div.element-container .mc-title), div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .mc-title) {
  transition:transform .18s ease, box-shadow .2s ease, border-color .2s ease; animation:mcFadeUp .4s ease both; overflow:hidden; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] > div.element-container .mc-title):hover, div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .mc-title):hover {
  transform:translateY(-5px); border-color:rgba(255,107,107,.7); box-shadow:0 14px 34px rgba(0,0,0,.45),0 0 0 1px rgba(255,107,107,.35); }
.poster { position:relative; overflow:hidden; border-radius:12px; aspect-ratio:2/3; background:#141a33; margin-bottom:.55rem; }
.poster img { width:100%; height:100%; object-fit:cover; display:block; transition:transform .45s ease; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover .poster img, div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .mc-title):hover .poster img { transform:scale(1.07); }
.poster::after { content:""; position:absolute; inset:auto 0 0 0; height:38%; background:linear-gradient(transparent,rgba(5,8,22,.78)); pointer-events:none; }
.pbadge { position:absolute; z-index:2; left:8px; top:8px; background:rgba(8,12,30,.82); backdrop-filter:blur(6px); color:#FFE66D;
          font-size:.74rem; font-weight:700; padding:3px 9px; border-radius:999px; border:1px solid rgba(255,230,109,.35); }
.pbadge.soon { color:#4ECDC4; border-color:rgba(78,205,196,.45); }
.placeholder { animation:mcShift 8s ease infinite; background-size:200% 200% !important; }
/* IMDb badge */
.imdb { background:#F5C518; color:#000; font-weight:800; font-size:.78rem; border-radius:4px; padding:1px 6px; letter-spacing:.02em; }
.imdb-link { color:#f1f5f9 !important; text-decoration:none !important; font-size:1.15rem; display:inline-flex; align-items:center; gap:.4rem;
             background:rgba(245,197,24,.1); border:1px solid rgba(245,197,24,.35); padding:.3rem .7rem; border-radius:10px; margin:.2rem 0; transition:background .15s; }
a.imdb-link:hover { background:rgba(245,197,24,.2); }
.imdb-of, .imdb-votes { color:#9ca3af; font-size:.8rem; font-weight:500; }
/* buttons, inputs */
.stButton > button, .stDownloadButton > button { transition:transform .15s ease, box-shadow .2s ease, border-color .2s ease, background .2s ease;
  border-radius:10px !important; font-weight:600; }
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-2px); border-color:#FF6B6B !important; color:#fff !important;
  box-shadow:0 8px 20px rgba(255,107,107,.28); background:linear-gradient(135deg,rgba(255,107,107,.22),rgba(78,205,196,.14)) !important; }
.stButton > button:active { transform:scale(.97); }
.stButton > button:focus-visible, input:focus-visible { outline:2px solid #4ECDC4 !important; outline-offset:2px; }
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input { border-radius:10px !important; transition:border-color .2s, box-shadow .2s; }
div[data-baseweb="select"] > div:focus-within, div[data-testid="stTextInput"] input:focus { border-color:#4ECDC4 !important; box-shadow:0 0 0 3px rgba(78,205,196,.2) !important; }
/* tabs */
[data-baseweb="tab-list"] { gap:.35rem; border-bottom:1px solid rgba(255,255,255,.08); flex-wrap:wrap; }
button[data-baseweb="tab"] { border-radius:10px 10px 0 0; padding:.55rem 1rem; transition:background .2s, color .2s; }
button[data-baseweb="tab"]:hover { background:rgba(255,107,107,.12); }
button[data-baseweb="tab"][aria-selected="true"] { color:#FF6B6B !important; font-weight:700; background:rgba(255,107,107,.1); }
[data-baseweb="tab-highlight"] { background:linear-gradient(90deg,#FF6B6B,#4ECDC4) !important; height:3px !important; border-radius:3px; }
/* sidebar */
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1128,#12172f) !important; border-right:1px solid rgba(255,255,255,.06); }
section[data-testid="stSidebar"] [role="radiogroup"] label { padding:.45rem .7rem; border-radius:10px; transition:background .2s, transform .15s; width:100%; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,107,107,.14); transform:translateX(3px); }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:linear-gradient(90deg,rgba(255,107,107,.28),rgba(78,205,196,.12)); font-weight:700; }
.stat-card { transition:transform .2s, box-shadow .2s; } .stat-card:hover { transform:translateY(-3px); box-shadow:0 8px 22px rgba(255,107,107,.2); }
/* dialog */
div[data-testid="stDialog"] { backdrop-filter:blur(6px); }
div[data-testid="stDialog"] div[role="dialog"] { background:linear-gradient(160deg,#141a38,#0b0f24) !important; border:1px solid rgba(255,107,107,.25);
  border-radius:18px; animation:mcPop .3s ease both; box-shadow:0 30px 80px rgba(0,0,0,.6); }
.big-title { letter-spacing:-.01em; } .meta-box { transition:transform .15s; } .meta-box:hover { transform:translateY(-2px); }
.plot { font-size:.95rem; }
iframe[data-testid="stVideo"] { border-radius:14px; box-shadow:0 12px 34px rgba(0,0,0,.5); aspect-ratio:16/9; height:auto !important; width:min(100%,860px); display:block; margin:0 auto; }
hr { border-color:rgba(255,255,255,.08) !important; }
[data-testid="stMain"] h2 { letter-spacing:-.015em; font-weight:800; }
[data-testid="stToast"] { border-left:4px solid #4ECDC4; }
@media (max-width: 1100px) and (min-width: 641px) {   /* card grids: 2 per row so buttons keep their labels */
  div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .mc-title) { flex-wrap:wrap; row-gap:.9rem; }
  div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .mc-title) > div[data-testid="stColumn"] {
    min-width:calc(50% - 1rem) !important; flex:1 1 calc(50% - 1rem) !important; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } }
@media (max-width: 640px) { .header { padding:1.1rem 1.2rem; } button[data-baseweb="tab"] { padding:.45rem .6rem; } }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def fmt_compact(n) -> str:
    try:
        n = float(n)
    except Exception:
        return "-"
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= limit:
            v = n / limit
            return f"{v:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{int(n)}"


def fmt_year(y) -> str:
    return str(int(y)) if pd.notna(y) else "-"


def fmt_genres(g, limit=None) -> str:
    parts = [p.strip() for p in str(g or "").replace("|", ",").split(",") if p.strip() and p.strip().lower() not in ("nan", "none", "\\n")]
    if limit:
        parts = parts[:limit]
    return ", ".join(parts) if parts else "-"


def fmt_rating(rating, votes=None) -> str:
    try:
        r = float(rating)
    except Exception:
        return "Not yet rated"
    if r <= 0 or (votes is not None and float(votes or 0) <= 0):
        return "Not yet rated"
    return f"⭐ {r:.1f}"


def genre_set(g) -> set:
    return {p.strip() for p in str(g or "").split(",") if p.strip() and p.strip().lower() not in ("nan", "none")}


# --------------------------------------------------------------------------
# Catalogue preparation
# --------------------------------------------------------------------------
def prepare_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw CSV and add helper columns. Index == row position afterwards."""
    df = df.copy()
    defaults = {"tconst": None, "titleType": "movie", "primaryTitle": "Untitled", "genres": "",
                "language": "Unknown", "mood": "", "runtimeMinutes": np.nan,
                "startYear": np.nan, "averageRating": 0.0, "numVotes": 0}
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
    df["primaryTitle"] = df["primaryTitle"].fillna("Untitled").astype(str)
    df["genres"] = (df["genres"].fillna("").astype(str)
                    .replace({"nan": "", "None": "", "\\N": ""}).str.replace(r"\s*,\s*", ",", regex=True))
    df["language"] = df["language"].fillna("Unknown").astype(str)
    df["mood"] = df["mood"].fillna("").astype(str).replace({"nan": ""})
    df["startYear"] = pd.to_numeric(df["startYear"], errors="coerce")
    df["averageRating"] = pd.to_numeric(df["averageRating"], errors="coerce").fillna(0.0)
    df["numVotes"] = pd.to_numeric(df["numVotes"], errors="coerce").fillna(0).astype(np.int64)
    df["runtimeMinutes"] = pd.to_numeric(df["runtimeMinutes"], errors="coerce")
    df["_type"] = df["titleType"].astype(str).str.lower()
    df["_title_lc"] = df["primaryTitle"].str.lower()

    rated = df["numVotes"] > 0
    c_mean = float(df.loc[rated, "averageRating"].mean()) if rated.any() else 6.0
    v = df["numVotes"].astype(float)
    df["wr"] = (v / (v + WR_M)) * df["averageRating"] + (WR_M / (v + WR_M)) * c_mean

    year_txt = df["startYear"].fillna(0).astype(int).astype(str)
    fallback = df["primaryTitle"] + "|" + year_txt
    df["_key"] = df["tconst"].where(df["tconst"].notna(), fallback).astype(str)
    return df.reset_index(drop=True)


def type_mask(df: pd.DataFrame, kind: str) -> pd.Series:
    t = df["_type"]
    series = t.isin(SERIES_TYPES)
    if kind == "tv":
        return series
    if kind == "movie":
        m = t.isin(["movie", "tvmovie"])
        return m if m.any() else ~series
    return pd.Series(True, index=df.index)


# --------------------------------------------------------------------------
# Filtering / sorting / pagination
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def filter_options(_df: pd.DataFrame, cache_key: str):
    genres = (_df["genres"].str.split(",").explode().str.strip())
    genres = sorted(g for g in genres.dropna().unique() if g)
    langs = sorted(_df["language"].dropna().unique().tolist())
    return genres, langs


def filter_catalog(df, query="", genre="All", lang="All", year_range=None, min_rating=0.0,
                   min_votes=0, kind="all", hidden=()):
    mask = pd.Series(True, index=df.index)
    if kind != "all":
        mask &= type_mask(df, kind)
    q = (query or "").strip().lower()
    if q:
        mask &= df["_title_lc"].str.contains(q, regex=False)
    if genre != "All":
        mask &= df["genres"].str.contains(genre, regex=False)
    if lang != "All":
        mask &= df["language"] == lang
    if year_range:
        mask &= df["startYear"].between(year_range[0], year_range[1])
    if min_rating:
        mask &= df["averageRating"] >= min_rating
    if min_votes:
        mask &= df["numVotes"] >= min_votes
    if hidden:
        mask &= ~df["_key"].isin(list(hidden))
    return df[mask]


def sort_catalog(df, sort_label, query=""):
    col, asc = SORT_OPTIONS.get(sort_label, SORT_OPTIONS["Best overall (weighted)"])
    q = (query or "").strip().lower()
    if q:  # titles that START with the query first, then the chosen sort
        starts = df["_title_lc"].str.startswith(q).astype(int)
        return df.assign(_rel=starts).sort_values(["_rel", col], ascending=[False, asc], kind="mergesort")
    return df.sort_values(col, ascending=asc, kind="mergesort")


def paginate(df, scope):
    total = len(df)
    pages = max(1, -(-total // PAGE_SIZE))
    key = f"pg_{scope}"
    page = min(max(1, st.session_state.get(key, 1)), pages)
    st.session_state[key] = page
    start = (page - 1) * PAGE_SIZE

    def _go(delta):
        st.session_state[key] = min(max(1, st.session_state[key] + delta), pages)

    c1, c2, c3 = st.columns([4, 1, 1])
    c1.markdown(f"<span style='color:#9ca3af;font-size:.9rem'>Showing {start + 1:,}-{min(start + PAGE_SIZE, total):,} of "
                f"<b style='color:#FF6B6B'>{total:,}</b> &nbsp;·&nbsp; page {page}/{pages:,}</span>", unsafe_allow_html=True)
    c2.button("◀ Prev", key=f"{key}_prev", disabled=page <= 1, on_click=_go, args=(-1,), use_container_width=True)
    c3.button("Next ▶", key=f"{key}_next", disabled=page >= pages, on_click=_go, args=(1,), use_container_width=True)
    return df.iloc[start:start + PAGE_SIZE]


def reset_page_on_change(scope, signature):
    sk = f"sig_{scope}"
    if st.session_state.get(sk) != signature:
        st.session_state[sk] = signature
        st.session_state[f"pg_{scope}"] = 1


# --------------------------------------------------------------------------
# Lists: watchlist / watched / hidden
# --------------------------------------------------------------------------
def _lists():
    if "lists" not in st.session_state:
        st.session_state["lists"] = {"watchlist": {}, "watched": {}, "hidden": {}}
    return st.session_state["lists"]


_KEEP = ["_key", "tconst", "titleType", "primaryTitle", "startYear", "genres", "averageRating", "numVotes",
         "language", "runtimeMinutes", "mood", "wr",
         "_upcoming", "release_date", "poster", "tmdb_id"]


def _slim(row) -> dict:
    d = {}
    for k in _KEEP:
        if k in row.index:
            v = row[k]
            d[k] = None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)
    return d


def in_list(row, name) -> bool:
    return row["_key"] in _lists()[name]


def toggle_list(row, name):
    lst = _lists()[name]
    k = row["_key"]
    label = {"watchlist": "watchlist", "watched": "watched list"}.get(name, name)
    if k in lst:
        lst.pop(k)
        st.session_state["_toast"] = (f"Removed from your {label}", "➖")
    else:
        st.session_state["_toast"] = (f"Added to your {label}", "✅")
        lst[k] = _slim(row)
        if name == "watched":                    # watched implies it's no longer "to watch"
            _lists()["watchlist"].pop(k, None)


def hide_title(row):
    _lists()["hidden"][row["_key"]] = str(row["primaryTitle"])
    _lists()["watchlist"].pop(row["_key"], None)


def hidden_keys() -> set:
    return set(_lists()["hidden"].keys())


def export_lists_json() -> str:
    return json.dumps(_lists(), default=str, indent=1)


def import_lists_json(text: str) -> bool:
    try:
        data = json.loads(text)
        for name in ("watchlist", "watched", "hidden"):
            if isinstance(data.get(name), dict):
                _lists()[name].update(data[name])
        return True
    except Exception:
        return False


def open_title(key, reopen=None):
    """Open the detail pop-up for `key` on the next run (fresh body every time, so no stale trailer/poster)."""
    st.session_state["open_n"] = st.session_state.get("open_n", 0) + 1
    st.session_state["open_key"] = key
    st.rerun()


def _after_action(context_key):
    """Re-run so counts update; re-open the pop-up the action came from."""
    if context_key:
        st.session_state["open_key"] = context_key
    st.rerun()


# --------------------------------------------------------------------------
# Recommender
# --------------------------------------------------------------------------
def _feature_texts(df: pd.DataFrame) -> pd.Series:
    g = df["genres"].str.replace(r"[,|]", " ", regex=True).str.strip()
    g = g.where(g != "", "nogenre")
    mood = df["mood"].str.replace(r"[,|]", " ", regex=True)
    lang = "lang_" + df["language"].str.replace(r"\W+", "_", regex=True)
    decade = "dec_" + (df["startYear"] // 10 * 10).fillna(0).astype(int).astype(str)
    def bucket(col, bins, prefix):
        b = pd.cut(df[col], bins, labels=[f"{prefix}{i}" for i in range(len(bins) - 1)])
        return b.astype(object).where(b.notna(), f"{prefix}na").astype(str)    # missing -> "<prefix>na", never NaN

    votes = bucket("numVotes", [-1, 500, 5000, 50000, 500000, np.inf], "v")
    band = bucket("averageRating", [-1, 4, 5.5, 6.5, 7.5, 8.5, 11], "r")
    rt = bucket("runtimeMinutes", [-1, 45, 80, 100, 120, 150, 1e9], "t")
    typ = "type_" + df["_type"].str.replace(r"\W+", "", regex=True)
    return (g + " " + g + " " + g + " " + mood + " " + lang + " " + decade + " " + votes + " " + band + " " + rt + " " + typ).fillna("")


@st.cache_resource(show_spinner="Building the recommendation index (one-time)...")
def build_index(_df: pd.DataFrame, version: int):
    texts = _feature_texts(_df)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2, dtype=np.float32)
    X = vec.fit_transform(texts).tocsr()
    quality = np.clip((_df["wr"].to_numpy() - 5.0) / 3.5, 0, 1).astype(np.float32)
    lv = np.log1p(_df["numVotes"].to_numpy().astype(np.float64))
    pop = ((lv - lv.min()) / (lv.max() - lv.min() + 1e-9)).astype(np.float32)
    return {"X": X, "vec": vec, "quality": quality, "pop": pop,
            "votes": _df["numVotes"].to_numpy(), "rating": _df["averageRating"].to_numpy(),
            "is_series": _df["_type"].isin(SERIES_TYPES).to_numpy(),
            "key_to_pos": dict(zip(_df["_key"], range(len(_df))))}


def query_vector(idx, rows, weights=None):
    """Normalised sparse query built from one or more title rows (dicts or Series)."""
    vecs, ws = [], []
    for i, r in enumerate(rows):
        pos = idx["key_to_pos"].get(r["_key"])
        if pos is not None:
            v = idx["X"][pos]
        else:                                    # title not in the main catalogue -> vectorise on the fly
            one = prepare_catalog(pd.DataFrame([dict(r)]))
            v = idx["vec"].transform(_feature_texts(one))
        vecs.append(v)
        ws.append(1.0 if weights is None else weights[i])
    if not vecs:
        return None
    total = sp.vstack([v * w for v, w in zip(vecs, ws)]).sum(axis=0)
    return normalize(sp.csr_matrix(total))


def taste_vector(idx):
    """Centroid of everything the user watched (weight 1) or saved (weight 0.5)."""
    L = _lists()
    rows = list(L["watched"].values()) + list(L["watchlist"].values())
    if not rows:
        return None
    w = [1.0] * len(L["watched"]) + [0.5] * len(L["watchlist"])
    return query_vector(idx, rows, w)


def _mmr(rel, S, n, lam):
    rel_n = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    sel, rem = [], list(range(len(rel)))
    while rem and len(sel) < n:
        if not sel:
            best = max(rem, key=lambda i: rel_n[i])
        else:
            best = max(rem, key=lambda i: lam * rel_n[i] - (1 - lam) * S[i, sel].max())
        sel.append(best)
        rem.remove(best)
    return sel


def recommend(idx, df, qvec, *, n=8, min_votes=500, min_rating=5.5, exclude_keys=(), diversity=0.65,
              salt="", pool=60, rerank=None, series=None):
    """Hybrid recommendation. diversity: 1.0 = pure relevance, lower = more varied."""
    if qvec is None:
        return df.iloc[0:0]
    sims = np.asarray((idx["X"] @ qvec.T).todense()).ravel()
    score = 0.65 * sims + 0.25 * idx["quality"] + 0.10 * idx["pop"]
    rng = np.random.default_rng(int(hashlib.md5(salt.encode()).hexdigest()[:8], 16))
    score = score + rng.random(len(score)) * 0.03          # per-seed variety among near-identical titles

    ok = (idx["votes"] >= min_votes) & (idx["rating"] >= min_rating)
    if series is not None:                                  # a movie's recommendations stay movies (and series stay series)
        ok &= idx["is_series"] == series
    for k in exclude_keys:
        p = idx["key_to_pos"].get(k)
        if p is not None:
            ok[p] = False
    score = np.where(ok, score, -np.inf)

    pool = min(pool, int(ok.sum()))
    if pool <= 0:
        return df.iloc[0:0]
    top = np.argpartition(-score, pool - 1)[:pool]
    top = top[np.argsort(-score[top])]

    rel = score[top].copy()
    if rerank is not None:
        extra = rerank(df.iloc[top])
        if extra is not None:
            rel_n = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
            rel = 0.6 * rel_n + 0.4 * extra
    Xp = idx["X"][top]
    S = (Xp @ Xp.T).toarray()
    sel = _mmr(rel, S, n, diversity)
    out = df.iloc[top[sel]].copy()
    out["_sim"] = sims[top[sel]]
    return out


def recommend_for_title(row, df, idx, *, n=8, diversity=0.65, min_votes=500, use_plot=False, salt_extra=""):
    q = query_vector(idx, [row])
    taste = taste_vector(idx)
    if q is not None and taste is not None:                 # hybrid: this title + your history
        q = normalize(sp.csr_matrix(q * 1.0 + taste * 0.35))
    L = _lists()
    exclude = {row["_key"], *L["watched"].keys(), *L["hidden"].keys()}
    rerank = (lambda cand: plot_similarity(row, cand)) if use_plot else None
    series = str(row.get("titleType", "")).lower() in SERIES_TYPES
    return recommend(idx, df, q, n=n, min_votes=min_votes, exclude_keys=exclude, diversity=diversity,
                     salt=row["_key"] + salt_extra, pool=40 if use_plot else 60, rerank=rerank, series=series)


def recommend_for_you(df, idx, *, n=8, diversity=0.7, salt=""):
    taste = taste_vector(idx)
    if taste is None:
        return df.iloc[0:0]
    L = _lists()
    exclude = {*L["watched"].keys(), *L["watchlist"].keys(), *L["hidden"].keys()}
    return recommend(idx, df, taste, n=n, exclude_keys=exclude, diversity=diversity, salt="foryou" + salt)


def why_text(seed_genres, cand_genres):
    shared = sorted(genre_set(seed_genres) & genre_set(cand_genres))
    return ("Shares: " + ", ".join(shared[:3])) if shared else ""


# --------------------------------------------------------------------------
# TMDB
# --------------------------------------------------------------------------
def _headers():
    try:
        tok = str(st.secrets["tmdb_token"]).strip()
    except Exception:
        return None
    if tok.lower().startswith("bearer "):
        tok = tok[7:]
    return {"accept": "application/json", "Authorization": f"Bearer {tok}"}


def missing_secrets():
    out = []
    for k in ("tmdb_token", "omdb_key"):
        try:
            st.secrets[k]
        except Exception:
            out.append(k)
    return out


def _resolve(h, tconst, title, year, is_tv):
    order = (("tv", "tv_results"), ("movie", "movie_results")) if is_tv else (("movie", "movie_results"), ("tv", "tv_results"))
    if tconst and str(tconst).startswith("tt"):
        try:
            r = requests.get(f"{TMDB}/find/{tconst}", headers=h, timeout=6,
                             params={"external_source": "imdb_id", "language": "en-US"})
            if r.ok:
                j = r.json()
                for ep, k in order:
                    if j.get(k):
                        return ep, j[k][0]
        except Exception:
            pass
    ep = "tv" if is_tv else "movie"
    try:
        params = {"query": title, "language": "en-US", "include_adult": "false"}
        if year is not None and not pd.isna(year):
            params["first_air_date_year" if is_tv else "year"] = int(year)
        r = requests.get(f"{TMDB}/search/{ep}", headers=h, params=params, timeout=6)
        if r.ok and r.json().get("results"):
            return ep, r.json()["results"][0]
    except Exception:
        pass
    return ep, None


def _pick_trailer(j):
    """Best YouTube video: official trailer > trailer > teaser > clip/featurette (so far fewer titles show no video)."""
    vids = [v for v in ((j.get("videos") or {}).get("results") or []) if v.get("site") == "YouTube" and v.get("key")]
    order = {"Trailer": 0, "Teaser": 1, "Clip": 2, "Featurette": 3, "Behind the Scenes": 4}
    vids = [v for v in vids if v.get("type") in order]
    vids.sort(key=lambda v: (order[v["type"]], 0 if v.get("official") else 1, 0 if v.get("iso_639_1") in ("en", j.get("original_language")) else 1))
    return vids[0]["key"] if vids else None


def _parse_details(j, ep):
    credits = j.get("credits") or {}
    if ep == "tv":
        directors = [c["name"] for c in (j.get("created_by") or [])]
    else:
        directors = [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"]
    prov = ((j.get("watch/providers") or {}).get("results") or {}).get("US") or {}
    runtime = j.get("runtime") or (j.get("episode_run_time") or [None])[0]
    sims = []
    for r in ((j.get("recommendations") or {}).get("results") or [])[:8]:
        sims.append({"title": r.get("title") or r.get("name"), "poster": r.get("poster_path"),
                     "rating": r.get("vote_average") or 0,
                     "year": (r.get("release_date") or r.get("first_air_date") or "")[:4]})
    return {"poster": j.get("poster_path"), "overview": j.get("overview") or "", "tagline": j.get("tagline") or "",
            "runtime": runtime, "directors": directors[:3], "cast": [c["name"] for c in credits.get("cast", [])[:6]],
            "stream": [p["provider_name"] for p in prov.get("flatrate", [])],
            "rent": [p["provider_name"] for p in (prov.get("rent", []) + prov.get("buy", []))][:6],
            "similar": sims, "tmdb_id": j.get("id"), "endpoint": ep,
            "seasons": j.get("number_of_seasons"), "episodes": j.get("number_of_episodes"),
            "status": j.get("status"), "networks": [n["name"] for n in (j.get("networks") or [])[:2]],
            "first_air": j.get("first_air_date"), "last_air": j.get("last_air_date"),
            "genres": [g["name"] for g in (j.get("genres") or [])],
            "trailer": _pick_trailer(j), "release_date": j.get("release_date") or "", "title": j.get("title") or j.get("name") or "",
            "language": j.get("original_language") or "",
            "next_ep": ((j.get("next_episode_to_air") or {}).get("air_date") or ""),
            "imdb_id": j.get("imdb_id") or (j.get("external_ids") or {}).get("imdb_id") or ""}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_tmdb_details(tconst, title, year, content_type):
    """One resolve + one details call (credits, providers, similar titles bundled)."""
    h = _headers()
    if not h:
        return {}
    is_tv = str(content_type).lower() in SERIES_TYPES
    ep, hit = _resolve(h, tconst, title, year, is_tv)
    if not hit:
        return {}
    try:
        r = requests.get(f"{TMDB}/{ep}/{hit['id']}", headers=h, timeout=8,
                         params={"language": "en-US", "append_to_response": "credits,watch/providers,recommendations,videos,external_ids",
                                 "include_video_language": VIDEO_LANGS})
        if r.ok:
            return _parse_details(r.json(), ep)
    except Exception:
        pass
    return {"poster": hit.get("poster_path"), "overview": hit.get("overview") or "", "similar": [],
            "tmdb_id": hit.get("id"), "endpoint": ep}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_tmdb_tv(series_id):
    h = _headers()
    if not h:
        return {}
    try:
        r = requests.get(f"{TMDB}/tv/{series_id}", headers=h, timeout=8,
                         params={"language": "en-US", "append_to_response": "credits,watch/providers,recommendations,videos,external_ids",
                                 "include_video_language": VIDEO_LANGS})
        if r.ok:
            j = r.json()
            d = _parse_details(j, "tv")
            d.update({"name": j.get("name"), "rating": j.get("vote_average") or 0, "votes": j.get("vote_count") or 0})
            return d
    except Exception:
        pass
    return {}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _overview(tconst, title, year, content_type):
    h = _headers()
    if not h:
        return ""
    is_tv = str(content_type).lower() in SERIES_TYPES
    _, hit = _resolve(h, tconst, title, year, is_tv)
    return (hit or {}).get("overview", "") or ""


def plot_similarity(seed_row, cand_df):
    """TF-IDF similarity of plot summaries, scaled 0-1. None if no plot text is available."""
    seed_text = _overview(seed_row.get("tconst"), seed_row["primaryTitle"], seed_row.get("startYear"), seed_row.get("titleType"))
    if not seed_text:
        return None
    with ThreadPoolExecutor(max_workers=8) as ex:
        texts = list(ex.map(lambda r: _overview(r.get("tconst"), r["primaryTitle"], r.get("startYear"), r.get("titleType")),
                            [r for _, r in cand_df.iterrows()]))
    if not any(texts):
        return None
    try:
        v = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit([seed_text] + texts)
        M = v.transform(texts)
        s = np.asarray((M @ v.transform([seed_text]).T).todense()).ravel()
    except ValueError:
        return None
    return np.clip(s / (s.max() + 1e-9), 0, 1)


@st.cache_data(ttl=1800, show_spinner=False)
def tmdb_get_list(path, extra=None):
    h = _headers()
    if not h:
        return []
    try:
        r = requests.get(f"{TMDB}{path}", headers=h, timeout=8, params={"language": "en-US", **(extra or {})})
        if r.ok:
            return r.json().get("results", [])
    except Exception:
        pass
    return []


@st.cache_data(ttl=3600, show_spinner=False)
def tmdb_get_obj(path):
    h = _headers()
    if not h:
        return {}
    try:
        r = requests.get(f"{TMDB}{path}", headers=h, timeout=8, params={"language": "en-US"})
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {}



# --------------------------------------------------------------------------
# IMDb rating (OMDb)
class _OmdbError(Exception):
    pass


def _omdb_key():
    try:
        return str(st.secrets["omdb_key"]).strip()
    except Exception:
        return None


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _omdb_lookup(imdb_id, title, year):
    """Cached only on success (an exception is never cached, so a rate-limit or outage doesn't stick for a day)."""
    key = _omdb_key()
    if not key:
        raise _OmdbError("no key")
    params = {"apikey": key}
    if imdb_id and str(imdb_id).startswith("tt"):
        params["i"] = imdb_id
    elif title:
        params.update({"t": title, "type": "movie" if not year else "", **({"y": str(year)} if year else {})})
        params = {k: v for k, v in params.items() if v != ""}
    else:
        raise _OmdbError("nothing to look up")
    r = requests.get("https://www.omdbapi.com/", params=params, timeout=6)
    j = r.json() if r.ok else {}
    if j.get("Response") == "False":
        raise _OmdbError(j.get("Error") or "not found")
    if not r.ok:
        raise _OmdbError(f"HTTP {r.status_code}")
    rating = float(j["imdbRating"]) if j.get("imdbRating") not in (None, "N/A") else None
    votes = int(str(j.get("imdbVotes", "0")).replace(",", "")) if j.get("imdbVotes") not in (None, "N/A") else None
    return rating, votes, j.get("imdbID") or imdb_id


def fetch_imdb_rating(imdb_id, title="", year=""):
    """(rating, votes) from IMDb data; looks up by IMDb id, or by title+year when the id is unknown. (None, None) on any failure."""
    try:
        rating, votes, _ = _omdb_lookup(imdb_id or "", title or "", str(year or ""))
        return rating, votes
    except Exception:
        return None, None


@st.cache_data(ttl=600, show_spinner=False)
def omdb_health():
    """(ok, message) for the ratings service, used by the Analytics health panel."""
    if not _omdb_key():
        return False, "No ratings key is configured."
    try:
        r = requests.get("https://www.omdbapi.com/", params={"apikey": _omdb_key(), "i": "tt0111161"}, timeout=6)
        j = r.json() if r.content else {}
        if j.get("Response") == "True" and j.get("imdbRating"):
            return True, "Working"
        return False, j.get("Error") or f"HTTP {r.status_code}"
    except Exception as e:
        return False, f"Unreachable ({type(e).__name__})"


def imdb_badge(rating, votes=None, imdb_id=None) -> str:
    """Yellow IMDb badge HTML (links to the IMDb page when the id is known)."""
    if not rating:
        return ""
    txt = f"<span class='imdb'>IMDb</span> <b>{float(rating):.1f}</b><span class='imdb-of'>/10</span>"
    if votes:
        txt += f" <span class='imdb-votes'>{fmt_compact(votes)} votes</span>"
    if imdb_id and str(imdb_id).startswith("tt"):
        return f"<a class='imdb-link' href='https://www.imdb.com/title/{esc(imdb_id)}/' target='_blank' rel='noopener'>{txt}</a>"
    return f"<span class='imdb-link'>{txt}</span>"


# --------------------------------------------------------------------------
# Upcoming releases
# --------------------------------------------------------------------------
GENRE_IDS = {"Action": 28, "Adventure": 12, "Animation": 16, "Comedy": 35, "Crime": 80, "Documentary": 99, "Drama": 18,
             "Family": 10751, "Fantasy": 14, "Horror": 27, "Mystery": 9648, "Romance": 10749, "Sci-Fi": 878, "Thriller": 53}
TV_GENRE_IDS = {"Action & Adventure": 10759, "Animation": 16, "Comedy": 35, "Crime": 80, "Documentary": 99, "Drama": 18,
                "Family": 10751, "Kids": 10762, "Mystery": 9648, "Reality": 10764, "Sci-Fi & Fantasy": 10765,
                "Soap": 10766, "Talk": 10767, "War & Politics": 10768, "Western": 37}
TV_LANGS = {"Any language": "", "English": "en", "Hindi": "hi", "Tamil": "ta", "Telugu": "te", "Malayalam": "ml",
            "Korean": "ko", "Japanese": "ja", "Spanish": "es", "Turkish": "tr", "French": "fr"}
_ID_TO_GENRE = {**{v: k for k, v in TV_GENRE_IDS.items()}, **{v: k for k, v in GENRE_IDS.items()}}
UP_REGIONS = {"Worldwide": "", "United States": "US", "India": "IN", "United Kingdom": "GB"}
UP_LANGS = {"Any language": "", "English": "en", "Hindi": "hi", "Tamil": "ta", "Telugu": "te", "Malayalam": "ml",
            "Kannada": "kn", "Marathi": "mr", "Korean": "ko", "Japanese": "ja"}


def discover_tv(sort="popularity.desc", genre="All", lang="", fa_from=None, fa_to=None, air_from=None, air_to=None,
                min_votes=0, page=1):
    """TV discover. fa_* filter first air date, air_* filter any episode air date. Returns (results, total_pages)."""
    h = _headers()
    if not h:
        return [], 0
    params = {"language": "en-US", "include_adult": "false", "page": int(page), "sort_by": sort}
    for k, v in (("first_air_date.gte", fa_from), ("first_air_date.lte", fa_to), ("air_date.gte", air_from),
                 ("air_date.lte", air_to)):
        if v:
            params[k] = v
    if genre != "All":
        params["with_genres"] = TV_GENRE_IDS[genre]
    if lang:
        params["with_original_language"] = lang
    if min_votes:
        params["vote_count.gte"] = int(min_votes)
    try:
        r = requests.get(f"{TMDB}/discover/tv", headers=h, params=params, timeout=8)
        if r.ok:
            j = r.json()
            return [x for x in j.get("results", []) if x.get("name")], min(int(j.get("total_pages") or 1), 500)
    except Exception:
        pass
    return [], 0


@st.cache_data(ttl=1800, show_spinner=False)
def discover_tv_cached(sort, genre, lang, fa_from, fa_to, air_from, air_to, min_votes, page):
    return discover_tv(sort, genre, lang, fa_from, fa_to, air_from, air_to, min_votes, page)


@st.cache_data(ttl=1800, show_spinner=False)
def search_tv_cached(query, page):
    h = _headers()
    if not h or not query.strip():
        return [], 0
    try:
        r = requests.get(f"{TMDB}/search/tv", headers=h, timeout=8,
                         params={"query": query, "language": "en-US", "include_adult": "false", "page": int(page)})
        if r.ok:
            j = r.json()
            return [x for x in j.get("results", []) if x.get("name")], min(int(j.get("total_pages") or 1), 20)
    except Exception:
        pass
    return [], 0


def discover_movies(sort="popularity.desc", genre="All", lang="", region="", date_from=None, date_to=None,
                    origin="", min_votes=0, page=1):
    """TMDB discover for movies. Dates are ISO strings (inclusive). Returns (results, total_pages)."""
    h = _headers()
    if not h:
        return [], 0
    params = {"language": "en-US", "include_adult": "false", "page": int(page), "sort_by": sort}
    gte, lte = ("release_date.gte", "release_date.lte") if region else ("primary_release_date.gte", "primary_release_date.lte")
    if region:
        params.update({"region": region, "with_release_type": "2|3"})
    if date_from:
        params[gte] = date_from
    if date_to:
        params[lte] = date_to
    if genre != "All":
        params["with_genres"] = GENRE_IDS[genre]
    if lang:
        params["with_original_language"] = lang
    if origin:
        params["with_origin_country"] = origin
    if min_votes:
        params["vote_count.gte"] = int(min_votes)
    try:
        r = requests.get(f"{TMDB}/discover/movie", headers=h, params=params, timeout=8)
        if r.ok:
            j = r.json()
            res = [x for x in j.get("results", []) if x.get("release_date")]
            return res, min(int(j.get("total_pages") or 1), 500)
    except Exception:
        pass
    return [], 0


@st.cache_data(ttl=1800, show_spinner=False)
def discover_cached(sort, genre, lang, region, date_from, date_to, origin, min_votes, page):
    return discover_movies(sort, genre, lang, region, date_from, date_to, origin, min_votes, page)


def upcoming_cached(region, sort, genre, lang, page):
    """Releases from today to 2 years out. Dates are computed on every run, so released titles drop off by themselves."""
    today = dt.date.today()
    return discover_cached(sort, genre, lang, region, today.isoformat(), (today + dt.timedelta(days=730)).isoformat(), "", 0, page)


def released_cached(region, genre, lang, page, days=45):
    """Movies that came out in the last `days` days, most popular first."""
    today = dt.date.today()
    return discover_cached("popularity.desc", genre, lang, region, (today - dt.timedelta(days=days)).isoformat(),
                           today.isoformat(), "", 0, page)


INDIAN_CODES = {"hi", "ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "bho", "or", "as", "ur"}


def search_indian(query, page=1):
    """Title search limited to Indian-language films. Returns (results, total_pages)."""
    h = _headers()
    if not h or not query.strip():
        return [], 0
    try:
        r = requests.get(f"{TMDB}/search/movie", headers=h, timeout=8,
                         params={"query": query, "language": "en-US", "include_adult": "false", "page": int(page)})
        if r.ok:
            j = r.json()
            res = [x for x in j.get("results", []) if x.get("original_language") in INDIAN_CODES and x.get("release_date")]
            return res, min(int(j.get("total_pages") or 1), 20)
    except Exception:
        pass
    return [], 0


@st.cache_data(ttl=1800, show_spinner=False)
def search_indian_cached(query, page):
    return search_indian(query, page)


INDIAN_LANGS = {"All Indian languages": "", "Hindi": "hi", "Tamil": "ta", "Telugu": "te", "Malayalam": "ml", "Kannada": "kn",
                "Bengali": "bn", "Marathi": "mr", "Punjabi": "pa", "Gujarati": "gu", "Bhojpuri": "bho", "Odia": "or",
                "Assamese": "as", "Urdu": "ur"}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_tmdb_movie(tmdb_id):
    h = _headers()
    if not h:
        return {}
    try:
        r = requests.get(f"{TMDB}/movie/{int(tmdb_id)}", headers=h, timeout=8,
                         params={"language": "en-US", "append_to_response": "credits,watch/providers,recommendations,videos,external_ids",
                                 "include_video_language": VIDEO_LANGS})
        if r.ok:
            d = _parse_details(r.json(), "movie")
            d["rating"], d["votes"] = r.json().get("vote_average") or 0, r.json().get("vote_count") or 0
            return d
    except Exception:
        pass
    return {}


def upcoming_row(item) -> pd.Series:
    """Turn a TMDB movie result into a watchlist-compatible row."""
    is_tv = "title" not in item and bool(item.get("name"))
    rd = item.get("release_date") or item.get("first_air_date") or ""
    names = item.get("genre_names") or [_ID_TO_GENRE[g] for g in (item.get("genre_ids") or []) if g in _ID_TO_GENRE]
    return pd.Series({"_key": f"{'tmdbtv' if is_tv else 'tmdb'}:{item['id']}", "tconst": None,
                      "titleType": "tvseries" if is_tv else "movie",
                      "primaryTitle": item.get("title") or item.get("name") or item.get("original_title") or "?",
                      "startYear": float(rd[:4]) if rd[:4].isdigit() else np.nan, "genres": ", ".join(names),
                      "averageRating": item.get("vote_average") or np.nan, "numVotes": item.get("vote_count") or np.nan,
                      "language": item.get("original_language") or "",
                      "runtimeMinutes": np.nan, "mood": "", "wr": np.nan,
                      "_upcoming": True, "release_date": rd, "poster": item.get("poster_path"), "tmdb_id": item["id"]})


def _is_upcoming(row) -> bool:
    v = row.get("_upcoming") if hasattr(row, "get") else None
    return isinstance(v, (bool, np.bool_)) and bool(v)


def release_label(rd) -> str:
    """'Mar 5, 2027 · in 87 days' / 'Out now'."""
    try:
        d = dt.date.fromisoformat(str(rd)[:10])
    except Exception:
        return "Release date TBA"
    days = (d - dt.date.today()).days
    nice = d.strftime("%b %-d, %Y") if hasattr(d, "strftime") else str(d)
    if days > 1:
        return f"{nice} · in {days} days"
    if days == 1:
        return f"{nice} · tomorrow"
    if days == 0:
        return f"{nice} · today!"
    return f"{nice} · out now"


def _short_label(rd) -> str:
    try:
        days = (dt.date.fromisoformat(str(rd)[:10]) - dt.date.today()).days
    except Exception:
        return "Date TBA"
    return "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days" if days > 1 else "out now"


def _tmdb_meta(row, short=False) -> str:
    """Future release -> date + countdown; already out -> rating + year (+ votes)."""
    rl = release_label(row["release_date"])
    if "out now" in rl and pd.notna(row["numVotes"]) and float(row["numVotes"] or 0) > 0:
        return (f"{fmt_rating(row['averageRating'], row['numVotes'])} &nbsp;·&nbsp; {fmt_year(row['startYear'])}"
                f" &nbsp;·&nbsp; 👥 {fmt_compact(row['numVotes'])}")
    return f"📅 {esc(_short_label(row['release_date']) if short else rl)}"


def poster_html(path, badge="", soon=False, size="w342"):
    """Poster with a rating/date pill that zooms slightly on card hover. Falls back to the gradient placeholder."""
    pill = f"<span class='pbadge{' soon' if soon else ''}'>{badge}</span>" if badge else ""
    if path:
        return f"<div class='poster'>{pill}<img loading='lazy' alt='' src='{IMG}/{size}{path}'></div>"
    return f"<div class='poster'>{pill}<div class='placeholder' style='height:100%'>🎬</div></div>"


def _poster_badge(row):
    """('7.5', False) for released titles with votes, ('Mar 5', True) for upcoming."""
    rl = release_label(row["release_date"])
    if "out now" in rl and pd.notna(row["numVotes"]) and float(row["numVotes"] or 0) > 0 and pd.notna(row["averageRating"]):
        return f"⭐ {float(row['averageRating']):.1f}", False
    try:
        d = dt.date.fromisoformat(str(row["release_date"])[:10])
        return f"📅 {d.strftime('%b')} {d.day}", True
    except Exception:
        return "Soon", True


def upcoming_grid(items, scope, cols=4):
    for i in range(0, len(items), cols):
        for c, item in zip(st.columns(cols), items[i:i + cols]):
            with c:
                row = upcoming_row(item)
                with st.container(border=True):
                    badge, soon = _poster_badge(row)
                    st.markdown(poster_html(item.get("poster_path"), badge, soon), unsafe_allow_html=True)
                    st.markdown(f"<div class='mc-title' title='{esc(row['primaryTitle'])}'>{esc(row['primaryTitle'])}</div>"
                                f"<div class='mc-meta'>{_tmdb_meta(row, True)}</div>"
                                f"<div class='mc-sub'>{esc(fmt_genres(row['genres'], 3))}</div>", unsafe_allow_html=True)
                    a, b = st.columns([3, 2])
                    if a.button("▶ Trailer", key=f"{scope}_up_{item['id']}", use_container_width=True):
                        open_title(row["_key"])
                    saved = in_list(row, "watchlist")
                    if b.button("✅" if saved else "➕", key=f"{scope}_upwl_{item['id']}", use_container_width=True,
                                help="Remove from watchlist" if saved else "Add to watchlist"):
                        toggle_list(row, "watchlist")
                        st.rerun()


def spotlight(item, scope="spot"):
    """Big featured banner for one movie."""
    row = upcoming_row(item)
    with st.container(border=True):
        a, b = st.columns([1, 3])
        with a:
            poster_or_placeholder(item.get("poster_path"), "🎬", "w342")
        with b:
            ov = (item.get("overview") or "").strip()
            st.markdown(f"<div class='big-title'>{esc(row['primaryTitle'])}</div>"
                        f"<div class='mc-meta' style='margin:.3rem 0'>{_tmdb_meta(row)}</div>"
                        f"<div class='mc-sub'>{esc(fmt_genres(row['genres'], 4))}</div>"
                        + (f"<div class='plot' style='margin-top:.6rem'>{esc(ov[:320] + ('...' if len(ov) > 320 else ''))}</div>" if ov else ""),
                        unsafe_allow_html=True)
            c1, c2, _ = st.columns([1, 1, 2])
            if c1.button("▶ Trailer", key=f"{scope}_sp_{item['id']}", use_container_width=True):
                open_title(row["_key"])
            saved = in_list(row, "watchlist")
            if c2.button("✅ Saved" if saved else "➕ Watchlist", key=f"{scope}_spwl_{item['id']}", use_container_width=True):
                toggle_list(row, "watchlist")
                st.rerun()


def trailer_block(d, title, year=None, default_open=True, key=""):
    """Trailer toggle: plays the official YouTube trailer inline, or offers a YouTube search when none is listed."""
    if d.get("trailer"):
        if st.toggle("▶ Watch trailer", value=default_open, key=f"trailer_{key}"):
            st.video(f"https://www.youtube.com/watch?v={d['trailer']}")
    else:
        q = requests.utils.quote(f"{title} {fmt_year(year) if year is not None and not pd.isna(year) else ''} official trailer".strip())
        st.caption(f"Trailer not available here. [Find it on YouTube](https://www.youtube.com/results?search_query={q})")

# --------------------------------------------------------------------------
# UI building blocks
# --------------------------------------------------------------------------
def poster_or_placeholder(path, emoji="🎬", size="w500"):
    if path:
        st.image(f"{IMG}/{size}{path}", use_container_width=True)
    else:
        st.markdown(f"<div class='placeholder'>{emoji}</div>", unsafe_allow_html=True)


def title_card(row, scope, *, why="", context_key=None, hide_button=False):
    """Compact card with an Open button (and optional Hide)."""
    key = row["_key"]
    meta = (_tmdb_meta(row) if _is_upcoming(row) else
            f"{fmt_rating(row['averageRating'], row['numVotes'])}"
            f" &nbsp;·&nbsp; {fmt_year(row['startYear'])} &nbsp;·&nbsp; 👥 {fmt_compact(row['numVotes'])}")
    with st.container(border=True):
        st.markdown(
            f"<div class='mc-title' title='{esc(row['primaryTitle'])}'>{esc(row['primaryTitle'])}</div>"
            f"<div class='mc-meta'>{meta}</div>"
            f"<div class='mc-sub'>{esc(fmt_genres(row['genres'], 3))}</div>", unsafe_allow_html=True)
        if why:
            st.caption(why)
        if hide_button:
            c1, c2 = st.columns([3, 2])
            opened = c1.button("Open", key=f"{scope}_open_{key}", use_container_width=True)
            hidden_now = c2.button("🙈", key=f"{scope}_hide_{key}", help="Not interested - hide from recommendations",
                                   use_container_width=True)
        else:
            opened = st.button("Open", key=f"{scope}_open_{key}", use_container_width=True)
            hidden_now = False
        if opened:
            open_title(key)
        if hidden_now:
            hide_title(row)
            _after_action(context_key)


def title_grid(df, scope, cols=3, **kw):
    rows = [r for _, r in df.iterrows()]
    for i in range(0, len(rows), cols):
        cs = st.columns(cols)
        for c, r in zip(cs, rows[i:i + cols]):
            with c:
                title_card(r, scope, **kw)


def list_buttons(row, context_key):
    c1, c2, c3 = st.columns(3)
    k = row["_key"]
    if c1.button("✅ In watchlist" if in_list(row, "watchlist") else "➕ Watchlist", key=f"wl_{context_key}_{k}", use_container_width=True):
        toggle_list(row, "watchlist")
        _after_action(context_key)
    if c2.button("👁 Watched ✓" if in_list(row, "watched") else "👁 Mark watched", key=f"wt_{context_key}_{k}", use_container_width=True):
        toggle_list(row, "watched")
        _after_action(context_key)
    if c3.button("🙈 Not interested", key=f"hd_{context_key}_{k}", use_container_width=True,
                 help="Hide this title from recommendations"):
        hide_title(row)
        st.session_state.pop("open_key", None)
        st.rerun()


def render_sidebar_lists(slot):
    L = _lists()
    wl, wt, hd = len(L["watchlist"]), len(L["watched"]), len(L["hidden"])
    with slot:
        st.markdown("### ❤️ My List")
        if wl == wt == hd == 0:
            st.caption("Nothing saved yet. Open a title and add it.")
            return
        a, b = st.columns(2)
        a.markdown(f"<div class='stat-card'><div class='stat-value'>{wl}</div><div class='stat-label'>To watch</div></div>", unsafe_allow_html=True)
        b.markdown(f"<div class='stat-card'><div class='stat-value'>{wt}</div><div class='stat-label'>Watched</div></div>", unsafe_allow_html=True)
        if hd:
            st.caption(f"{hd} hidden from recommendations")


# --------------------------------------------------------------------------
# Detail dialogs
# --------------------------------------------------------------------------
_CTX = {}


def _dialog(title):
    """st.dialog whose whole body sits in a container keyed per opening, so the browser remounts it (no stale video)."""
    def deco(fn):
        @functools.wraps(fn)
        def inner(*a):
            with st.container(key=f"dlgbody_{st.session_state.get('open_n', 0)}"):
                return fn(*a)
        return st.dialog(title, width="large")(inner)
    return deco


def set_context(catalog, idx):
    _CTX["catalog"], _CTX["idx"] = catalog, idx


def _row_for_key(key):
    cat, idx = _CTX["catalog"], _CTX["idx"]
    pos = idx["key_to_pos"].get(key)
    if pos is not None:
        return cat.iloc[pos]
    saved = {**_lists()["watchlist"], **_lists()["watched"]}.get(key)
    return pd.Series(saved) if saved else None


@_dialog("🎬 Title details")
def movie_dialog(key):
    row = _row_for_key(key)
    if row is None:
        st.warning("Couldn't find that title.")
        return
    cat, idx = _CTX["catalog"], _CTX["idx"]
    with st.spinner("Loading details..."):
        d = fetch_tmdb_details(row.get("tconst"), row["primaryTitle"], row.get("startYear"), row.get("titleType"))

    left, right = st.columns([1, 2])
    with left:
        poster_or_placeholder(d.get("poster"))
    with right:
        runtime = d.get("runtime") or row.get("runtimeMinutes")
        rt = f"{int(runtime)} min" if runtime and not pd.isna(runtime) else "-"
        st.markdown(
            f"<div class='big-title'>{esc(row['primaryTitle'])}</div>"
            f"<div class='big-rating'>{imdb_badge(row['averageRating'], row['numVotes'], row.get('tconst')) or 'Not yet rated'}</div>"
            + (f"<div style='color:#9ca3af;font-style:italic'>{esc(d['tagline'])}</div>" if d.get("tagline") else "")
            + "<div class='meta-grid'>"
            f"<div class='meta-box'><div class='meta-label'>YEAR</div><div class='meta-value'>{fmt_year(row['startYear'])}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>LANGUAGE</div><div class='meta-value'>{esc(row['language'])}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>RUNTIME</div><div class='meta-value'>{rt}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>GENRES</div><div class='meta-value'>{esc(fmt_genres(row['genres'], 3))}</div></div>"
            "</div>", unsafe_allow_html=True)
        if d.get("directors"):
            st.markdown(f"**Director:** {', '.join(d['directors'])}")
        if d.get("cast"):
            st.markdown(f"**Cast:** {', '.join(d['cast'][:5])}")

    plot = d.get("overview") or "A plot summary isn't available for this title yet."
    st.markdown(f"<div class='plot'>{esc(plot)}</div>", unsafe_allow_html=True)
    trailer_block(d, row["primaryTitle"], row.get("startYear"), key=f"m_{key}")
    if d.get("stream") or d.get("rent"):
        chips = "".join(f"<span class='chip'>{esc(p)}</span>" for p in d.get("stream", []))
        st.markdown("**Where to watch (US)**<br>" + chips, unsafe_allow_html=True)
        if d.get("rent"):
            st.caption("Rent / buy: " + ", ".join(d["rent"]))

    list_buttons(row, key)

    # ----- recommendations -------------------------------------------------
    st.divider()
    st.markdown(f"### 🎯 Because you viewed **{esc(row['primaryTitle'])}**")
    with st.expander("⚙️ Tune recommendations"):
        diversity = st.slider("Variety  ←  more varied | more similar  →", 0.3, 1.0, 0.65, 0.05, key=f"div_{key}")
        n = st.select_slider("How many", [4, 8, 12, 16], value=8, key=f"n_{key}")
        min_votes = st.select_slider("Ignore titles with fewer votes than", [0, 100, 500, 1000, 5000], value=500, key=f"mv_{key}")
        use_plot = st.checkbox("Also compare plot summaries (slower)", key=f"plot_{key}")
        shuffle = st.button("🔀 Show me different ones", key=f"shuf_{key}")
        if shuffle:
            st.session_state[f"salt_{key}"] = st.session_state.get(f"salt_{key}", 0) + 1
    salt = str(st.session_state.get(f"salt_{key}", 0))
    with st.spinner("Finding recommendations..."):
        recs = recommend_for_title(row, cat, idx, n=n, diversity=diversity, min_votes=min_votes,
                                   use_plot=use_plot, salt_extra=salt)
    if recs.empty:
        st.info("No recommendations match these settings. Try lowering the vote threshold.")
    else:
        if _lists()["watched"] or _lists()["watchlist"]:
            st.caption("Blended with your watch history.")
        for i in range(0, len(recs), 4):
            cs = st.columns(4)
            for c, (_, r) in zip(cs, recs.iloc[i:i + 4].iterrows()):
                with c:
                    title_card(r, f"rec_{key}", why=why_text(row["genres"], r["genres"]), context_key=key, hide_button=True)

    if d.get("similar"):
        st.divider()
        st.markdown("### 🍿 More like this")
        cs = st.columns(4)
        for c, s in zip(cs, d["similar"][:4]):
            with c:
                if s.get("poster"):
                    st.image(f"{IMG}/w185{s['poster']}", use_container_width=True)
                st.caption(f"**{s['title']}** · {s['year']}" + (f" · ⭐ {s['rating']:.1f}" if s["rating"] else ""))


@_dialog("📺 Series details")
def tv_dialog(series_id):
    with st.spinner("Loading series..."):
        d = fetch_tmdb_tv(series_id)
    if not d:
        st.warning("Couldn't load this series right now.")
        return
    left, right = st.columns([1, 2])
    with left:
        poster_or_placeholder(d.get("poster"), "📺")
    with right:
        imdb_r, imdb_v = fetch_imdb_rating(d.get("imdb_id"), d.get("name") or "", (d.get("first_air") or "")[:4])
        rating = (imdb_badge(imdb_r, imdb_v, d.get("imdb_id")) if imdb_r else
                  (f"⭐ {d['rating']:.1f}/10 audience score" if d.get("rating") else "Not yet rated"))
        st.markdown(
            f"<div class='big-title'>{esc(d.get('name', 'Unknown'))}</div><div class='big-rating'>{rating}</div>"
            "<div class='meta-grid'>"
            f"<div class='meta-box'><div class='meta-label'>FIRST AIRED</div><div class='meta-value'>{esc(d.get('first_air') or '-')}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>SEASONS</div><div class='meta-value'>{d.get('seasons') or '-'}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>EPISODES</div><div class='meta-value'>{d.get('episodes') or '-'}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>STATUS</div><div class='meta-value'>{esc(d.get('status') or '-')}</div></div>"
            "</div>", unsafe_allow_html=True)
        if d.get("next_ep"):
            st.markdown(f"**Next episode:** {esc(release_label(d['next_ep']))}")
        st.markdown(f"**Genres:** {', '.join(d.get('genres', [])) or '-'}")
        if d.get("networks"):
            st.markdown(f"**Network:** {', '.join(d['networks'])}")
        if d.get("cast"):
            st.markdown(f"**Cast:** {', '.join(d['cast'][:5])}")
    st.markdown(f"<div class='plot'>{esc(d.get('overview') or 'No description available.')}</div>", unsafe_allow_html=True)
    trailer_block(d, d.get("name") or "", None, key=f"tv_{series_id}")
    ctx = f"tmdbtv:{series_id}"
    trow = upcoming_row({"id": series_id, "name": d.get("name"), "first_air_date": d.get("first_air") or "",
                         "genre_names": d.get("genres") or [], "original_language": d.get("language"),
                         "poster_path": d.get("poster"), "vote_average": d.get("rating"), "vote_count": d.get("votes")})
    b1, b2 = st.columns(2)
    if b1.button("✅ In watchlist (tap to remove)" if in_list(trow, "watchlist") else "➕ Add to watchlist",
                 key=f"tvwl_{series_id}", use_container_width=True):
        toggle_list(trow, "watchlist")
        _after_action(ctx)
    if b2.button("🙈 Not interested", key=f"tvhd_{series_id}", use_container_width=True):
        hide_title(trow)
        st.session_state.pop("open_key", None)
        st.rerun()
    if d.get("stream"):
        st.markdown("**Where to watch (US)**<br>" + "".join(f"<span class='chip'>{esc(p)}</span>" for p in d["stream"]), unsafe_allow_html=True)
    if d.get("similar"):
        st.markdown("### 🍿 More like this")
        cs = st.columns(4)
        for c, s in zip(cs, d["similar"][:4]):
            with c:
                if s.get("poster"):
                    st.image(f"{IMG}/w185{s['poster']}", use_container_width=True)
                st.caption(f"**{s['title']}** · {s['year']}")


@_dialog("🎬 Movie details")
def upcoming_dialog(key):
    tid = int(str(key).split(":", 1)[1])
    with st.spinner("Loading details..."):
        d = fetch_tmdb_movie(tid)
    saved = _lists()["watchlist"].get(key)
    if not d and not saved:
        st.warning("Couldn't load this title right now.")
        return
    title = d.get("title") or (saved or {}).get("primaryTitle") or "?"
    rd = d.get("release_date") or (saved or {}).get("release_date") or ""
    row = upcoming_row({"id": tid, "title": title, "release_date": rd, "genre_names": d.get("genres") or [],
                        "original_language": d.get("language"), "poster_path": d.get("poster") or (saved or {}).get("poster")})
    left, right = st.columns([1, 2])
    with left:
        poster_or_placeholder(row["poster"])
    with right:
        runtime = d.get("runtime")
        st.markdown(
            f"<div class='big-title'>{esc(title)}</div>"
            f"<div class='big-rating'>📅 {esc(release_label(rd))}</div>"
            + (f"<div style='color:#9ca3af;font-style:italic'>{esc(d['tagline'])}</div>" if d.get("tagline") else "")
            + "<div class='meta-grid'>"
            f"<div class='meta-box'><div class='meta-label'>RELEASE</div><div class='meta-value'>{esc(rd or 'TBA')}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>LANGUAGE</div><div class='meta-value'>{esc((d.get('language') or '-').upper())}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>RUNTIME</div><div class='meta-value'>{f'{int(runtime)} min' if runtime else '-'}</div></div>"
            f"<div class='meta-box'><div class='meta-label'>GENRES</div><div class='meta-value'>{esc(fmt_genres(row['genres'], 3))}</div></div>"
            "</div>", unsafe_allow_html=True)
        if d.get("directors"):
            st.markdown(f"**Director:** {', '.join(d['directors'])}")
        if d.get("cast"):
            st.markdown(f"**Cast:** {', '.join(d['cast'][:5])}")
    st.markdown(f"<div class='plot'>{esc(d.get('overview') or 'No synopsis yet.')}</div>", unsafe_allow_html=True)
    trailer_block(d, title, row["startYear"], default_open=True, key=f"u_{tid}")
    imdb_r, imdb_v = fetch_imdb_rating(d.get("imdb_id"), title, (rd or "")[:4])
    if imdb_r:
        st.markdown(imdb_badge(imdb_r, imdb_v, d.get("imdb_id")), unsafe_allow_html=True)
    elif d.get("votes"):
        st.caption(f"⭐ {d.get('rating', 0):.1f}/10 audience score from {int(d['votes']):,} votes")
    c1, c2 = st.columns(2)
    if c1.button("✅ In watchlist (tap to remove)" if in_list(row, "watchlist") else "➕ Add to watchlist",
                 key=f"upwl_dlg_{tid}", use_container_width=True):
        toggle_list(row, "watchlist")
        _after_action(key)
    if c2.button("🙈 Not interested", key=f"uphd_dlg_{tid}", use_container_width=True):
        hide_title(row)
        st.session_state.pop("open_key", None)
        st.rerun()
    if d.get("similar"):
        st.divider()
        st.markdown("### 🍿 Similar titles")
        for c, sm in zip(st.columns(4), d["similar"][:4]):
            with c:
                if sm.get("poster"):
                    st.image(f"{IMG}/w185{sm['poster']}", use_container_width=True)
                st.caption(f"**{sm['title']}** · {sm['year']}")


def show_pending_dialogs():
    """Call at the END of the script so a click made earlier in the same run can open its dialog."""
    toast = st.session_state.pop("_toast", None)
    if toast:
        st.toast(toast[0], icon=toast[1])
    tv = st.session_state.pop("open_tv", None)
    key = st.session_state.pop("open_key", None)
    if tv:
        tv_dialog(tv)
    elif key and str(key).startswith("tmdbtv:"):
        tv_dialog(int(str(key).split(":", 1)[1]))
    elif key and str(key).startswith("tmdb:"):
        upcoming_dialog(key)
    elif key:
        movie_dialog(key)
