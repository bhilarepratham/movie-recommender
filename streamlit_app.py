"""
🎬 CineMatch - Movie & TV Recommender (v3)

Run:  streamlit run streamlit_app.py
Needs improvements.py in the same folder.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import improvements as im

st.set_page_config(page_title="🎬 CineMatch", page_icon="🎬", layout="wide")
im.inject_css()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the catalogue...")
def load_data():
    movies = im.prepare_catalog(pd.read_csv("data/imdb_movies.csv"))
    try:
        interactions = pd.read_csv("data/user_interactions.csv")
    except Exception:
        interactions = pd.DataFrame({"user_id": []})
    indian_langs = ["Hindi", "Tamil", "Telugu", "Kannada", "Malayalam", "Bengali", "Marathi", "Punjabi", "Gujarati"]
    indian = movies[movies["language"].isin(indian_langs)]
    return movies, interactions, indian


catalog, interactions_df, indian_df = load_data()
index = im.build_index(catalog, len(catalog))
im.set_context(catalog, index)

MOODS = [
    ("😊 Happy", ["Comedy", "Animation"]), ("😢 Sad", ["Drama"]),
    ("🎢 Thrilled", ["Action", "Thriller"]), ("🤔 Thoughtful", ["Mystery", "Drama"]),
    ("💪 Motivated", ["Biography", "Sport"]), ("😌 Relaxed", ["Romance"]),
    ("🤩 Excited", ["Adventure", "Fantasy"]), ("🌟 Inspired", ["Documentary"]),
]

# --------------------------------------------------------------------------
# Header + sidebar (the "My List" box is filled at the END of the script so counts are never stale)
# --------------------------------------------------------------------------
st.markdown(
    f"<div class='header'><h1>🎬 CineMatch</h1>"
    f"<p>Recommendations that learn from your list • {im.fmt_compact(len(catalog))} titles • Movies & Series</p></div>",
    unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 📌 Navigation")
    page = st.radio("Navigation", ["🏠 Home", "🎬 Movies", "📺 TV Series", "📅 Upcoming", "🇮🇳 Indian", "❤️ My List", "📊 Analytics"],
                    label_visibility="collapsed", key="nav")
    st.divider()
    c1, c2 = st.columns(2)
    c1.markdown(f"<div class='stat-card'><div class='stat-value'>{im.fmt_compact(len(catalog))}</div><div class='stat-label'>Titles</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='stat-card'><div class='stat-value'>{catalog['language'].nunique()}</div><div class='stat-label'>Languages</div></div>", unsafe_allow_html=True)
    st.divider()
    list_slot = st.container()
    missing = im.missing_secrets()
    if missing:
        st.warning("Posters, trailers and streaming info are unavailable right now.")

hidden = im.hidden_keys()


# --------------------------------------------------------------------------
# Reusable browse block (search + filters + sort + grid + pagination)
# --------------------------------------------------------------------------
def _reset_filters(scope, ymin, ymax):
    st.session_state.update({f"q_{scope}": "", f"g_{scope}": "All", f"l_{scope}": "All",
                             f"s_{scope}": list(im.SORT_OPTIONS)[0], f"r_{scope}": 0.0, f"v_{scope}": 0,
                             f"y_{scope}": (ymin, ymax)})


def browse(source, scope, kind, *, show_language=True, allow_everything=False):
    """Search + filters + sort + grid. Defaults hide NOTHING: every filter starts wide open."""
    show_all = False
    if allow_everything:
        show_all = st.radio("Show", ["Movies", "Everything (movies, series, shorts, specials...)"],
                            horizontal=True, key=f"show_{scope}") != "Movies"
    section = source if (kind == "all" or show_all) else source[im.type_mask(source, kind)]
    genres, langs = im.filter_options(source, scope)

    query = st.text_input("Search", placeholder="Search by title, e.g. Inception, Parasite, Dangal",
                          key=f"q_{scope}", label_visibility="collapsed")
    a, b, c = st.columns([2, 2, 2])
    genre = a.selectbox("Genre", ["All"] + genres, key=f"g_{scope}")
    lang = b.selectbox("Language", ["All"] + langs, key=f"l_{scope}") if show_language else "All"
    sort = c.selectbox("Sort by", list(im.SORT_OPTIONS), key=f"s_{scope}")
    d, e, f = st.columns([1, 2, 2])
    min_rating = d.number_input("Min ⭐", 0.0, 10.0, 0.0, 0.5, key=f"r_{scope}",
                                help="0 also shows titles that have no rating yet")
    min_votes = e.select_slider("Min votes", [0, 100, 500, 1000, 5000, 20000, 100000], value=0, key=f"v_{scope}",
                                help="0 shows new releases that haven't collected votes yet")
    ymin, ymax = int(np.nanmin(source["startYear"])), int(np.nanmax(source["startYear"]))
    years = f.slider("Year range", ymin, ymax, (ymin, ymax), key=f"y_{scope}")
    year_arg = None if years == (ymin, ymax) else years      # untouched slider must not drop titles with no year

    im.reset_page_on_change(scope, (query, genre, lang, sort, min_rating, min_votes, years, show_all))
    res = im.filter_catalog(section, query, genre, lang, year_arg, min_rating, min_votes, "all", hidden)
    res = im.sort_catalog(res, sort, query)

    hidden_n = len(section) - len(res)
    r1, r2 = st.columns([5, 1])
    r1.caption(f"{len(section):,} titles in this section · showing {len(res):,}"
               + (f" · your filters hide {hidden_n:,}" if hidden_n else ""))
    r2.button("↺ Reset", key=f"reset_{scope}", on_click=_reset_filters, args=(scope, ymin, ymax),
              use_container_width=True, help="Clear every filter and search")
    if res.empty:
        st.info("Nothing matches. Press Reset to clear the filters.")
        return
    im.title_grid(im.paginate(res, scope), scope)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def paged_grid(prefix, fetch, sig=()):
    """Grid + Prev/Next for any `fetch(page) -> (items, total_pages)`; resets to page 1 when `sig` changes."""
    if st.session_state.get(f"{prefix}_sig") != tuple(sig):
        st.session_state[f"{prefix}_sig"], st.session_state[f"{prefix}_pg"] = tuple(sig), 1
    pg = st.session_state.get(f"{prefix}_pg", 1)
    with st.spinner("Loading..."):
        items, total = fetch(pg)
    if not items:
        st.info("Nothing found for these filters. Try widening them.")
        return
    im.upcoming_grid(items, prefix)
    x, y, z = st.columns([1, 2, 1])
    if x.button("◀ Prev", disabled=pg <= 1, key=f"{prefix}_prev", use_container_width=True):
        st.session_state[f"{prefix}_pg"] = pg - 1
        st.rerun()
    y.markdown(f"<div style='text-align:center;padding-top:.4rem'>Page {pg} of {total:,}</div>", unsafe_allow_html=True)
    if z.button("Next ▶", disabled=pg >= total, key=f"{prefix}_next", use_container_width=True):
        st.session_state[f"{prefix}_pg"] = pg + 1
        st.rerun()


if page == "🏠 Home":
    foryou = im.recommend_for_you(catalog, index, n=8, salt=str(st.session_state.get("fy_salt", 0)))
    if not foryou.empty:
        h1, h2 = st.columns([5, 1])
        h1.markdown("## ✨ Picked for you")
        if h2.button("🔀 Refresh", key="fy_refresh", use_container_width=True):
            st.session_state["fy_salt"] = st.session_state.get("fy_salt", 0) + 1
            st.rerun()
        st.caption("Based on what you watched and saved.")
        for i in range(0, len(foryou), 4):
            for c, (_, r) in zip(st.columns(4), foryou.iloc[i:i + 4].iterrows()):
                with c:
                    im.title_card(r, "foryou", hide_button=True)
        st.divider()

    st.markdown("## 🎯 What's your mood today?")
    for start in range(0, len(MOODS), 4):               # one row at a time so phones stack them in order
        for c, (label, genres) in zip(st.columns(4), MOODS[start:start + 4]):
            if c.button(label, use_container_width=True, key=f"mood_{label}"):
                st.session_state["mood"] = (label, genres)
                st.session_state["mood_salt"] = 0

    mood = st.session_state.get("mood")
    if mood:
        label, genres = mood
        m1, m2, m3 = st.columns([4, 1, 1])
        m1.markdown(f"### {label} picks")
        if m2.button("🔀 Shuffle", key="mood_shuffle", use_container_width=True):
            st.session_state["mood_salt"] += 1
        if m3.button("✖ Clear", key="mood_clear", use_container_width=True):
            st.session_state.pop("mood")
            st.rerun()
        pattern = "|".join(genres)
        pool = catalog[catalog["genres"].str.contains(pattern, regex=True) & (catalog["numVotes"] >= 2000)]
        pool = pool[~pool["_key"].isin(list(hidden))].nlargest(300, "wr")
        picks = pool.sample(min(12, len(pool)), random_state=st.session_state.get("mood_salt", 0)).sort_values("wr", ascending=False)
        im.title_grid(picks, "mood")
        st.caption("Drawn from the 300 best-rated well-known titles for this mood. Hit Shuffle for a fresh set.")

    st.divider()
    h1, h2 = st.columns([5, 1])
    h1.markdown("## 📅 Coming soon")
    h2.button("See all", key="up_all", use_container_width=True,
              on_click=lambda: st.session_state.update(nav="📅 Upcoming"))
    soon, _ = im.upcoming_cached("", "popularity.desc", "All", "", 1)
    if soon:
        im.upcoming_grid(soon[:4], "home")
    else:
        st.caption("Upcoming releases are unavailable right now.")

    st.divider()
    st.markdown("## 🔥 Trending today")
    trending = im.tmdb_get_list("/trending/all/day")
    if trending:
        for c, item in zip(st.columns(5), trending[:5]):
            with c:
                im.poster_or_placeholder(item.get("poster_path"), size="w342")
                score = item.get("vote_average") or 0
                st.markdown(f"**{im.esc(item.get('title') or item.get('name') or '?')}**")
                st.caption(f"⭐ {score:.1f}" if score else "Not yet rated")
    else:
        st.caption("Trending titles are unavailable right now.")

    st.divider()
    st.markdown("## 🎬 Search movie collections")
    q = st.text_input("Franchise or collection", placeholder="e.g. Marvel, Star Wars, Fast and Furious", key="coll_q")
    if q:
        with st.spinner("Searching collections..."):
            cols_found = im.tmdb_get_list("/search/collection", {"query": q, "include_adult": "false"})
        if not cols_found:
            st.info("No collections found. Try another name.")
        for coll in cols_found[:5]:
            with st.expander(coll.get("name", "Collection")):
                info = im.tmdb_get_obj(f"/collection/{coll['id']}")
                st.write(info.get("overview") or "")
                parts = info.get("parts", [])
                for c, p in zip(st.columns(4), parts[:8]):
                    with c:
                        im.poster_or_placeholder(p.get("poster_path"), size="w185")
                        st.caption(f"{p.get('title', '?')} ({(p.get('release_date') or '-')[:4]})")

elif page == "🎬 Movies":
    st.markdown("## 🎬 Movies")
    browse(catalog, "movies", "movie", allow_everything=True)

elif page == "📺 TV Series":
    import datetime as _dt
    T = _dt.date.today()
    iso = lambda d: d.isoformat()
    st.markdown("## 📺 TV Series")
    st.caption("Web series, dramas, anime, reality and more, from every language.")
    c1, c2 = st.columns(2)
    slang = c1.selectbox("Language", list(im.TV_LANGS), key="tv_lang")
    sgenre = c2.selectbox("Genre", ["All"] + list(im.TV_GENRE_IDS), key="tv_genre")
    SL = im.TV_LANGS[slang]

    def tvd(sort, fa_from=None, fa_to=None, air_from=None, air_to=None, votes=0, pg=1):
        return im.discover_tv_cached(sort, sgenre, SL, fa_from, fa_to, air_from, air_to, votes, pg)

    def tpaged(prefix, fetch, sig=()):
        paged_grid(prefix, fetch, (prefix, slang, sgenre) + tuple(sig))

    airing, _ = tvd("popularity.desc", air_from=iso(T - _dt.timedelta(days=7)), air_to=iso(T))
    if airing:
        st.markdown("### ⭐ Spotlight")
        im.spotlight(airing[0], "tvsp")

    tt = st.tabs(["🔥 Airing now", "🆕 New series", "📅 Coming soon", "⭐ Top rated", "🏆 All-time popular", "🎭 By genre", "🔎 Browse & search", "📚 Library"])
    with tt[0]:
        st.markdown("#### Popular shows with episodes this week")
        tpaged("tv_air", lambda pg: tvd("popularity.desc", air_from=iso(T - _dt.timedelta(days=7)), air_to=iso(T), pg=pg))
    with tt[1]:
        st.markdown("#### Premiered in the last 6 months")
        tpaged("tv_new", lambda pg: tvd("popularity.desc", fa_from=iso(T - _dt.timedelta(days=180)), fa_to=iso(T), pg=pg))
    with tt[2]:
        st.markdown("#### Premiering soon")
        tpaged("tv_up", lambda pg: tvd("first_air_date.asc", fa_from=iso(T + _dt.timedelta(days=1)), fa_to=iso(T + _dt.timedelta(days=730)), pg=pg))
    with tt[3]:
        st.markdown("#### Highest rated (at least 300 votes)")
        tpaged("tv_top", lambda pg: tvd("vote_average.desc", fa_to=iso(T), votes=300, pg=pg))
    with tt[4]:
        st.markdown("#### Most popular of all time")
        tpaged("tv_pop", lambda pg: tvd("popularity.desc", fa_to=iso(T), votes=200, pg=pg))
    with tt[5]:
        st.caption("A quick look at each genre. Pick a language at the top to narrow it down.")
        for gname in ["Drama", "Comedy", "Crime", "Action & Adventure", "Sci-Fi & Fantasy", "Mystery", "Animation", "Reality", "Documentary"]:
            res, _ = im.discover_tv_cached("popularity.desc", gname, SL, None, iso(T), None, None, 100, 1)
            if res:
                st.markdown(f"#### {gname}")
                im.upcoming_grid(res[:4], f"tv_g_{gname[:4]}")
    with tt[6]:
        q = st.text_input("Search series by title", placeholder="e.g. Breaking Bad, Sacred Games, Squid Game", key="tv_q")
        if q.strip():
            tpaged("tv_s", lambda pg: im.search_tv_cached(q.strip(), pg), sig=(q.strip(),))
        else:
            f1, f2 = st.columns(2)
            ssort = f1.selectbox("Sort by", ["Most popular", "Top rated", "Newest first", "Oldest first"], key="tv_sort")
            syears = f2.slider("First aired", 1950, T.year, (1950, T.year), key="tv_years")
            sk = {"Most popular": "popularity.desc", "Top rated": "vote_average.desc",
                  "Newest first": "first_air_date.desc", "Oldest first": "first_air_date.asc"}[ssort]
            f_from = None if syears[0] == 1950 else f"{syears[0]}-01-01"
            f_to = iso(T) if syears[1] == T.year else f"{syears[1]}-12-31"
            tpaged("tv_all", lambda pg: tvd(sk, fa_from=f_from, fa_to=f_to, votes=200 if ssort == "Top rated" else 0, pg=pg), sig=(ssort, syears))
    with tt[7]:
        browse(catalog, "tvlib", "tv")

elif page == "📅 Upcoming":
    st.markdown("## 📅 New & upcoming movies")
    st.caption("Updates itself: titles move from Upcoming to Just released on their release date, and new announcements appear automatically.")
    view = st.radio("View", ["📅 Coming soon", "🆕 Just released (last 45 days)"], horizontal=True, label_visibility="collapsed", key="up_view")
    f1, f2, f3, f4 = st.columns(4)
    region = f1.selectbox("Release region", list(im.UP_REGIONS), key="up_region")
    genre = f2.selectbox("Genre", ["All"] + list(im.GENRE_IDS), key="up_genre")
    lang = f3.selectbox("Language", list(im.UP_LANGS), key="up_lang")
    soon_view = view.startswith("📅")
    order = f4.selectbox("Order", ["Most anticipated", "Soonest first"] if soon_view else ["Most popular"], key=f"up_order_{soon_view}")
    sig = (view, region, genre, lang, order)
    if st.session_state.get("up_sig") != sig:
        st.session_state["up_sig"], st.session_state["up_page"] = sig, 1
    page_no = st.session_state.get("up_page", 1)
    with st.spinner("Loading releases..."):
        if soon_view:
            items, total = im.upcoming_cached(im.UP_REGIONS[region], "popularity.desc" if order.startswith("Most") else "primary_release_date.asc",
                                              genre, im.UP_LANGS[lang], page_no)
        else:
            items, total = im.released_cached(im.UP_REGIONS[region], genre, im.UP_LANGS[lang], page_no)
    if not items:
        st.info("Nothing found. Try another region, genre or language.")
    else:
        im.upcoming_grid(items, "upc")
        p1, p2, p3 = st.columns([1, 2, 1])
        if p1.button("◀ Prev", disabled=page_no <= 1, key="up_prev", use_container_width=True):
            st.session_state["up_page"] = page_no - 1
            st.rerun()
        p2.markdown(f"<div style='text-align:center;padding-top:.4rem'>Page {page_no} of {total}</div>", unsafe_allow_html=True)
        if p3.button("Next ▶", disabled=page_no >= total, key="up_next", use_container_width=True):
            st.session_state["up_page"] = page_no + 1
            st.rerun()

elif page == "🇮🇳 Indian":
    import datetime as _dt
    TODAY = _dt.date.today()
    st.markdown("## 🇮🇳 Indian Cinema")
    st.caption("Bollywood, Tollywood, Kollywood, Mollywood and every regional industry in one place.")
    c1, c2 = st.columns(2)
    ilang = c1.selectbox("Language", list(im.INDIAN_LANGS), key="in_lang")
    igenre = c2.selectbox("Genre", ["All"] + list(im.GENRE_IDS), key="in_genre")
    LANG, ORIGIN = im.INDIAN_LANGS[ilang], ("IN" if not im.INDIAN_LANGS[ilang] else "")
    iso = lambda d: d.isoformat()

    def disc(sort, d_from=None, d_to=None, votes=0, page=1):
        return im.discover_cached(sort, igenre, LANG, "", d_from, d_to, ORIGIN, votes, page)

    def paged(prefix, fetch, sig=()):
        paged_grid(prefix, fetch, (prefix, ilang, igenre) + tuple(sig))

    hot, _ = disc("popularity.desc", iso(TODAY - _dt.timedelta(days=120)), iso(TODAY))
    if hot:
        st.markdown("### ⭐ Spotlight")
        im.spotlight(hot[0], "ind")

    tabs = st.tabs(["🔥 Trending", "🆕 New releases", "📅 Coming soon", "⭐ Top rated", "🏆 All-time popular", "🎭 By language", "🔎 Browse & search"])
    with tabs[0]:
        st.markdown("#### Trending in the last 4 months")
        paged("in_tr", lambda pg: disc("popularity.desc", iso(TODAY - _dt.timedelta(days=120)), iso(TODAY), 0, pg))
    with tabs[1]:
        st.markdown("#### Released in the last 90 days")
        paged("in_new", lambda pg: disc("primary_release_date.desc", iso(TODAY - _dt.timedelta(days=90)), iso(TODAY), 0, pg))
    with tabs[2]:
        st.markdown("#### Coming soon")
        paged("in_up", lambda pg: disc("primary_release_date.asc", iso(TODAY + _dt.timedelta(days=1)), iso(TODAY + _dt.timedelta(days=730)), 0, pg))
    with tabs[3]:
        st.markdown("#### Highest rated (with at least 200 votes)")
        paged("in_top", lambda pg: disc("vote_average.desc", None, iso(TODAY), 200, pg))
    with tabs[4]:
        st.markdown("#### Most popular of all time")
        paged("in_pop", lambda pg: disc("popularity.desc", None, iso(TODAY), 100, pg))
    with tabs[5]:
        st.caption("A quick look at each industry. Pick a language at the top to explore one in depth.")
        for name, code in list(im.INDIAN_LANGS.items())[1:9]:
            res, _ = im.discover_cached("popularity.desc", igenre, code, "", iso(TODAY - _dt.timedelta(days=730)), iso(TODAY), "", 0, 1)
            if res:
                st.markdown(f"#### {name}")
                im.upcoming_grid(res[:4], f"in_l_{code}")
    with tabs[6]:
        q = st.text_input("Search Indian movies by title", placeholder="e.g. Dangal, RRR, Drishyam, Premam", key="in_q")
        if q.strip():
            paged("in_s", lambda pg: im.search_indian_cached(q.strip(), pg), sig=(q.strip(),))
        else:
            this_year = TODAY.year
            f1, f2 = st.columns(2)
            isort = f1.selectbox("Sort by", ["Most popular", "Top rated", "Newest first", "Oldest first"], key="in_sort")
            iyears = f2.slider("Release year", 1930, this_year, (1930, this_year), key="in_years")
            sort_key = {"Most popular": "popularity.desc", "Top rated": "vote_average.desc",
                        "Newest first": "primary_release_date.desc", "Oldest first": "primary_release_date.asc"}[isort]
            d_from = None if iyears[0] == 1930 else f"{iyears[0]}-01-01"
            d_to = iso(TODAY) if iyears[1] == this_year else f"{iyears[1]}-12-31"
            paged("in_all", lambda pg: disc(sort_key, d_from, d_to, 100 if isort == "Top rated" else 0, pg), sig=(isort, iyears))

elif page == "❤️ My List":
    L = im._lists()
    st.markdown("## ❤️ My List")
    tabs = st.tabs([f"📋 To watch ({len(L['watchlist'])})", f"✅ Watched ({len(L['watched'])})", f"🙈 Hidden ({len(L['hidden'])})"])
    for tab, name in zip(tabs[:2], ["watchlist", "watched"]):
        with tab:
            items = list(L[name].values())
            if not items:
                st.info("Empty. Open any title and use the buttons to add it.")
                continue
            df = pd.DataFrame(items)
            for col_ in ("wr", "startYear", "averageRating", "numVotes", "primaryTitle", "genres", "release_date", "_upcoming"):
                if col_ not in df.columns:
                    df[col_] = np.nan
            df["_upcoming"] = df["_upcoming"].astype(object)
            sort_by = st.selectbox("Sort", ["Best overall (weighted)", "Newest first", "Title A-Z"], key=f"mls_{name}")
            col, asc = im.SORT_OPTIONS[sort_by]
            df = df.sort_values(col, ascending=asc)
            im.title_grid(df, f"ml_{name}")
            if st.button("🗑 Clear this list", key=f"clr_{name}"):
                L[name].clear()
                st.rerun()
    with tabs[2]:
        if not L["hidden"]:
            st.info("Titles you mark 'Not interested' show up here.")
        for k, title in list(L["hidden"].items()):
            a, b = st.columns([5, 1])
            a.write(title)
            if b.button("Unhide", key=f"unh_{k}"):
                L["hidden"].pop(k)
                st.rerun()

    if L["watched"] or L["watchlist"]:
        st.divider()
        st.markdown("### ✨ Recommended from your history")
        recs = im.recommend_for_you(catalog, index, n=8, salt=str(st.session_state.get("fy_salt2", 0)))
        if st.button("🔀 Different picks", key="fy2"):
            st.session_state["fy_salt2"] = st.session_state.get("fy_salt2", 0) + 1
            st.rerun()
        for i in range(0, len(recs), 4):
            for c, (_, r) in zip(st.columns(4), recs.iloc[i:i + 4].iterrows()):
                with c:
                    im.title_card(r, "mlrec", hide_button=True)

    st.divider()
    with st.expander("💾 Save or restore your lists"):
        st.caption("Lists live in this browser session. Download them to keep them, upload to restore.")
        st.download_button("Download my lists (JSON)", im.export_lists_json(), "cinematch_lists.json", "application/json")
        up = st.file_uploader("Restore from a file", type="json", key="restore")
        if up is not None and st.button("Restore now"):
            if im.import_lists_json(up.read().decode("utf-8")):
                st.rerun()
            else:
                st.error("That file isn't a CineMatch list export.")

elif page == "📊 Analytics":
    st.markdown("## 📊 Analytics")
    _ok, _msg = im.omdb_health()
    _tm_ok = bool(im.tmdb_get_list("/trending/all/day"))
    with st.expander("🛠 App health" + ("" if (_ok and _tm_ok) else "  ⚠️ needs attention"), expanded=not (_ok and _tm_ok)):
        st.markdown(f"**IMDb ratings for new titles:** {'✅ working' if _ok else '⚠️ not working'}" + ("" if _ok else f" ({im.esc(_msg)})"))
        if not _ok:
            st.caption("Titles in the library still show their IMDb rating. New releases and series fall back to the audience score "
                       "until the ratings key is fixed in the app settings.")
        st.markdown(f"**Posters, trailers and listings:** {'✅ working' if _tm_ok else '⚠️ not responding'}")
    min_v = st.select_slider("Only count titles with at least this many votes", [0, 100, 1000, 10000], value=100)
    data = catalog[catalog["numVotes"] >= min_v]
    layout = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e8e8e8")
    a, b = st.columns(2)
    with a:
        st.markdown("### Rating distribution")
        fig = px.histogram(data[data["averageRating"] > 0], x="averageRating", nbins=40, color_discrete_sequence=["#FF6B6B"])
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown("### Top languages")
        lc = data["language"].value_counts().head(10).rename_axis("Language").reset_index(name="Titles")
        fig = px.bar(lc, x="Titles", y="Language", orientation="h", color_discrete_sequence=["#4ECDC4"])
        fig.update_layout(**layout, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Genres")
    gc = data["genres"].str.split(",").explode().str.strip()
    gc = gc[gc != ""].value_counts().head(15).rename_axis("Genre").reset_index(name="Titles")
    fig = px.bar(gc, x="Genre", y="Titles", color="Titles", color_continuous_scale="Viridis")
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Average rating by year")
    yr = data[data["startYear"] >= 1980].groupby("startYear")["averageRating"].mean().reset_index()
    fig = px.line(yr, x="startYear", y="averageRating", color_discrete_sequence=["#FFE66D"])
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Top 10 by weighted rating")
    top = catalog[catalog["numVotes"] >= 10000].nlargest(10, "wr")[["primaryTitle", "startYear", "averageRating", "numVotes", "language"]]
    st.dataframe(top.rename(columns={"primaryTitle": "Title", "startYear": "Year", "averageRating": "Rating",
                                     "numVotes": "Votes", "language": "Language"}), hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------
# End of script: sidebar counts first (so they're current), then any pop-up
# --------------------------------------------------------------------------
im.render_sidebar_lists(list_slot)
im.show_pending_dialogs()
