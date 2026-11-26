"""Module 7 - Streamlit dashboard.  Run: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.build_dataset import ALL
from src.clean import POLLUTANTS
from src.forecast import MIN_DAYS, evaluate, make_frame, next_day
from src.geo import ALL_REGIONS, STATES

st.set_page_config("India Air Quality Observatory", page_icon="🌫️", layout="wide", initial_sidebar_state="expanded")

BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
COLORS = {"Good": "#00b050", "Satisfactory": "#92d050", "Moderate": "#ffd500", "Poor": "#ff9900",
          "Very Poor": "#ff3b30", "Severe": "#a00000"}
SCALE = [[0, "#00b050"], [0.17, "#92d050"], [0.33, "#ffd500"], [0.5, "#ff9900"], [0.75, "#ff3b30"], [1, "#a00000"]]
PLURAL = {"State": "states", "City": "cities"}
SEASONS = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SRC_SHORT = {"CPCB daily (Kaggle)": "Official daily (2015–20)", "CPCB daily bulletin": "Official bulletin (2023–now)",
             "Derived: mean of CPCB hourly AQI": "Derived from hourly (2017–23)"}

st.markdown("""<style>
.block-container{padding-top:3.6rem;max-width:1600px}
.hero{background:linear-gradient(120deg,#16233f,#2a1f3d 60%,#4a1f2a);border-radius:18px;padding:26px 32px;margin-bottom:18px;
 border:1px solid #2b3a5c}
.hero h1{margin:0;font-size:2.3rem}.hero p{margin:.3rem 0 0;color:#aab6cf;font-size:1.02rem}
.card{background:#131c2e;border:1px solid #243252;border-radius:16px;padding:16px 20px;height:100%}
.card .l{color:#8d9bb8;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em}
.card .v{font-size:2.1rem;font-weight:700;line-height:1.15}.card .s{color:#8d9bb8;font-size:.85rem}
.card .s.up{color:#ff6b5e}.card .s.down{color:#4cd37b}
.stTabs [data-baseweb=tab]{font-size:1.05rem;padding:10px 18px}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading 11 years of air-quality records…")
def load(version):          # version = file timestamp, so a rebuilt dataset is picked up
    d = pd.read_csv(ALL, parse_dates=["Date"], usecols=lambda c: not c.endswith("_filled"))
    return d


@st.cache_data(show_spinner=False)
def forecastable(version):
    """Cities with enough usable days to train and test a model."""
    return sorted(c for c, g in load(version).groupby("City") if len(make_frame(g)) >= MIN_DAYS)


def city_map(points):
    """Vector map zoomed to the selected cities. Drawn without tile servers or WebGL so it always renders.
    National borders are left out on purpose; state names give the orientation."""
    few = len(points) <= 45
    fig = px.scatter_geo(points, lat="Lat", lon="Lon", size="AQI", color="AQI", hover_name="City",
                         text="City" if few else None, size_max=24 if few else 15,
                         hover_data={"State": True, "AQI": ":.0f", "Days": True, "Lat": False, "Lon": False},
                         color_continuous_scale=SCALE, range_color=(50, 350))
    fig.update_traces(textposition="top center", textfont=dict(color="#ffffff", size=12))
    lat0, lat1, lon0, lon1 = points.Lat.min(), points.Lat.max(), points.Lon.min(), points.Lon.max()
    mid_lat, mid_lon = (lat0 + lat1) / 2, (lon0 + lon1) / 2
    half = max((lat1 - lat0) / 2, (lon1 - lon0) / 4, 2.2) + .8
    lat_range = [mid_lat - half, mid_lat + half]
    lon_range = [mid_lon - half * 2, mid_lon + half * 2]
    names = [n for n, (la, lo) in ALL_REGIONS.items()
             if lat_range[0] < la < lat_range[1] and lon_range[0] < lo < lon_range[1]]
    fig.add_trace(go.Scattergeo(lat=[ALL_REGIONS[n][0] for n in names], lon=[ALL_REGIONS[n][1] for n in names],
                                text=names, mode="text", textfont=dict(color="#7385a8", size=11),
                                hoverinfo="skip", showlegend=False))
    fig.data = (fig.data[-1],) + fig.data[:-1]          # state names underneath the city bubbles
    fig.update_geos(projection_type="mercator", lataxis_range=lat_range, lonaxis_range=lon_range, resolution=50,
                    showland=True, landcolor="#1b2742", showocean=True, oceancolor="#0a101d", showcountries=False,
                    showcoastlines=True, coastlinecolor="#4a5d85", showframe=False, bgcolor="rgba(0,0,0,0)")
    return fig


@st.cache_data
def run_forecast(city, version):
    c = load(version).query("City == @city")
    return evaluate(c), next_day(c)


def style(fig, h=520):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(size=14), legend=dict(orientation="h", y=-0.15))
    return fig


def bucket(v):
    for hi, n in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"), (300, "Poor"), (400, "Very Poor")]:
        if v <= hi: return n
    return "Severe"


def card(col, label, value, sub="", cls=""):
    col.markdown(f'<div class="card"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s {cls}">{sub}</div></div>', unsafe_allow_html=True)


def timeseries(f, by, freq, top):
    """Mean AQI per group and period; missing periods stay empty so lines break at data gaps instead of bridging them."""
    keep = f.groupby(by, observed=True).AQI.mean().nlargest(top).index
    g = f[f[by].isin(keep)].groupby([by, pd.Grouper(key="Date", freq=freq)], observed=True).AQI.mean().unstack(0)
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq=freq))
    g.index.name = "Date"
    return g.reset_index().melt("Date", var_name=by, value_name="AQI")


VERSION = ALL.stat().st_mtime
df = load(VERSION)
has_data = set(df.State.unique())
all_states = sorted(ALL_REGIONS)
d0, d1 = df.Date.min().date(), df.Date.max().date()

# ---------------- sidebar ----------------
sb = st.sidebar
sb.title("🔎 Filters")
sb.caption(f"{len(has_data & set(STATES))} of 28 states + {len(has_data - set(STATES))} union territories have data")
sel_states = sb.multiselect("State / UT  (empty = all)", all_states,
                            format_func=lambda s: s if s in has_data else f"{s}  (no data)")
states_in = [s for s in (sel_states or sorted(has_data)) if s in has_data]
city_pool = sorted(df[df.State.isin(states_in)].City.unique())
# keep the cities that are still valid when the state selection changes
st.session_state["cities"] = [c for c in st.session_state.get("cities", []) if c in city_pool]
sel_cities = sb.multiselect(f"City  (empty = all {len(city_pool)})", city_pool, key="cities")
rng = sb.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
season = sb.multiselect("Season", SEASONS, default=SEASONS)
srcs = sb.multiselect("Data source", list(SRC_SHORT), default=list(SRC_SHORT), format_func=SRC_SHORT.get,
                      help="Untick 'Derived' to use only official CPCB daily values (leaves a gap in 2020-23).")
mode_by = sb.radio("Compare by", ["Auto", "State", "City"], horizontal=True,
                   help="Auto compares cities when you pick cities or a single state, otherwise states.")
by = mode_by if mode_by != "Auto" else ("City" if sel_cities or len(states_in) == 1 else "State")
topn = sb.slider("Show top N in charts", 5, 40, 15)
if len(rng) != 2:
    st.info("Pick both a start and an end date."); st.stop()

nat = df[df.Date.between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1])) & df.Season.isin(season) & df.Source.isin(srcs)]
f = nat[nat.State.isin(states_in) & (nat.City.isin(sel_cities) if sel_cities else True)]

st.markdown(f'<div class="hero"><h1>🌫️ India Air Quality Observatory</h1><p>CPCB daily AQI · '
            f'{df.City.nunique()} cities · {len(has_data)} states/UTs · {d0:%b %Y} – {d1:%d %b %Y} · '
            f'{len(df):,} city-day records. Describes measurements only; forecasts are estimates.</p></div>',
            unsafe_allow_html=True)

missing = [x for x in sel_states if x not in has_data]
if missing:
    st.warning(f"No monitoring stations in the datasets for: {', '.join(missing)}.")
if sel_states and not states_in:
    st.stop()
if f.AQI.notna().sum() == 0:
    own = df[df.State.isin(states_in) & (df.City.isin(sel_cities) if sel_cities else True)].dropna(subset=["AQI"])
    st.warning(f"No readings for these filters. This selection has data from {own.Date.min():%d %b %Y} to "
               f"{own.Date.max():%d %b %Y}. Widen the date range, season or data-source filters."
               if len(own) else "No readings for this selection.")
    st.stop()
shown = f.dropna(subset=["AQI"])
what = ", ".join(sel_cities) if sel_cities else ", ".join(sel_states) if sel_states else "All India"
st.markdown(f"**Showing:** {what[:160]} · {shown.City.nunique()} {'city' if shown.City.nunique() == 1 else 'cities'} · {len(shown):,} daily readings · "
            f"{shown.Date.min():%d %b %Y} to {shown.Date.max():%d %b %Y}")
silent = sorted(set(sel_cities) - set(shown.City))
if silent:
    st.warning(f"No readings in the chosen dates for: {', '.join(silent)}.")

# ---------------- KPIs ----------------
mean_a, nat_a = f.AQI.mean(), nat.AQI.mean()
poor = (f.AQI.dropna() > 200).mean() * 100
gb = f.groupby(by, observed=True).AQI.mean().dropna()
mon = f.groupby("Month").AQI.mean()
k = st.columns(5)
delta = mean_a - nat_a
card(k[0], "Mean AQI (selection)", f"{mean_a:.0f}", f"{bucket(mean_a)} · {delta:+.0f} vs all-India", "up" if delta > 0 else "down")
card(k[1], "Days Poor or worse", f"{poor:.0f}%", "AQI above 200")
if len(gb) > 1:
    card(k[2], f"Most polluted {by.lower()}", gb.idxmax(), f"AQI {gb.max():.0f}")
    card(k[3], f"Cleanest {by.lower()}", gb.idxmin(), f"AQI {gb.min():.0f}")
else:
    last_day = shown.Date.max()
    latest = shown[shown.Date == last_day].AQI.mean()
    yearly = shown.groupby("Year").AQI.mean()
    card(k[2], f"Latest AQI ({last_day:%d %b %Y})", f"{latest:.0f}", bucket(latest))
    card(k[3], "Worst year", int(yearly.idxmax()), f"AQI {yearly.max():.0f} avg")
card(k[4], "Worst month", MONTHS[int(mon.idxmax()) - 1], f"AQI {mon.max():.0f} avg")
st.write("")

t = st.tabs(["🗺️ Overview", "⚖️ Compare", "📈 Trends", "🧪 Pollutants", "🔮 Forecast", "📋 Coverage & Data"])

# ---------------- overview ----------------
with t[0]:
    mode = st.radio("Map shows", ["Average over selected dates", "Latest 7 days"], horizontal=True)
    base = f if mode.startswith("Average") else f[f.Date > f.Date.max() - pd.Timedelta(days=7)]
    cg = (base.groupby(["City", "State", "Lat", "Lon"], observed=True)
          .agg(AQI=("AQI", "mean"), Days=("AQI", "count")).reset_index().dropna(subset=["AQI", "Lat"]))
    cg["AQI"] = cg.AQI.round(0)
    if cg.empty:
        st.info("No readings to map for this period.")
    else:
        st.plotly_chart(style(city_map(cg), 720), width="stretch")
    a, b = st.columns(2)
    if len(gb) > 1:
        sg = gb.sort_values(ascending=False).head(topn).sort_values().reset_index()
        title, xcol, ycol = f"Most polluted {PLURAL[by]} (top {len(sg)})", "AQI", by
        height = max(460, 30 * len(sg) + 120)
    else:
        sg = shown.groupby("Year").AQI.mean().reset_index()
        sg["Year"] = sg.Year.astype(str)
        title, xcol, ycol, height = f"{gb.index[0]}: mean AQI by year", "Year", "AQI", 520
    sg["Category"] = sg.AQI.map(bucket)
    a.plotly_chart(style(px.bar(sg, x=xcol, y=ycol, color="Category", color_discrete_map=COLORS, text_auto=".0f",
                                title=title, category_orders={"Category": BUCKETS, "Year": sorted(sg.get("Year", []))}),
                         height), width="stretch")
    bk = f.dropna(subset=["AQI_Bucket"]).groupby("AQI_Bucket", observed=True).size().reindex(BUCKETS).fillna(0).reset_index(name="Days")
    b.plotly_chart(style(px.pie(bk, names="AQI_Bucket", values="Days", hole=.55, color="AQI_Bucket",
                                color_discrete_map=COLORS, title="Share of city-days by AQI category"), 520), width="stretch")

# ---------------- compare ----------------
with t[1]:
    st.subheader(f"Side-by-side: {PLURAL[by]}")
    metrics = ["AQI", "PM2.5", "PM10", "NO2", "SO2", "O3", "CO"]
    tbl = f.groupby(by, observed=True)[metrics].mean().round(1).dropna(subset=["AQI"]).sort_values("AQI", ascending=False)
    tbl["% days Poor+"] = f.dropna(subset=["AQI"]).groupby(by, observed=True).AQI.apply(lambda s: (s > 200).mean() * 100).round(0)
    tbl["Days of data"] = f.groupby(by, observed=True).AQI.count()
    st.caption("Pollutant columns exist only for the 22 cities in the 2015–2020 dataset; blank means not measured/available.")
    st.dataframe(tbl.style.background_gradient(cmap="YlOrRd", subset=["AQI"]), width="stretch", height=420)
    pick = st.multiselect(f"Pick up to 6 {PLURAL[by]} to compare in detail", list(tbl.index),
                          default=list(tbl.index[:3]), max_selections=6)
    if pick:
        cmp = tbl.loc[pick]
        ref = pick[0]
        if len(pick) >= 2:
            diff = (cmp[["AQI", "% days Poor+"]].astype(float) - cmp.loc[ref, ["AQI", "% days Poor+"]].astype(float)).round(1)
            st.markdown(f"**Difference vs {ref}** (positive = more polluted than {ref})")
            st.dataframe(diff.style.background_gradient(cmap="RdYlGn_r", axis=None), width="stretch")
        else:
            st.info("Add a second one to see the difference table.")
        c1, c2 = st.columns(2)
        sc = f[f[by].isin(pick)].dropna(subset=["AQI_Bucket"]).groupby([by, "AQI_Bucket"], observed=True).size().reset_index(name="n")
        sc["pct"] = sc.n / sc.groupby(by, observed=True).n.transform("sum") * 100
        c1.plotly_chart(style(px.bar(sc, x="pct", y=by, color="AQI_Bucket", color_discrete_map=COLORS, orientation="h",
                                     category_orders={"AQI_Bucket": BUCKETS}, title="Share of days in each AQI category (%)"), 520),
                        width="stretch")
        mm = f[f[by].isin(pick)].groupby([by, "Month"], observed=True).AQI.mean().reset_index()
        mm["Month"] = mm.Month.map(lambda i: MONTHS[i - 1])
        c2.plotly_chart(style(px.line(mm, x="Month", y="AQI", color=by, markers=True, title="Seasonal pattern: mean AQI by month",
                                      category_orders={"Month": MONTHS}), 520), width="stretch")
        yr = f[f[by].isin(pick)].groupby([by, "Year"], observed=True).AQI.mean().reset_index()
        st.plotly_chart(style(px.bar(yr, x="Year", y="AQI", color=by, barmode="group", title="Yearly mean AQI"), 460),
                        width="stretch")
    else:
        st.info("Pick at least one to see its charts.")

# ---------------- trends ----------------
with t[2]:
    res = st.radio("Resolution", ["Weekly", "Monthly", "Yearly"], index=1, horizontal=True)
    freq = {"Weekly": "W", "Monthly": "MS", "Yearly": "YS"}[res]
    x = timeseries(f, by, freq, topn if topn <= 12 else 12)
    ln = px.line(x, x="Date", y="AQI", color=by, markers=res != "Weekly", title=(f"{res} mean AQI — {x[by].nunique()} most polluted {PLURAL[by]}" if x[by].nunique() > 1
                          else f"{res} mean AQI — {x[by].iloc[0]}"))
    for lo, hi, col in [(200, 300, "#ff9900"), (300, 400, "#ff3b30")]:
        ln.add_hrect(y0=lo, y1=hi, fillcolor=col, opacity=.07, line_width=0)
    st.plotly_chart(style(ln, 580), width="stretch")
    st.caption("Lines break where a city has no data. The number of reporting cities grows over time (see Coverage tab), "
               "so yearly means across all cities are not strictly like-for-like.")
    a, b = st.columns(2)
    hm = f.groupby([by, "Season"], observed=True).AQI.mean().unstack().reindex(columns=SEASONS)
    hm = hm.loc[hm.mean(axis=1).sort_values(ascending=False).index].head(topn)
    a.plotly_chart(style(px.imshow(hm, text_auto=".0f", color_continuous_scale=SCALE, aspect="auto", range_color=(50, 350),
                                   title=f"Mean AQI by {by.lower()} and season"), max(460, 34 * len(hm) + 120)), width="stretch")
    yy = f.groupby(["Year", "AQI_Bucket"], observed=True).size().reset_index(name="Days")
    b.plotly_chart(style(px.bar(yy, x="Year", y="Days", color="AQI_Bucket", color_discrete_map=COLORS,
                                category_orders={"AQI_Bucket": BUCKETS}, barmode="relative", title="City-days per AQI category"), 520),
                   width="stretch")

# ---------------- pollutants ----------------
with t[3]:
    st.subheader("Dominant pollutant (official bulletin, Oct 2023 → today)")
    dp = f.dropna(subset=["Dominant_Pollutant"])
    if dp.empty:
        st.info("No bulletin data in the current selection.")
    else:
        a, b = st.columns([2, 3])
        tot = dp.groupby("Dominant_Pollutant", observed=True).size().reset_index(name="Days")
        a.plotly_chart(style(px.pie(tot, names="Dominant_Pollutant", values="Days", hole=.5,
                                    title="Which pollutant drives the AQI most often"), 520), width="stretch")
        keep = dp.groupby(by, observed=True).AQI.mean().nlargest(topn).index
        sh = dp[dp[by].isin(keep)].groupby([by, "Dominant_Pollutant"], observed=True).size().reset_index(name="n")
        sh["pct"] = sh.n / sh.groupby(by, observed=True).n.transform("sum") * 100
        b.plotly_chart(style(px.bar(sh, x="pct", y=by, color="Dominant_Pollutant", orientation="h",
                                    title=f"Dominant pollutant share (%), {len(keep)} most polluted {PLURAL[by]}"),
                             max(520, 30 * len(keep) + 120)), width="stretch")
        mo = dp.groupby([pd.Grouper(key="Date", freq="MS"), "Dominant_Pollutant"], observed=True).size().reset_index(name="n")
        st.plotly_chart(style(px.area(mo, x="Date", y="n", color="Dominant_Pollutant", groupnorm="percent",
                                      title="Monthly share of dominant pollutant (%)"), 420), width="stretch")
        st.caption("Days where the PDF bulletin listed several pollutants in garbled text are left out rather than guessed.")
    st.subheader("Detailed concentrations (22 cities, 2015 – Apr 2020)")
    det = f.dropna(subset=["PM2.5"])
    if det.empty:
        st.info("The selected cities/dates have no measured PM2.5/PM10 concentration data. "
                "Concentrations are only available for the 2015-2020 file; pick 2015–2020 and cities such as Delhi or Patna.")
    else:
        poll = st.selectbox("Pollutant", POLLUTANTS, index=0)
        a, b = st.columns(2)
        pg = det.groupby(by, observed=True)[poll].mean().dropna().sort_values().tail(topn).reset_index()
        a.plotly_chart(style(px.bar(pg, x=poll, y=by, color=poll, color_continuous_scale="YlOrRd",
                                    title=f"Mean {poll} by {by.lower()}"), max(450, 30 * len(pg) + 120)), width="stretch")
        b.plotly_chart(style(px.imshow(det[POLLUTANTS + ["AQI"]].dropna(axis=1, how="all").corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                                       zmin=-1, zmax=1, title="Correlation of pollutants with AQI"), 620), width="stretch")

# ---------------- forecast ----------------
with t[4]:
    every = forecastable(VERSION)
    chosen = sel_cities or (sorted(shown.City.unique()) if sel_states else [])
    cities = [c for c in chosen if c in every]
    if chosen and not cities:
        st.warning("None of the selected cities has a long enough continuous record to forecast. "
                   "Choose another city below.")
    cities = cities or every
    city = st.selectbox(f"City to forecast ({len(cities)} available, follows your sidebar selection)", cities,
                        index=cities.index("Delhi") if "Delhi" in cities else 0)
    (r, nd) = run_forecast(city, VERSION)
    newest = df[df.City == city].dropna(subset=["AQI"]).Date.max()
    if nd and nd[0] < newest:
        st.info(f"{city} has readings up to {newest:%d %b %Y}, but the model needs 7 consecutive days. "
                f"The estimate below is based on the last complete week, ending {nd[0]:%d %b %Y}.")
    if nd:
        dte, last, pred = nd
        c = st.columns(3)
        card(c[0], f"AQI on {dte:%d %b %Y}", f"{last:.0f}", bucket(last))
        card(c[1], "Estimated next day (Linear Regression)", f"{pred:.0f}", f"{bucket(pred)} · {pred - last:+.0f} vs latest")
        card(c[2], "Typical model error", f"±{r[0].set_index('Model').loc['Linear Regression', 'MAE']:.0f}" if r else "n/a",
             "mean absolute error on unseen days")
        st.write("")
    if r is None:
        st.warning("Not enough continuous AQI records in this city to evaluate a forecast.")
    else:
        met, pred_df, ntr, nte = r
        st.write(f"Next-day AQI · trained on the first **{ntr}** days "
                 f"tested on the latest **{nte}** unseen days.")
        st.dataframe(met.style.highlight_min(subset=["MAE", "RMSE"], color="#1f6f43")
                     .highlight_max(subset=["R2"], color="#1f6f43"), hide_index=True, width="stretch")
        st.plotly_chart(style(px.line(pred_df[["Actual", "Linear Regression", "Random Forest"]],
                                      title=f"{city}: actual vs predicted (test period)"), 520), width="stretch")
        st.caption("A model is only useful if it beats the persistence baseline (tomorrow = today). Estimates, not guarantees.")

# ---------------- coverage & data ----------------
with t[5]:
    cov = pd.DataFrame({"State / UT": all_states})
    cov["Type"] = cov["State / UT"].map(lambda s: "State" if s in STATES else "Union Territory")
    cov["Cities"] = cov["State / UT"].map(df.groupby("State", observed=True).City.nunique()).fillna(0).astype(int)
    cov["Records"] = cov["State / UT"].map(df.groupby("State", observed=True).size()).fillna(0).astype(int)
    cov["Status"] = cov.Cities.map(lambda n: "✅ Has data" if n else "❌ No stations in the datasets")
    ns, nu = (cov.Cities.gt(0) & cov.Type.eq("State")).sum(), (cov.Cities.gt(0) & cov.Type.eq("Union Territory")).sum()
    st.markdown(f"**{ns} of 28 states** and **{nu} of 8 union territories** have readings ({df.City.nunique()} cities). "
                "Missing regions have no CPCB stations in the sources used; they are shown as missing, never guessed.")
    c1, c2 = st.columns([2, 3])
    c1.dataframe(cov.sort_values(["Cities"], ascending=False), hide_index=True, width="stretch", height=560)
    yc = df.groupby(["Year", "Source"], observed=True).City.nunique().reset_index(name="Cities")
    yc["Source"] = yc.Source.map(SRC_SHORT)
    c2.plotly_chart(style(px.bar(yc, x="Year", y="Cities", color="Source", barmode="group",
                                 title="Cities reporting per year, by data source"), 560), width="stretch")
    st.info("**About the sources.** 2015–Apr 2020: CPCB daily city data (Kaggle). Oct 2023 → today: CPCB daily AQI bulletin "
            "(scraped daily). In between (and for extra cities from 2017) AQI is *derived* as the daily mean of CPCB hourly "
            "station AQI — on 18k overlapping city-days it matches the official bulletin with correlation 0.97 and an average "
            "difference of +1.7 AQI. Untick 'Derived' in the sidebar to see official values only.")
    st.subheader("Filtered data (first 5,000 rows)")
    st.dataframe(f.drop(columns=["Lat", "Lon"]).head(5000), width="stretch")
    if st.button("Prepare CSV of the full filtered selection"):
        st.download_button("⬇️ Download CSV", f.to_csv(index=False), "aqi_filtered.csv")
