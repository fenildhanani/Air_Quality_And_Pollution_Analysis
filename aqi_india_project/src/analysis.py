"""Modules 3-6 batch run: saves figures and tables to reports/."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from src.build_dataset import ALL
from src.clean import OUT, ROOT, POLLUTANTS
from src.forecast import evaluate

FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True)
poll = pd.read_csv(OUT, parse_dates=["Date"])                      # 2015-2020, has pollutant concentrations
df = pd.read_csv(ALL, parse_dates=["Date"], usecols=lambda c: not c.endswith("_filled"))   # 2015-today, AQI only
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close()


# Module 3: EDA
df[["AQI"]].join(poll[["PM2.5", "PM10"]], how="left").describe().round(2).to_csv(ROOT / "reports/summary_stats.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, (d, c) in zip(ax, [(df, "AQI"), (poll, "PM2.5"), (poll, "PM10")]): sns.histplot(d[c].dropna(), bins=50, ax=a).set_title(c)
save("01_distributions.png")
plt.figure(figsize=(10, 8)); sns.heatmap(poll[POLLUTANTS + ["AQI"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Pollutant correlation (22 cities, 2015-2020)"); save("02_correlation.png")
# Module 4: city and state comparison (latest full year vs all years)
rank = df.groupby(["City", "State"]).agg(Mean_AQI=("AQI", "mean"), Median_AQI=("AQI", "median"), Days=("AQI", "count")) \
    .round(1).reset_index().sort_values("Mean_AQI", ascending=False)
rank = rank[rank.Days >= 300]
rank.to_csv(ROOT / "reports/city_ranking.csv", index=False)
state = df.groupby("State").agg(Mean_AQI=("AQI", "mean"), Cities=("City", "nunique"), Days=("AQI", "count")).round(1) \
    .sort_values("Mean_AQI", ascending=False)
state.to_csv(ROOT / "reports/state_ranking.csv")
t = rank.head(25).iloc[::-1]
plt.figure(figsize=(9, 9)); sns.barplot(x=t.Mean_AQI, y=t.City, color="#c0392b"); plt.title("25 most polluted cities, mean AQI (>=300 days of data)")
save("03_city_ranking.png")
plt.figure(figsize=(9, 9)); sns.barplot(x=state.Mean_AQI, y=state.index, color="#2c7fb8"); plt.title("Mean AQI by state / UT")
save("04_state_ranking.png")
# Module 5: trends
yr = df[df.Year < 2026].groupby(["Year", "State"]).AQI.mean().unstack()
yr[[s for s in state[state.Days >= 1000].index if s in yr.columns][:6]].plot(marker="o", figsize=(10, 5), title="Yearly mean AQI, 6 most polluted states/UTs"); save("05_yearly_trend.png")
plt.figure(figsize=(10, 5)); sns.lineplot(data=df, x="Month", y="AQI", estimator="mean", errorbar=None); plt.title("Mean AQI by month (all cities)")
save("06_monthly.png")
top = rank.head(20).City
pv = df[df.City.isin(top)].groupby(["City", "Season"]).AQI.mean().unstack()[["Winter", "Summer", "Monsoon", "Post-monsoon"]].loc[top]
plt.figure(figsize=(8, 9)); sns.heatmap(pv, annot=True, fmt=".0f", cmap="YlOrRd"); plt.title("Mean AQI by season, 20 most polluted cities")
save("07_season_heatmap.png")
# Module 6: forecasting for the 40 cities with the most records
rows = []
for c in df.groupby("City").AQI.count().nlargest(40).index:
    r = evaluate(df[df.City == c])
    if r: rows.append(r[0].assign(City=c))
res = pd.concat(rows); res.to_csv(ROOT / "reports/forecast_metrics.csv", index=False)
print(res.groupby("Model")[["MAE", "RMSE", "R2"]].mean().round(3))
print(state.head(10)); print(rank.head(10))
