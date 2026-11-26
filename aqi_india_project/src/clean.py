"""Module 2 - Data preparation. Raw file is never modified; a cleaned copy is written."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/city_day.csv"
OUT = ROOT / "data/processed/city_day_clean.csv"
LOG = ROOT / "data/processed/cleaning_log.json"

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
# City -> (state, lat, lon)
CITY_INFO = {
    "Ahmedabad": ("Gujarat", 23.03, 72.58), "Aizawl": ("Mizoram", 23.73, 92.72),
    "Amaravati": ("Andhra Pradesh", 16.51, 80.52), "Amritsar": ("Punjab", 31.63, 74.87),
    "Bengaluru": ("Karnataka", 12.97, 77.59), "Bhopal": ("Madhya Pradesh", 23.26, 77.41),
    "Brajrajnagar": ("Odisha", 21.82, 83.92), "Chandigarh": ("Chandigarh", 30.73, 76.78),
    "Chennai": ("Tamil Nadu", 13.08, 80.27), "Coimbatore": ("Tamil Nadu", 11.02, 76.96),
    "Delhi": ("Delhi", 28.61, 77.21), "Ernakulam": ("Kerala", 9.98, 76.28),
    "Gurugram": ("Haryana", 28.46, 77.03), "Guwahati": ("Assam", 26.14, 91.74),
    "Hyderabad": ("Telangana", 17.39, 78.49), "Jaipur": ("Rajasthan", 26.91, 75.79),
    "Jorapokhar": ("Jharkhand", 23.71, 86.41), "Kochi": ("Kerala", 9.93, 76.27),
    "Kolkata": ("West Bengal", 22.57, 88.36), "Lucknow": ("Uttar Pradesh", 26.85, 80.95),
    "Mumbai": ("Maharashtra", 19.08, 72.88), "Patna": ("Bihar", 25.59, 85.14),
    "Shillong": ("Meghalaya", 25.58, 91.89), "Talcher": ("Odisha", 20.95, 85.22),
    "Thiruvananthapuram": ("Kerala", 8.52, 76.94), "Visakhapatnam": ("Andhra Pradesh", 17.69, 83.22),
}


def season_of(month: int) -> str:
    return ("Winter" if month in (12, 1, 2) else "Summer" if month in (3, 4, 5)
            else "Monsoon" if month in (6, 7, 8, 9) else "Post-monsoon")


def bucket_of(aqi: float) -> str | float:
    """CPCB National AQI categories."""
    if pd.isna(aqi): return np.nan
    for hi, name in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"), (300, "Poor"), (400, "Very Poor")]:
        if aqi <= hi: return name
    return "Severe"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"rows_raw": len(df)}
    df = df.copy()
    df["City"] = df["City"].astype(str).str.strip().str.title()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
    log["bad_dates_dropped"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])
    n = len(df); df = df.drop_duplicates(subset=["City", "Date"], keep="first")
    log["duplicates_dropped"] = n - len(df)
    # wrong values: negative readings are impossible; AQI must be within 0-500
    neg = 0
    for c in POLLUTANTS:
        m = df[c] < 0; neg += int(m.sum()); df.loc[m, c] = np.nan
    log["negative_pollutant_values_set_nan"] = neg
    bad = (df["AQI"] < 0) | (df["AQI"] > 500)
    log["aqi_out_of_range_set_nan"] = int(bad.sum()); df.loc[bad, "AQI"] = np.nan
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    # flag then fill short pollutant gaps (<=7 days) per city; AQI itself is never imputed
    log["missing_before"] = {c: int(df[c].isna().sum()) for c in POLLUTANTS + ["AQI"]}
    for c in POLLUTANTS:
        df[c + "_filled"] = df[c].isna()
        df[c] = df.groupby("City")[c].transform(lambda s: s.interpolate(limit=7, limit_area="inside"))
        df[c + "_filled"] &= df[c].notna()
    log["missing_after"] = {c: int(df[c].isna().sum()) for c in POLLUTANTS + ["AQI"]}
    df["AQI_Bucket"] = df["AQI"].map(bucket_of)
    df["Year"], df["Month"] = df["Date"].dt.year, df["Date"].dt.month
    df["Season"] = df["Month"].map(season_of)
    info = df["City"].map(CITY_INFO)
    df["State"] = info.map(lambda t: t[0] if isinstance(t, tuple) else "Unknown")
    df["Lat"] = info.map(lambda t: t[1] if isinstance(t, tuple) else np.nan)
    df["Lon"] = info.map(lambda t: t[2] if isinstance(t, tuple) else np.nan)
    log.update(rows_clean=len(df), cities=int(df.City.nunique()),
               date_range=[str(df.Date.min().date()), str(df.Date.max().date())])
    return df, log


def main():
    df, log = clean(pd.read_csv(RAW))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False); LOG.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
