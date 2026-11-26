"""Combine three real CPCB-derived sources into one daily city table covering 2015 -> today.

Priority per city-day (first one wins):
 1. Kaggle CPCB city_day (2015-01 .. 2020-04)       official daily AQI + 12 pollutants  [src/clean.py output]
 2. CPCB daily AQI bulletin (2023-10 .. today)       official daily city AQI (athulvis/AQI_scraper)
 3. CPCB hourly AQI, daily mean (2017 .. 2023-12)    derived: mean of hourly station AQI (Vonter/india-cpcb-aqi)
Source 3 only fills days the other two do not have. On ~18k overlapping city-days it correlates 0.97 with the bulletin.

Download the raw files into data/downloads/ first (see README).
"""
import io
import json
import re
import numpy as np
import pandas as pd
from src.clean import OUT as KAGGLE_CLEAN, ROOT, CITY_INFO, bucket_of, season_of

DL = ROOT / "data/downloads"
ALL = ROOT / "data/processed/aqi_daily_all.csv"
COORDS = ROOT / "data/city_coords.csv"
LOG = ROOT / "data/processed/build_log.json"

ALIASES = {  # spelling variants -> one canonical name
    "aurangabad": "Aurangabad (Maharashtra)", "byrnihat": "Byrnihat (Assam)",  # same stations, renamed in the bulletin
    "kalaburgi": "Kalaburagi", "aurangabad(maharashtra)": "Aurangabad (Maharashtra)", "asanol": "Asansol",
    "gandhinagar": "Gandhinagar", "greater_noida": "Greater Noida", "manglore": "Mangalore", "medikeri": "Madikeri",
    "pimpri chinchwad": "Pimpri-Chinchwad", "pimpri-chinchwad": "Pimpri-Chinchwad", "mira-bhayandar": "Mira-Bhayandar", "tiruppur": "Tirupur", "yamuna nagar": "Yamunanagar",
    "bangalore": "Bengaluru", "gurgaon": "Gurugram", "belgaum": "Belagavi", "navi mumbai": "Navi Mumbai",
    "vijayawada": "Vijayawada", "visakhapatnam": "Visakhapatnam", "trivandrum": "Thiruvananthapuram",
}
# states for bulletin cities that the hourly dataset (Vonter) does not list
STATE_FIX = {
    "Ambernath": "Maharashtra", "Anpara": "Uttar Pradesh", "Aurangabad (Bihar)": "Bihar",
    "Aurangabad (Maharashtra)": "Maharashtra", "Bahadurgarh": "Haryana", "Baraut": "Uttar Pradesh", "Beed": "Maharashtra",
    "Begusarai": "Bihar", "Belagavi": "Karnataka", "Bharatpur": "Rajasthan", "Bhavnagar": "Gujarat",
    "Bhilwara": "Rajasthan", "Buxar": "Bihar", "Byrnihat (Assam)": "Assam", "Byrnihat (Meghalaya)": "Meghalaya",
    "Chhapra": "Bihar", "Chittorgarh": "Rajasthan", "Deeg": "Rajasthan", "Dewas": "Madhya Pradesh",
    "Dombivli": "Maharashtra", "Durgapur": "West Bengal", "Eluru": "Andhra Pradesh", "Fatehpur Sikri": "Uttar Pradesh",
    "Gajraula": "Uttar Pradesh", "Gopalganj": "Bihar", "Greater Noida": "Uttar Pradesh", "Gummidipoondi": "Tamil Nadu",
    "Guntur": "Andhra Pradesh", "Haveri": "Karnataka", "Hingoli": "Maharashtra", "Jamui": "Bihar", "Jhalawar": "Rajasthan",
    "Jhansi": "Uttar Pradesh", "Jhunjhunu": "Rajasthan", "Kakinada": "Andhra Pradesh", "Kalaburagi": "Karnataka",
    "Karur": "Tamil Nadu", "Khairthal": "Rajasthan", "Khora": "Uttar Pradesh", "Kiul": "Bihar", "Kohima": "Nagaland",
    "Koppal": "Karnataka", "Kotputli": "Rajasthan", "Kurnool": "Andhra Pradesh", "Leh": "Ladakh",
    "Machilipatnam": "Andhra Pradesh", "Madhubani": "Bihar", "Madurai": "Tamil Nadu", "Malegaon": "Maharashtra",
    "Mathura": "Uttar Pradesh", "Mehsana": "Gujarat", "Modinagar": "Uttar Pradesh", "Nagapattinam": "Tamil Nadu",
    "Namakkal": "Tamil Nadu", "Nanded": "Maharashtra", "Navi Mumbai": "Maharashtra", "Nellore": "Andhra Pradesh",
    "Ongole": "Andhra Pradesh", "Palwal": "Haryana", "Pampore": "Jammu and Kashmir", "Panchgaon": "Haryana",
    "Paradeep": "Odisha", "Perundurai": "Tamil Nadu", "Pimpri-Chinchwad": "Maharashtra", "Pratapgarh": "Rajasthan",
    "Puducherry": "Puducherry", "Pudukottai": "Tamil Nadu", "Purnia": "Bihar", "Raebareli": "Uttar Pradesh",
    "Rajkot": "Gujarat", "Ramgarh": "Jharkhand", "Ranipet": "Tamil Nadu", "Ratlam": "Madhya Pradesh",
    "Rishikesh": "Uttarakhand", "Satara": "Maharashtra", "Sawai Madhopur": "Rajasthan", "Shamli": "Uttar Pradesh",
    "Sitamarhi": "Bihar", "Sri Vijaya Puram": "Andaman and Nicobar Islands", "Srikakulam": "Andhra Pradesh",
    "Thanjavur": "Tamil Nadu", "Tirumala": "Andhra Pradesh", "Tirunelveli": "Tamil Nadu", "Tonk": "Rajasthan",
    "Ulhasnagar": "Maharashtra", "Vadodara": "Gujarat", "Vasai": "Maharashtra", "Virudhunagar": "Tamil Nadu",
    "Yamunanagar": "Haryana", "Mira-Bhayandar": "Maharashtra",
}
VALID_POLL = {"PM10", "PM2.5", "O3", "CO", "SO2", "NO2", "NH3", "Pb"}


def canon_city(name: str) -> str:
    n = re.sub(r"\s+", " ", str(name).strip())
    key = n.lower()
    if key in ALIASES: return ALIASES[key]
    if key.replace(" (", "(") in ALIASES: return ALIASES[key.replace(" (", "(")]
    return " ".join(w[:1].upper() + w[1:] if w[:1] != "(" else w[:2].upper() + w[2:] for w in n.split(" "))


def clean_pollutant(s):
    s = re.sub(r"</?s>", "", str(s)).strip()
    return s if s in VALID_POLL else np.nan   # garbled multi-pollutant strings are left blank, not guessed


def load_bulletins() -> pd.DataFrame:
    parts = []
    for f in ("athulvis_old.csv", "athulvis_AQI.csv"):
        t = open(DL / f, encoding="utf-8", errors="replace").read()
        t = re.sub(r"^(City,Air Quality,Index Value,Prominent Pollutant,No\. of Monitoring Stations,Date)(?=[A-Za-z])",
                   r"\1\n", t)               # one scraped file has its header glued to the first row
        parts.append(pd.read_csv(io.StringIO(t)))
    b = pd.concat(parts, ignore_index=True)
    b["Date"] = pd.to_datetime(b["Date"].astype(str).str.strip(), format="mixed", errors="coerce")
    b["AQI"] = pd.to_numeric(b["Index Value"], errors="coerce")
    b["City"] = b["City"].map(canon_city)
    b["Dominant_Pollutant"] = b["Prominent Pollutant"].map(clean_pollutant)
    b["Stations"] = b["No. of Monitoring Stations"].astype(str)
    b = b.dropna(subset=["Date", "AQI"])
    b = b.groupby(["City", "Date"], as_index=False).agg(AQI=("AQI", "mean"), Dominant_Pollutant=("Dominant_Pollutant", "first"),
                                                        Stations=("Stations", "first"))
    return b


def load_hourly_daily() -> tuple[pd.DataFrame, pd.DataFrame]:
    v = pd.read_parquet(DL / "vonter_aqi.parquet")
    hrs = [c for c in v.columns if re.match(r"\d\d:00:00$", c)]
    v[hrs] = v[hrs].apply(pd.to_numeric, errors="coerce")
    v["AQI"] = v[hrs].mean(axis=1)
    v = v[v[hrs].notna().sum(axis=1) >= 18]            # need >= 18 of 24 hours
    v["Date"] = pd.to_datetime(v["Date"]); v["City"] = v["City"].map(canon_city)
    states = v[["City", "State"]].drop_duplicates("City").set_index("City")["State"]
    d = v.groupby(["City", "Date"], as_index=False)["AQI"].mean()
    return d, states


def main():
    kag = pd.read_csv(KAGGLE_CLEAN, parse_dates=["Date"])
    kag["City"] = kag["City"].map(canon_city)
    kag["Source"] = "CPCB daily (Kaggle)"
    bul = load_bulletins(); bul["Source"] = "CPCB daily bulletin"
    hr, vstate = load_hourly_daily(); hr["Source"] = "Derived: mean of CPCB hourly AQI"

    key = lambda d: d.City + "|" + d.Date.dt.strftime("%Y%m%d")
    taken = set(key(kag))
    bul = bul[~key(bul).isin(taken)]; taken |= set(key(bul))
    hr = hr[~key(hr).isin(taken)]
    new = pd.concat([bul, hr], ignore_index=True)
    df = pd.concat([kag, new], ignore_index=True)

    # state: hard-coded for Kaggle cities, Vonter for the rest, manual fixes last
    st = {c: v[0] for c, v in CITY_INFO.items()}
    st.update(vstate.to_dict()); st.update(STATE_FIX)
    st.update({c: v[0] for c, v in CITY_INFO.items()})
    df["State"] = df["City"].map(st).fillna("Unknown")
    unknown = sorted(df.loc[df.State == "Unknown", "City"].unique())

    df["AQI"] = df["AQI"].where(df["AQI"].between(0, 500)).round(1)
    df["AQI_Bucket"] = df["AQI"].map(bucket_of)
    df["Year"], df["Month"] = df.Date.dt.year, df.Date.dt.month
    df["Season"] = df.Month.map(season_of)

    if COORDS.exists():
        c = pd.read_csv(COORDS)
        df = df.drop(columns=["Lat", "Lon"], errors="ignore").merge(c[["City", "Lat", "Lon"]], on="City", how="left")
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    df.to_csv(ALL, index=False)
    df[["City", "State"]].drop_duplicates().sort_values("City").to_csv(ROOT / "data/processed/cities.csv", index=False)
    log = {"rows": len(df), "cities": int(df.City.nunique()), "states_or_uts": int(df.State.nunique()),
           "date_range": [str(df.Date.min().date()), str(df.Date.max().date())],
           "rows_by_source": df.Source.value_counts().to_dict(), "cities_without_state": unknown}
    LOG.write_text(json.dumps(log, indent=2)); print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
