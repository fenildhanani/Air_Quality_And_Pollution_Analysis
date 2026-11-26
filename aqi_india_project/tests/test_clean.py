import numpy as np
import pandas as pd
from src.clean import clean, season_of, bucket_of


def raw():
    r = {"City": [" delhi", "Delhi", "Delhi", "Delhi"],
         "Date": ["2020-01-01", "2020-01-01", "2020-01-02", "bad"],
         "AQI": [100, 100, 900, 50], "AQI_Bucket": [None] * 4}
    for c in ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]:
        r[c] = [10, 10, -5, 1]
    return pd.DataFrame(r)


def test_dedupe_badrows_ranges():
    df, log = clean(raw())
    assert log["duplicates_dropped"] == 1 and log["bad_dates_dropped"] == 1
    assert (df["PM2.5"].dropna() >= 0).all()
    assert df["AQI"].isna().sum() == 1  # 900 is out of range
    assert df.City.unique().tolist() == ["Delhi"]


def test_helpers():
    assert season_of(7) == "Monsoon" and season_of(1) == "Winter"
    assert bucket_of(45) == "Good" and bucket_of(450) == "Severe" and pd.isna(bucket_of(np.nan))


def test_long_holes_are_not_invented():
    from src.forecast import daily_series
    d1 = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=50), "AQI": 100.0})
    d2 = pd.DataFrame({"Date": pd.date_range("2021-01-01", periods=40), "AQI": 200.0})
    s = daily_series(pd.concat([d1.drop(index=10), d2]))
    assert s["2020-01-11"] == 100 and s["2020-03-01":"2020-12-31"].isna().all()
    assert pd.isna(s["2020-02-20"])


def test_pollutant_parsing():
    from src.build_dataset import clean_pollutant, canon_city
    assert clean_pollutant("PM<s>2.5</s>") == "PM2.5" and pd.isna(clean_pollutant("PM, PM102.5"))
    assert canon_city("Greater noida") == "Greater Noida" and canon_city("Kalaburgi") == "Kalaburagi"
