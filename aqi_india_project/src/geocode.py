"""Look up lat/lon for every city once (OpenStreetMap Nominatim, 1 request/second) and cache in data/city_coords.csv.
Only "City, State, India" text is sent. Cities that cannot be found fall back to their state centroid (flag: approx=True)."""
import json
import time
import urllib.parse
import urllib.request
import pandas as pd
from src.build_dataset import COORDS, ROOT
from src.clean import CITY_INFO
from src.geo import ALL_REGIONS

UA = "student-aqi-project/1.0"


def lookup(city, state):
    name = city.split(" (")[0]
    q = urllib.parse.urlencode({"q": f"{name}, {state}, India", "format": "json", "limit": 1, "countrycodes": "in"})
    req = urllib.request.Request("https://nominatim.openstreetmap.org/search?" + q, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        res = json.load(r)
    return (float(res[0]["lat"]), float(res[0]["lon"])) if res else None


def main():
    cities = pd.read_csv(ROOT / "data/processed/cities.csv")
    have = pd.read_csv(COORDS) if COORDS.exists() else pd.DataFrame(columns=["City", "State", "Lat", "Lon", "approx"])
    have = have[have.approx.astype(str) != "True"]          # retry earlier failures (e.g. network drops)
    rows = have.to_dict("records"); done = set(have.City)
    for c, (s, la, lo) in CITY_INFO.items():
        if c not in done: rows.append(dict(City=c, State=s, Lat=la, Lon=lo, approx=False)); done.add(c)
    todo = cities[~cities.City.isin(done)]
    print(len(todo), "to look up", flush=True)
    for i, r in enumerate(todo.itertuples(), 1):
        try: pos = lookup(r.City, r.State)
        except Exception as e: print("fail", r.City, e, flush=True); pos = None
        approx = pos is None
        if approx: pos = ALL_REGIONS.get(r.State, (22.5, 80.0))
        rows.append(dict(City=r.City, State=r.State, Lat=pos[0], Lon=pos[1], approx=approx))
        if i % 25 == 0:
            pd.DataFrame(rows).to_csv(COORDS, index=False); print(i, flush=True)
        time.sleep(1.1)
    pd.DataFrame(rows).to_csv(COORDS, index=False)
    print("done", sum(x["approx"] for x in rows), "approximate")


if __name__ == "__main__":
    main()
