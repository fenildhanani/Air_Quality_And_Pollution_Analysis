"""EDA + cleaning for E-Vehicle Dataset Ujjain 2022.
Usage: python ujjain_ev_eda.py "E-Vehicle Dataset Ujjain 2022_0.csv"
"""
import sys
from io import StringIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW = """S. No.,Vehicle Type,Vehicle Count
1,E-Riksha,8069
2,Motor Cycle,6
3,Scooter,441
4,Moped,29
5,Motor Car,5
NA,Total,1290
"""

# ---------- 1. Load ----------
path = sys.argv[1] if len(sys.argv) > 1 else None
df = pd.read_csv(path) if path else pd.read_csv(StringIO(RAW))
print("=== RAW DATA ===")
print(df, "\n")

# ---------- 2. Structure ----------
print("=== SHAPE / DTYPES ===")
print(df.shape)
print(df.dtypes, "\n")
print("=== MISSING VALUES ===")
print(df.isna().sum(), "\n")
print("=== DUPLICATES ===", df.duplicated().sum(), "\n")

# ---------- 3. Data quality issues (the 'unclean' part) ----------
print("=== DATA QUALITY ISSUES ===")
issues = []

# 3a. 'NA' string read as NaN in S. No. -> column becomes float
if df["S. No."].isna().any():
    issues.append("S. No. has missing value (NA) on the 'Total' row; column dtype is float.")

# 3b. Summary row mixed with observations
is_total = df["Vehicle Type"].str.strip().str.lower().eq("total")
if is_total.any():
    issues.append("A 'Total' summary row is mixed in with the category rows.")

# 3c. Reported total vs. actual sum
body = df[~is_total]
reported_total = df.loc[is_total, "Vehicle Count"].sum()
actual_total = body["Vehicle Count"].sum()
if reported_total != actual_total:
    issues.append(f"Reported Total ({reported_total}) != sum of categories ({actual_total}). "
                  f"E-Riksha alone ({body['Vehicle Count'].max()}) exceeds the reported total.")

# 3d. Whitespace / inconsistent naming
if (df["Vehicle Type"] != df["Vehicle Type"].str.strip()).any():
    issues.append("Leading/trailing whitespace in Vehicle Type.")
issues.append("Inconsistent naming: 'E-Riksha' (should be 'E-Rickshaw'), 'Motor Cycle' (Motorcycle).")

# 3e. Outliers (IQR) in body
q1, q3 = body["Vehicle Count"].quantile([.25, .75])
iqr = q3 - q1
out = body[(body["Vehicle Count"] > q3 + 1.5 * iqr) | (body["Vehicle Count"] < q1 - 1.5 * iqr)]
if not out.empty:
    issues.append(f"Outlier(s) by IQR rule: {out['Vehicle Type'].tolist()}")

# 3f. Implausible values
if (body["Vehicle Count"] < 10).any():
    issues.append("Very small counts (<10) for Motor Cycle / Motor Car — possible entry errors "
                  "or truncated digits (e.g. 8069 vs 1290 total hints a typo).")

for i, s in enumerate(issues, 1):
    print(f"{i}. {s}")
print()

# ---------- 4. Cleaning ----------
clean = body.copy()
clean["Vehicle Type"] = (clean["Vehicle Type"].str.strip()
                         .replace({"E-Riksha": "E-Rickshaw", "Motor Cycle": "Motorcycle"}))
clean["S. No."] = clean["S. No."].astype(int)
clean["Vehicle Count"] = pd.to_numeric(clean["Vehicle Count"], errors="coerce").astype(int)
clean = clean.rename(columns={"S. No.": "s_no", "Vehicle Type": "vehicle_type",
                              "Vehicle Count": "vehicle_count"}).reset_index(drop=True)
clean["share_pct"] = (clean["vehicle_count"] / clean["vehicle_count"].sum() * 100).round(2)
clean["is_outlier"] = clean["vehicle_type"].isin(out["Vehicle Type"].replace({"E-Riksha": "E-Rickshaw"}))
print("=== CLEANED DATA ===")
print(clean, "\n")
clean.to_csv("ujjain_ev_clean.csv", index=False)

# ---------- 5. EDA ----------
print("=== DESCRIPTIVE STATS ===")
print(clean["vehicle_count"].describe(), "\n")
print(f"Skewness: {clean['vehicle_count'].skew():.2f}")
print(f"Top category: {clean.loc[clean.vehicle_count.idxmax(), 'vehicle_type']} "
      f"({clean.share_pct.max()}%)")
print(f"Corrected total: {clean['vehicle_count'].sum()} (file said {reported_total})\n")

# ---------- 6. Visuals ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
s = clean.sort_values("vehicle_count", ascending=False)

ax[0, 0].bar(s.vehicle_type, s.vehicle_count, color="#1f77b4")
ax[0, 0].set_title("Vehicle count by type")
ax[0, 0].tick_params(axis="x", rotation=30)

ax[0, 1].bar(s.vehicle_type, s.vehicle_count, color="#ff7f0e")
ax[0, 1].set_yscale("log")
ax[0, 1].set_title("Vehicle count (log scale)")
ax[0, 1].tick_params(axis="x", rotation=30)

ax[1, 0].pie(s.vehicle_count, labels=s.vehicle_type, autopct="%1.1f%%", startangle=90)
ax[1, 0].set_title("Share of E-vehicles")

ax[1, 1].boxplot(clean.vehicle_count, vert=False)
ax[1, 1].set_title("Boxplot (outlier check)")

plt.tight_layout()
plt.savefig("ujjain_ev_eda.png", dpi=150)
plt.show()
