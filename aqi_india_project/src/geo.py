"""All 28 Indian states and 8 union territories with approximate centroids (lat, lon)."""
STATES = {
    "Andhra Pradesh": (15.9, 79.7), "Arunachal Pradesh": (28.2, 94.7), "Assam": (26.2, 92.9), "Bihar": (25.1, 85.3),
    "Chhattisgarh": (21.3, 81.9), "Goa": (15.3, 74.1), "Gujarat": (22.3, 71.2), "Haryana": (29.1, 76.1),
    "Himachal Pradesh": (31.9, 77.2), "Jharkhand": (23.6, 85.3), "Karnataka": (15.3, 75.7), "Kerala": (10.5, 76.3),
    "Madhya Pradesh": (23.5, 78.7), "Maharashtra": (19.7, 75.7), "Manipur": (24.7, 93.9), "Meghalaya": (25.5, 91.4),
    "Mizoram": (23.2, 92.8), "Nagaland": (26.2, 94.5), "Odisha": (20.5, 84.4), "Punjab": (31.1, 75.3),
    "Rajasthan": (26.9, 73.8), "Sikkim": (27.6, 88.5), "Tamil Nadu": (11.1, 78.7), "Telangana": (17.9, 79.0),
    "Tripura": (23.8, 91.7), "Uttar Pradesh": (26.8, 80.9), "Uttarakhand": (30.1, 79.3), "West Bengal": (23.0, 87.9),
}
UNION_TERRITORIES = {
    "Delhi": (28.6, 77.2), "Chandigarh": (30.7, 76.8), "Jammu and Kashmir": (33.8, 76.6), "Ladakh": (34.2, 77.6),
    "Puducherry": (11.9, 79.8), "Andaman and Nicobar Islands": (11.7, 92.7), "Lakshadweep": (10.6, 72.6),
    "Dadra and Nagar Haveli and Daman and Diu": (20.4, 72.9),
}
ALL_REGIONS = {**STATES, **UNION_TERRITORIES}
