"""
Build online_orders_messy.csv: an invented order export with the problems real exports
have, plus three patterns hidden in it for JARVIS to find:
  1. late deliveries get returned far more often,
  2. Footwear is returned more than anything else,
  3. returns jump in the last month.

    python data/samples/build_samples.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 6000
days = pd.date_range("2025-01-01", "2026-11-30")
date = pd.Series(rng.choice(days, N)).sort_values(ignore_index=True)
cat = rng.choice(["Tops", "Dresses", "Footwear", "Accessories", "Denim"], N, p=[.3, .22, .18, .16, .14])
city = rng.choice(["Mumbai", "Delhi", "Pune", "Bengaluru", "Hyderabad", "Jaipur"], N, p=[.25, .22, .15, .18, .12, .08])
seg = rng.choice(["New", "Returning", "VIP"], N, p=[.45, .43, .12])
channel = rng.choice(["Website", "App", "Marketplace"], N, p=[.38, .37, .25])
pay = rng.choice(["UPI", "Card", "Cash on delivery", "-"], N, p=[.46, .27, .23, .04])
price = np.round(rng.lognormal(7.1, .45, N) * pd.Series(cat).map({"Tops": .7, "Dresses": 1.2, "Footwear": 1.5, "Accessories": .5, "Denim": 1.1}).to_numpy() / 10) * 10 - 1
qty = rng.choice([1, 2, 3, 4], N, p=[.68, .22, .07, .03])
disc = rng.choice([0, 5, 10, 15, 20, 30, 40], N, p=[.34, .12, .18, .12, .12, .08, .04])
delivery = np.clip(rng.gamma(4, 1.1, N) + (city == "Jaipur") * 2.2, 1, 21).round().astype(int)
logit = -2.75 + (delivery >= 7) * 1.5 + (cat == "Footwear") * .95 + (pay == "Cash on delivery") * .45 + (date >= "2026-11-01") * 1.05
returned = rng.random(N) < 1 / (1 + np.exp(-logit))
rating = np.where(rng.random(N) < .28, np.nan, np.clip(np.round(4.5 - returned * .5 - (delivery >= 7) * .5 + rng.normal(0, .9, N)), 1, 5))

df = pd.DataFrame({
    "Order ID": [f"ORD-{100000 + i}" for i in range(N)], "Order Date": date.dt.strftime("%d/%m/%Y"), "City": city, "Customer Segment": seg,
    "Category": cat, "Sales Channel": channel, "Unit Price": [f"₹{p:,.0f}" for p in price], "Quantity": qty, "Discount %": disc,
    "Order Value": np.round(price * qty * (1 - disc / 100), 2), "Delivery Days": delivery, "Payment Mode": pay, "Customer Rating": rating,
    "Country": "India", "Returned": np.where(returned, "Yes", "No")})


def spoil(col, share, change):
    rows = rng.random(N) < share
    df.loc[rows, col] = df.loc[rows, col].map(change)


spoil("City", .05, lambda v: v + " ")
spoil("City", .04, str.upper)
spoil("Category", .05, str.lower)
spoil("Sales Channel", .03, lambda v: None)
df.loc[rng.choice(N, 6, replace=False), "Order Value"] *= 100   # typing errors
df = pd.concat([df, df.sample(48, random_state=1)]).sample(frac=1, random_state=2)
df.to_csv(Path(__file__).with_name("online_orders_messy.csv"), index=False)
print(len(df), "rows,", f"{returned.mean():.1%} returned")
