#!/usr/bin/env python3
"""
Synthetic e-commerce data generator for the AI Profit & Risk Analyzer (Profit Copilot).

Generates three INDEPENDENT Indian (INR) online stores, each simulated from its own
random seed, catalog, vendors, customers and date range, then exported in a different
file layout so the ingestion/mapping layer is exercised:

  tenant_A_full     "UrbanCart"  multi-category, 5 clean normalized CSVs (all capabilities)
  tenant_B_partial  "StyleKart"  fashion + beauty, ONE messy denormalized sales export
  tenant_C_minimal  "HomeNest"   home + kitchen, ONE minimal POS-style file (date,item,units,price)

Every tenant also gets a `_truth/` folder holding the generator's hidden parameters
(base demand, elasticities, vendor reliability, customer segment, censored returns).
`_truth/` must NEVER be loaded into the app or used as model features; it exists only to
check whether models recover the true signal.

Usage:
    python generate_synthetic_data.py --out data/synthetic_data
    python generate_synthetic_data.py --out ./tmp --tenants A --scale 0.2   # quick test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------
# India-specific reference data
# ----------------------------------------------------------------------------------------
ZONES = ["North", "West", "South", "East", "Northeast"]
ZONE_P = [0.28, 0.27, 0.27, 0.12, 0.06]
ZONE_STATES = {
    "North": ["Delhi", "Uttar Pradesh", "Haryana", "Punjab", "Rajasthan", "Uttarakhand"],
    "West": ["Maharashtra", "Gujarat", "Goa", "Madhya Pradesh"],
    "South": ["Karnataka", "Tamil Nadu", "Telangana", "Kerala", "Andhra Pradesh"],
    "East": ["West Bengal", "Odisha", "Bihar", "Jharkhand"],
    "Northeast": ["Assam", "Meghalaya", "Manipur", "Tripura"],
}
ZONE_HUB_CITY = {"North": "Delhi NCR", "West": "Mumbai", "South": "Bengaluru",
                 "East": "Kolkata", "Northeast": "Guwahati"}
# standard surface transit days, vendor warehouse zone (row) -> customer zone (col)
ROUTE_DAYS = np.array([
    [2, 3, 4, 3, 4],
    [3, 2, 3, 4, 5],
    [4, 3, 2, 3, 5],
    [3, 4, 3, 2, 3],
    [4, 5, 5, 3, 2],
])
TIER_P = [0.45, 0.35, 0.20]                    # city tier 1/2/3
TIER_EXTRA_DAYS = np.array([0, 0, 1])          # last-mile extra days by tier
MONSOON_DELAY_P = np.array([0.04, 0.08, 0.05, 0.10, 0.18])  # by customer zone, Jul-Sep
LASTMILE_SLIP_P = np.array([0.015, 0.02, 0.015, 0.05, 0.12])  # by customer zone, any month

# Festival / sale dates. Diwali and Holi are real dates; marketplace sale windows are
# approximations of the usual timing (Republic Day, Independence Day, Big festive sale).
DIWALI = {2024: "2024-11-01", 2025: "2025-10-21", 2026: "2026-11-08"}
HOLI = {2024: "2024-03-25", 2025: "2025-03-14", 2026: "2026-03-04"}
NAVRATRI_START = {2024: "2024-10-03", 2025: "2025-09-22", 2026: "2026-10-11"}
BIG_SALE = {2024: ("2024-09-27", "2024-10-06"), 2025: ("2025-09-23", "2025-10-02"),
            2026: ("2026-09-23", "2026-10-02")}

# ----------------------------------------------------------------------------------------
# Category behaviour
# ----------------------------------------------------------------------------------------
RETURN_REASONS = ["size_fit", "changed_mind", "not_as_described", "defective",
                  "damaged", "wrong_item", "allergy_reaction", "late_delivery"]
# Reasons where the item comes back resaleable (cost mostly recovered)
RESALEABLE = {"size_fit", "changed_mind", "not_as_described", "wrong_item", "late_delivery"}
# days from delivery to return pickup, by reason (low, high inclusive)
RETURN_LAG = {"size_fit": (2, 7), "changed_mind": (1, 7), "not_as_described": (1, 5),
              "defective": (1, 7), "damaged": (0, 2), "wrong_item": (0, 2),
              "allergy_reaction": (1, 4), "late_delivery": (0, 2)}

CATEGORIES = {
    "apparel": dict(
        price=(299, 3499), cogs=(0.38, 0.55), weight=(0.2, 1.2), elasticity=(-2.4, -1.5),
        monthly=[1.05, 0.95, 1.00, 0.95, 0.95, 0.90, 0.85, 0.85, 0.95, 1.15, 1.20, 1.10],
        festive_amp=0.9, wedding=True, qty_p=[0.74, 0.18, 0.06, 0.02],
        returns=dict(size_fit=0.090, changed_mind=0.030, not_as_described=0.022,
                     defective=0.007, damaged=0.003),
        window=10, items=["Cotton Kurta", "Slim Fit Jeans", "Polo T-Shirt", "Silk Saree",
                          "Printed Dress", "Linen Shirt", "Track Pants", "Ethnic Jacket",
                          "Leggings", "Hoodie"]),
    "beauty": dict(
        price=(149, 2499), cogs=(0.35, 0.52), weight=(0.05, 0.6), elasticity=(-1.9, -1.1),
        monthly=[1.00, 1.00, 1.05, 0.95, 0.95, 0.95, 0.90, 0.95, 1.00, 1.10, 1.15, 1.05],
        festive_amp=0.5, wedding=True, qty_p=[0.62, 0.25, 0.09, 0.04],
        returns=dict(changed_mind=0.005, not_as_described=0.007, defective=0.004,
                     damaged=0.009, allergy_reaction=0.007),
        window=7, items=["Face Serum", "Matte Lipstick", "Sunscreen SPF50", "Hair Oil",
                         "Kajal", "Face Wash", "Body Lotion", "Perfume", "Shampoo", "Nail Kit"]),
    "electronics": dict(
        price=(499, 24999), cogs=(0.68, 0.85), weight=(0.1, 3.5), elasticity=(-2.2, -1.3),
        monthly=[0.95, 0.90, 0.95, 1.00, 1.05, 1.00, 0.90, 0.95, 1.05, 1.20, 1.10, 1.00],
        festive_amp=0.7, wedding=False, qty_p=[0.90, 0.08, 0.02, 0.0],
        returns=dict(changed_mind=0.010, not_as_described=0.014, defective=0.028,
                     damaged=0.009),
        window=7, items=["Wireless Earbuds", "Power Bank", "Smartwatch", "Bluetooth Speaker",
                         "USB-C Charger", "Mixer Grinder", "LED Desk Lamp", "Trimmer",
                         "Keyboard", "Webcam"]),
    "home": dict(
        price=(199, 5999), cogs=(0.45, 0.65), weight=(0.3, 9.0), elasticity=(-1.8, -1.0),
        monthly=[0.90, 0.90, 0.95, 0.95, 0.95, 0.95, 0.95, 1.00, 1.05, 1.25, 1.20, 1.00],
        festive_amp=1.1, wedding=False, qty_p=[0.70, 0.20, 0.07, 0.03],
        returns=dict(changed_mind=0.013, not_as_described=0.016, defective=0.009,
                     damaged=0.018),
        window=10, items=["Cotton Bedsheet", "Steel Cookware Set", "Diya Set", "Wall Clock",
                          "Storage Box", "Curtain Pair", "Ceramic Dinner Set",
                          "Non-stick Tawa", "Cushion Cover", "Water Bottle"]),
    "sports": dict(
        price=(299, 7999), cogs=(0.52, 0.70), weight=(0.2, 6.0), elasticity=(-2.0, -1.2),
        monthly=[0.85, 0.90, 1.10, 1.25, 1.25, 1.10, 0.85, 0.85, 0.90, 0.95, 1.00, 0.95],
        festive_amp=0.15, wedding=False, qty_p=[0.80, 0.15, 0.04, 0.01],
        returns=dict(size_fit=0.025, changed_mind=0.016, not_as_described=0.010,
                     defective=0.011, damaged=0.005),
        window=10, items=["Running Shoes", "Yoga Mat", "Cricket Bat", "Dumbbell Pair",
                          "Badminton Racket", "Cycling Gloves", "Football", "Skipping Rope",
                          "Gym Bag", "Resistance Bands"]),
}
BRANDS = ["Aarna", "Veda", "Kosha", "Nimbus", "Trayi", "Saanjh", "Orbit", "Prakriti",
          "Zoya", "Tatva", "Indigo Loom", "Rasa", "Dhruv", "Kriti", "Maya"]
VARIANTS = ["Classic", "Pro", "Lite", "Plus", "Max", "Essential", "Premium", "Eco"]
VENDOR_A = ["Shree", "Om", "Sai", "Balaji", "Ganesh", "Laxmi", "Krishna", "Royal", "Prime",
            "Galaxy", "Sunrise", "Metro", "Apex", "Vishal", "Supreme"]
VENDOR_B = ["Traders", "Enterprises", "Distributors", "Industries", "Exports", "Retail",
            "Supply Co", "Wholesale", "Logistics", "Mart"]

# ----------------------------------------------------------------------------------------
# Tenant configurations (each is an independent business)
# ----------------------------------------------------------------------------------------
TENANTS = {
    "A": dict(folder="tenant_A_full", name="UrbanCart", seed=101,
              start="2024-11-01", end="2026-10-31",
              categories={"apparel": 0.30, "electronics": 0.20, "home": 0.20,
                          "beauty": 0.15, "sports": 0.15},
              n_skus=180, n_vendors=22, init_customers=6000, target_lines=150_000,
              growth=0.18, n_bad_vendors=3, sku_prefix="UC", export="full"),
    "B": dict(folder="tenant_B_partial", name="StyleKart", seed=202,
              start="2025-04-01", end="2026-10-31",
              categories={"apparel": 0.65, "beauty": 0.35},
              n_skus=120, n_vendors=12, init_customers=2500, target_lines=60_000,
              growth=0.25, n_bad_vendors=2, sku_prefix="PRD", export="sales_export"),
    "C": dict(folder="tenant_C_minimal", name="HomeNest", seed=303,
              start="2025-11-01", end="2026-10-31",
              categories={"home": 0.80, "electronics": 0.20},
              n_skus=50, n_vendors=6, init_customers=1200, target_lines=25_000,
              growth=0.30, n_bad_vendors=1, sku_prefix="HN", export="orders_minimal"),
}

WEEKDAY_MULT = np.array([0.95, 0.97, 0.98, 0.98, 1.00, 1.07, 1.10])  # Mon..Sun
BASKET_SIZES = np.array([1, 2, 3, 4])
BASKET_P = [0.72, 0.19, 0.065, 0.025]


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def indian_price(x: np.ndarray) -> np.ndarray:
    """Round to psychological INR price points: 199, 249, 1299, 2499 ..."""
    x = np.asarray(x, float)
    step = np.where(x < 1000, 50, np.where(x < 5000, 100, 500))
    return np.maximum(np.ceil(x / step) * step - 1, 99).astype(float)


def daily_profile(monthly, days: pd.DatetimeIndex) -> np.ndarray:
    """Smoothly interpolate a 12-value monthly profile to daily values."""
    mid = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    x = np.concatenate([mid - 365, mid, mid + 365])
    y = np.tile(np.asarray(monthly, float), 3)
    return np.interp(days.dayofyear.values, x, y)


def days_from(days: pd.DatetimeIndex, date_str: str) -> np.ndarray:
    return (days - pd.Timestamp(date_str)).days.values


def build_events(years) -> list[dict]:
    """Marketplace sale events: traffic boost + per-category discount options."""
    ev = []
    for y in years:
        if y in BIG_SALE:
            s, e = BIG_SALE[y]
            ev.append(dict(name="Big Festive Sale", start=s, end=e, cats=None, traffic=1.6,
                           disc={"electronics": [.15, .25, .35, .45], "apparel": [.2, .3, .4, .5],
                                 "beauty": [.1, .2, .3], "home": [.15, .25, .35],
                                 "sports": [.1, .2, .3, .4]}))
        ev.append(dict(name="Republic Day Sale", start=f"{y}-01-17", end=f"{y}-01-22",
                       cats=None, traffic=1.25, disc={"*": [.1, .15, .2, .25]}))
        ev.append(dict(name="Independence Day Sale", start=f"{y}-08-06", end=f"{y}-08-11",
                       cats=None, traffic=1.25, disc={"*": [.1, .15, .2, .25]}))
        ev.append(dict(name="End of Season Sale", start=f"{y}-06-15", end=f"{y}-07-10",
                       cats=["apparel", "sports"], traffic=1.1,
                       disc={"apparel": [.3, .4, .5], "sports": [.2, .3]}))
        if y in HOLI:
            h = pd.Timestamp(HOLI[y])
            ev.append(dict(name="Holi Sale", start=str((h - pd.Timedelta(days=6)).date()),
                           end=str(h.date()), cats=["apparel", "beauty"], traffic=1.15,
                           disc={"*": [0.0, 0.1]}))
        ev.append(dict(name="Year End Sale", start=f"{y}-12-24", end=f"{y + 1}-01-01",
                       cats=["electronics", "home"], traffic=1.1, disc={"*": [.1, .15]}))
    return ev


def festive_mult(days: pd.DatetimeIndex, amp: float) -> np.ndarray:
    """Navratri -> Diwali ramp (peak ~5 days before Diwali), then a post-Diwali lull."""
    m = np.ones(len(days))
    for ds in DIWALI.values():
        dd = days_from(days, ds)
        bump = np.exp(-((dd + 5) / 8.0) ** 2) * ((dd >= -30) & (dd <= 1))
        m += amp * bump
        m *= np.where((dd >= 2) & (dd <= 9), 0.82, 1.0)
    return m


def festive_window(days: pd.DatetimeIndex) -> np.ndarray:
    w = np.zeros(len(days), bool)
    for ds in DIWALI.values():
        dd = days_from(days, ds)
        w |= (dd >= -20) & (dd <= 3)
    for s, e in BIG_SALE.values():
        w |= (days >= s) & (days <= pd.Timestamp(e) + pd.Timedelta(days=5))
    return w


def wedding_mask(days: pd.DatetimeIndex) -> np.ndarray:
    md = days.month * 100 + days.day
    return np.asarray((md >= 1115) | (md <= 215))


# ----------------------------------------------------------------------------------------
# Entity generation
# ----------------------------------------------------------------------------------------
def make_vendors(cfg, rng, cats_used):
    V = cfg["n_vendors"]
    zone = rng.choice(5, size=V, p=[0.32, 0.30, 0.26, 0.10, 0.02])
    vend = pd.DataFrame({
        "vendor_id": [f"{cfg['sku_prefix']}V{100 + i}" for i in range(V)],
        "vendor_name": [f"{rng.choice(VENDOR_A)} {rng.choice(VENDOR_B)}" for _ in range(V)],
        "warehouse_zone": [ZONES[z] for z in zone],
        "warehouse_city": [ZONE_HUB_CITY[ZONES[z]] for z in zone],
        "shipping_cost_per_kg": np.round(rng.uniform(28, 75, V), 2),
    })
    vend["zone_idx"] = zone
    # ---- hidden behaviour (truth) ----
    vend["handling_delay_mean"] = rng.uniform(0.02, 0.18, V)    # extra dispatch days (Poisson mean)
    vend["courier_delay_p"] = rng.uniform(0.005, 0.035, V)       # chance courier slips
    vend["capacity_sensitivity"] = rng.uniform(0.0, 1.2, V)     # slows down in sale surges
    vend["damage_mult"] = rng.lognormal(0, 0.35, V)            # packaging quality
    vend["quality_mult"] = rng.lognormal(0, 0.30, V)           # sourcing quality
    vend["pick_error_rate"] = rng.uniform(0.001, 0.006, V)     # wrong item shipped
    vend["deteriorates_from_day"] = -1
    vend["is_problem_vendor"] = False
    # vendor category coverage
    vend["categories"] = [
        list(rng.choice(cats_used, size=min(len(cats_used), rng.integers(1, 3)), replace=False))
        for _ in range(V)]
    return vend


def assign_problem_vendors(cfg, rng, vendors, prod):
    """Problem vendors are picked among SMALLER suppliers (as in real stores); one mid/large
    good vendor deteriorates in the last ~4 months so vendor-risk trend logic can be tested."""
    V = len(vendors)
    n_sku = np.bincount(prod.primary_vendor_idx.values, minlength=V)
    small = np.nonzero(n_sku <= np.median(n_sku))[0]
    small = small[n_sku[small] > 0] if (n_sku[small] > 0).sum() >= cfg["n_bad_vendors"] else small
    bad = rng.choice(small, size=min(cfg["n_bad_vendors"], len(small)), replace=False)
    vendors.loc[bad, "handling_delay_mean"] = rng.uniform(0.7, 1.2, len(bad))
    vendors.loc[bad, "courier_delay_p"] = rng.uniform(0.07, 0.12, len(bad))
    vendors.loc[bad, "damage_mult"] = rng.uniform(2.5, 3.5, len(bad))
    vendors.loc[bad, "quality_mult"] = rng.uniform(2.0, 2.8, len(bad))
    vendors.loc[bad, "pick_error_rate"] = rng.uniform(0.008, 0.015, len(bad))
    vendors.loc[bad, "is_problem_vendor"] = True
    good = np.setdiff1d(np.arange(V), bad)
    big_good = good[n_sku[good] >= np.median(n_sku[good])]
    if len(big_good):
        vendors.loc[rng.choice(big_good), "deteriorates_from_day"] = -120   # relative to end
    return vendors


def make_products(cfg, rng, days, vendors):
    S, D = cfg["n_skus"], len(days)
    cat_names = list(cfg["categories"])
    cats = rng.choice(cat_names, size=S, p=list(cfg["categories"].values()))
    rows = []
    for i, c in enumerate(cats):
        spec = CATEGORIES[c]
        lo, hi = spec["price"]
        price = indian_price(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        rows.append(dict(
            sku_id=f"{cfg['sku_prefix']}-{c[:3].upper()}-{1001 + i}" if cfg["sku_prefix"] == "UC"
            else (f"{cfg['sku_prefix']}-{10001 + i}" if cfg["sku_prefix"] == "PRD"
                  else f"{cfg['sku_prefix']}-{i + 1:03d}"),
            product_name=f"{rng.choice(BRANDS)} {rng.choice(spec['items'])} {rng.choice(VARIANTS)}",
            category=c,
            base_list_price=price,
            base_unit_cost=round(price * rng.uniform(*spec["cogs"]), 2),
            weight_kg=round(rng.uniform(*spec["weight"]), 3),
            elasticity=rng.uniform(*spec["elasticity"]),
            base_demand_weight=rng.lognormal(0, 0.9),
            fit_quirk=rng.lognormal(0, 0.45),
            listing_quirk=rng.lognormal(0, 0.45),
            quality_quirk=rng.lognormal(0, 0.35),
        ))
    p = pd.DataFrame(rows)
    # lifecycle: launch day index relative to start (negative = launched before data starts)
    launch = np.where(rng.random(S) < 0.78, -rng.integers(30, 900, S), rng.integers(0, D - 60, S))
    n_cold = max(3, int(round(S * 0.04)))                     # true cold starts: < 8 weeks
    cold = rng.choice(S, n_cold, replace=False)
    launch[cold] = D - rng.integers(10, 50, n_cold)
    p["launch_idx"] = launch
    disc_idx = np.full(S, 10 ** 6)
    old = np.where(launch < 0)[0]
    n_disc = max(1, int(S * 0.05))
    disc_sk = rng.choice(old, n_disc, replace=False)
    disc_idx[disc_sk] = rng.integers(D // 2, D - 30, n_disc)
    p["discontinued_idx"] = disc_idx
    # one list-price revision for ~half the catalog (mostly inflationary)
    has_chg = rng.random(S) < 0.5
    p["price_change_idx"] = np.where(has_chg, rng.integers(60, D - 30, S), 10 ** 6)
    up = rng.random(S) < 0.85
    p["price_change_factor"] = np.where(has_chg, np.where(up, rng.uniform(1.04, 1.12, S),
                                                           rng.uniform(0.85, 0.95, S)), 1.0)
    # vendors: primary + optional secondary supplying the category
    prim, sec = [], []
    for c in p.category:
        ok = [j for j, cs in enumerate(vendors.categories) if c in cs] or list(range(len(vendors)))
        a = rng.choice(ok)
        prim.append(a)
        rest = [j for j in ok if j != a]
        sec.append(rng.choice(rest) if rest and rng.random() < 0.5 else -1)
    p["primary_vendor_idx"], p["secondary_vendor_idx"] = prim, sec
    return p


def simulate_prices(products, days, events, rng):
    """Price, cost, discount and sale-traffic boost for every day (rows) and SKU (columns)."""
    n_days, n_skus = len(days), len(products)
    day_index = np.arange(n_days)[:, None]
    after_price_change = day_index >= products.price_change_idx.values[None, :]
    new_list_price = indian_price(products.base_list_price.values * products.price_change_factor.values)
    list_price = np.where(after_price_change, new_list_price, products.base_list_price.values)
    # After a price change, cost moves 80% as much as the list price.
    cost_factor = 1 + (products.price_change_factor.values - 1) * 0.8
    new_unit_cost = np.round(products.base_unit_cost.values * cost_factor, 2)
    unit_cost = np.where(after_price_change, new_unit_cost, products.base_unit_cost.values)

    discount = np.zeros((n_days, n_skus))
    traffic = np.ones((n_days, n_skus))
    for event in events:
        in_event = (days >= event["start"]) & (days <= event["end"])
        if not in_event.any():
            continue
        for sku in range(n_skus):
            category = products.category.iat[sku]
            if event["cats"] is not None and category not in event["cats"]:
                continue
            traffic[in_event, sku] *= event["traffic"]
            discount_options = event["disc"].get(category, event["disc"].get("*"))
            if discount_options and rng.random() < 0.75:  # not every SKU joins every sale
                chosen = rng.choice(discount_options)
                discount[in_event, sku] = np.maximum(discount[in_event, sku], chosen)

    lightning_deal = (rng.random((n_days, n_skus)) < 0.025) & (discount == 0)
    discount[lightning_deal] = rng.choice([0.05, 0.10], size=lightning_deal.sum())
    selling_price = np.round(list_price * (1 - discount))
    return list_price, unit_cost, discount, traffic, selling_price


def simulate_demand(cfg, products, days, discount, traffic, scale, rng):
    """Number of order lines each SKU gets on each day (rows = days, columns = SKUs)."""
    n_days = len(days)
    day_index = np.arange(n_days)[:, None]

    # Seasonality per category: monthly pattern x Diwali (ramp-up, then a short lull) x wedding season.
    is_wedding_season = wedding_mask(days)
    season_by_category = {}
    for category in cfg["categories"]:
        spec = CATEGORIES[category]
        category_season = daily_profile(spec["monthly"], days) * festive_mult(days, spec["festive_amp"])
        if spec["wedding"]:
            category_season *= np.where(is_wedding_season, 1.10, 1.0)
        season_by_category[category] = category_season
    season = np.stack([season_by_category[category] for category in products.category], axis=1)

    weekday = WEEKDAY_MULT[days.dayofweek.values]
    payday = np.where(days.day.values <= 5, 1.05, 1.0)  # 5% more sales on the 1st-5th of the month
    growth = (1 + cfg["growth"]) ** (np.arange(n_days) / 365.0)
    calendar = weekday * payday * growth

    # A SKU ramps up over its first weeks after launch and stops selling once discontinued.
    days_since_launch = day_index - products.launch_idx.values[None, :]
    lifecycle = np.where(days_since_launch < 0, 0.0, 1 / (1 + np.exp(-(days_since_launch - 12) / 4.0)))
    lifecycle *= day_index < products.discontinued_idx.values[None, :]

    price_effect = (1 - discount) ** products.elasticity.values[None, :]
    expected_lines = (products.base_demand_weight.values[None, :] * season * calendar[:, None]
                      * price_effect * lifecycle * traffic)
    # Scale to the target size; about 5% of lines are later lost to cancellation.
    target_lines = cfg["target_lines"] * scale / 0.95
    expected_lines *= target_lines / expected_lines.sum()

    # Negative binomial: like Poisson, but with the extra day-to-day spread that real sales show.
    dispersion = 2.5
    with np.errstate(divide="ignore", invalid="ignore"):
        success_probability = np.where(expected_lines > 0, dispersion / (dispersion + expected_lines), 1.0)
        return rng.negative_binomial(dispersion, success_probability)


# ----------------------------------------------------------------------------------------
# Core simulation
# ----------------------------------------------------------------------------------------
def simulate(cfg: dict, scale: float = 1.0) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    days = pd.date_range(cfg["start"], cfg["end"], freq="D")
    D = len(days)
    years = sorted(set(days.year) | {days.year.min() - 1})
    cats_used = list(cfg["categories"])
    vendors = make_vendors(cfg, rng, cats_used)
    prod = make_products(cfg, rng, days, vendors)
    vendors = assign_problem_vendors(cfg, rng, vendors, prod)
    events = build_events(years)
    list_price, unit_cost, disc, traffic, selling_price = simulate_prices(prod, days, events, rng)
    lines_mat = simulate_demand(cfg, prod, days, disc, traffic, scale, rng)

    # ---- explode to order lines, shuffle within day, group into baskets ----------------
    d_idx, s_idx = np.nonzero(lines_mat)
    reps = lines_mat[d_idx, s_idx]
    day = np.repeat(d_idx, reps)
    sku = np.repeat(s_idx, reps)
    order = np.lexsort((rng.random(len(day)), day))
    day, sku = day[order], sku[order]
    N = len(day)
    bounds = np.searchsorted(day, np.arange(D + 1))
    order_of_line = np.empty(N, np.int64)
    oid = 0
    for d in range(D):
        a, b = bounds[d], bounds[d + 1]
        n = b - a
        if n == 0:
            continue
        sizes = rng.choice(BASKET_SIZES, size=n, p=BASKET_P)
        cs = np.cumsum(sizes)
        j = np.searchsorted(cs, n)
        sizes = sizes[: j + 1].copy()
        sizes[-1] -= cs[j] - n
        order_of_line[a:b] = oid + np.repeat(np.arange(j + 1), sizes)
        oid += j + 1
    n_orders = oid
    order_day = np.zeros(n_orders, np.int64)
    order_day[order_of_line] = day

    # ---- customers: first order at signup, repeat purchases weighted by activity --------
    is_event_day = (traffic.max(axis=1) > 1.05)
    cap = cfg["init_customers"] + n_orders
    c_signup = np.empty(cap, np.int64)
    c_churn = np.empty(cap, np.int64)
    c_seg = np.empty(cap, np.int8)            # 0 deal_seeker, 1 regular, 2 loyal
    c_act = np.empty(cap)
    LIFE_MEAN = np.array([170, 240, 700])
    ACT_MU = np.array([-0.2, -0.4, 0.9])

    def new_customers(n, d, event):
        p_seg = [0.45, 0.45, 0.10] if event else [0.28, 0.57, 0.15]
        seg = rng.choice(3, size=n, p=p_seg)
        sign = np.full(n, d) if np.isscalar(d) else d
        return seg, sign, sign + rng.exponential(LIFE_MEAN[seg]).astype(int), \
            rng.lognormal(ACT_MU[seg], 0.8)

    n0 = int(cfg["init_customers"] * max(scale, 0.2))
    seg, sign, churn, act = new_customers(n0, -rng.integers(1, 700, n0), False)
    keep = churn >= 0
    n_c = int(keep.sum())
    c_seg[:n_c], c_signup[:n_c], c_churn[:n_c], c_act[:n_c] = seg[keep], sign[keep], churn[keep], act[keep]

    order_cust = np.empty(n_orders, np.int64)
    obounds = np.searchsorted(order_day, np.arange(D + 1))
    for d in range(D):
        a, b = obounds[d], obounds[d + 1]
        m = b - a
        if m == 0:
            continue
        f_new = 0.42 if is_event_day[d] else 0.33
        new = rng.random(m) < f_new
        active = np.nonzero((c_signup[:n_c] <= d) & (c_churn[:n_c] >= d))[0]
        if len(active) == 0:
            new[:] = True
        n_new = int(new.sum())
        if n_new:
            seg, sign, churn, act = new_customers(n_new, d, bool(is_event_day[d]))
            sl = slice(n_c, n_c + n_new)
            c_seg[sl], c_signup[sl], c_churn[sl], c_act[sl] = seg, sign, churn, act
            order_cust[a:b][new] = np.arange(n_c, n_c + n_new)
            n_c += n_new
        n_old = m - n_new
        if n_old:
            w = c_act[active] * np.where((c_seg[active] == 0) & is_event_day[d], 3.0, 1.0)
            order_cust[a:b][~new] = rng.choice(active, size=n_old, p=w / w.sum())
    c_seg, c_signup, c_churn, c_act = c_seg[:n_c], c_signup[:n_c], c_churn[:n_c], c_act[:n_c]
    c_zone = rng.choice(5, size=n_c, p=ZONE_P)
    c_tier = rng.choice(3, size=n_c, p=TIER_P)
    c_state = np.array([rng.choice(ZONE_STATES[ZONES[z]]) for z in c_zone])
    chan_opts = np.array(["organic", "paid_social", "referral", "coupon_site", "marketplace_ads"])
    chan_p = {0: [0.15, 0.25, 0.05, 0.40, 0.15], 1: [0.35, 0.30, 0.10, 0.05, 0.20],
              2: [0.45, 0.15, 0.30, 0.02, 0.08]}
    c_chan = np.array([rng.choice(chan_opts, p=chan_p[s]) for s in c_seg])

    # ---- order-level attributes ---------------------------------------------------------
    oc = order_cust
    o_tier, o_seg = c_tier[oc], c_seg[oc]
    cod_p = np.array([0.25, 0.40, 0.55])[o_tier] + np.where(o_seg == 0, 0.10, 0.0)
    is_cod = rng.random(n_orders) < cod_p
    prepaid = rng.choice(["UPI", "Card", "NetBanking", "Wallet"], size=n_orders,
                         p=[0.60, 0.28, 0.07, 0.05])
    payment = np.where(is_cod, "COD", prepaid)
    express = rng.random(n_orders) < np.array([0.15, 0.07, 0.03])[o_tier]
    cancel = rng.random(n_orders) < (0.025 + 0.02 * is_cod + 0.01 * (o_seg == 0))
    rto_p = np.where(is_cod, 0.05 + 0.04 * (o_tier == 2), 0.008)
    rto = (~cancel) & (rng.random(n_orders) < rto_p)

    # ---- line-level attributes ----------------------------------------------------------
    o = order_of_line
    cat_arr = prod.category.values[sku]
    qty = np.empty(N, np.int64)
    for c in cats_used:
        mk = cat_arr == c
        qty[mk] = rng.choice([1, 2, 3, 4], size=mk.sum(), p=CATEGORIES[c]["qty_p"])
    sec = prod.secondary_vendor_idx.values[sku]
    use_sec = (sec >= 0) & (rng.random(N) < 0.18)
    vend = np.where(use_sec, sec, prod.primary_vendor_idx.values[sku])
    lp = list_price[day, sku]
    dr = disc[day, sku]
    sp = selling_price[day, sku]
    uc = unit_cost[day, sku]
    w = prod.weight_kg.values[sku]
    cz, ct = c_zone[oc[o]], c_tier[oc[o]]
    vz = vendors.zone_idx.values[vend]
    ex = express[o]

    # ---- delivery simulation --------------------------------------------------------------
    route = ROUTE_DAYS[vz, cz]
    transit_std = np.where(ex, np.maximum(1, route - 1), route)
    promised = 1 + transit_std + TIER_EXTRA_DAYS[ct] + np.where(ex, 0, 1)
    vol = np.bincount(day, minlength=D).astype(float)
    surge = np.maximum(0, vol / np.median(vol) - 1)[day]
    hmean = vendors.handling_delay_mean.values[vend] * (1 + vendors.capacity_sensitivity.values[vend] * surge)
    det = vendors.deteriorates_from_day.values[vend]
    det_on = (det != -1) & (day >= D + det)
    hmean = np.where(det_on, hmean * 2.5 + 0.3, hmean)
    handling = 1 + rng.poisson(hmean)
    jitter = rng.choice([-1, 0, 1], size=N, p=[0.25, 0.70, 0.05])
    courier = (rng.random(N) < vendors.courier_delay_p.values[vend] * np.where(det_on, 2, 1)) \
        * (1 + rng.poisson(0.8, N))
    month = days.month.values[day]
    monsoon = ((month >= 7) & (month <= 9) & (rng.random(N) < MONSOON_DELAY_P[cz])) * rng.integers(1, 4, N)
    fest = (festive_window(days)[day] & (rng.random(N) < 0.07)) * rng.integers(1, 3, N)
    heavy = ((w * qty > 5) & (rng.random(N) < 0.20)).astype(int)
    lastmile = (rng.random(N) < LASTMILE_SLIP_P[cz] + 0.04 * (ct == 2)) * rng.integers(1, 3, N)
    transit = np.maximum(1, transit_std + TIER_EXTRA_DAYS[ct] + jitter) + courier + monsoon + fest + heavy + lastmile
    ship_day = day + handling
    deliver_day = ship_day + transit
    promised_day = day + promised
    delay = deliver_day - promised_day

    line_cancel = cancel[o]
    line_rto = rto[o]
    snap = D - 1
    processing = (~line_cancel) & (ship_day > snap)
    in_transit = (~line_cancel) & (~processing) & (~line_rto) & (deliver_day > snap)
    delivered = (~line_cancel) & (~line_rto) & (deliver_day <= snap)
    rto_proc = line_rto & (ship_day <= snap)          # RTO only meaningful once shipped

    # ---- returns: each reason has its own cause ------------------------------------------
    seg_l, cod_l = c_seg[oc[o]], is_cod[o]
    P = np.zeros((N, len(RETURN_REASONS)))
    R = {r: i for i, r in enumerate(RETURN_REASONS)}
    for c in cats_used:
        mk = cat_arr == c
        for r, base in CATEGORIES[c]["returns"].items():
            P[mk, R[r]] = base
    P[:, R["changed_mind"]] *= np.array([1.6, 1.0, 0.6])[seg_l] * np.where(cod_l, 1.3, 1.0) * (1 + 1.2 * dr)
    bracket = (qty > 1) & np.isin(cat_arr, ["apparel", "sports"])
    P[:, R["size_fit"]] *= prod.fit_quirk.values[sku] * np.where(bracket, 1.8, 1.0) * np.where(seg_l == 2, 0.8, 1.0)
    P[:, R["not_as_described"]] *= prod.listing_quirk.values[sku]
    P[:, R["defective"]] *= prod.quality_quirk.values[sku] * vendors.quality_mult.values[vend]
    P[:, R["damaged"]] *= vendors.damage_mult.values[vend] * np.where(w * qty > 5, 1.3, 1.0)
    P[:, R["wrong_item"]] = vendors.pick_error_rate.values[vend]
    P[:, R["late_delivery"]] = np.where(delay >= 2, np.minimum(0.12, 0.03 + 0.02 * (delay - 2)), 0.0) \
        * (cat_arr != "beauty")
    P = np.clip(P, 0, 0.9)
    p_any = 1 - np.prod(1 - P, axis=1)
    will_return = delivered & (rng.random(N) < p_any)
    reason_idx = np.full(N, -1)
    wr = np.nonzero(will_return)[0]
    cum = np.cumsum(P[wr] / P[wr].sum(axis=1, keepdims=True), axis=1)
    reason_idx[wr] = (rng.random(len(wr))[:, None] > cum).sum(axis=1).clip(0, len(RETURN_REASONS) - 1)
    reasons = np.array(RETURN_REASONS + [""])[reason_idx]
    lag = np.zeros(N, np.int64)
    for r, (lo, hi) in RETURN_LAG.items():
        mk = reasons == r
        lag[mk] = rng.integers(lo, hi + 1, mk.sum())
    window = np.array([CATEGORIES[c]["window"] for c in cat_arr])
    lag = np.minimum(lag, window)
    return_day = deliver_day + lag
    ret_qty = np.where(will_return, qty, 0)
    part = will_return & (qty > 1)
    ret_qty = np.where(part & (reasons == "size_fit"), qty - 1, ret_qty)
    dmg = part & np.isin(reasons, ["damaged", "defective", "wrong_item"]) & (rng.random(N) < 0.6)
    ret_qty = np.where(dmg, 1, ret_qty)
    censored = will_return & (return_day > snap)          # not yet known at snapshot
    is_returned = will_return & ~censored

    # ---- money ----------------------------------------------------------------------------
    zone_mult = np.where(vz == cz, 1.0, np.where(cz == 4, 1.6, 1.25))
    rate = vendors.shipping_cost_per_kg.values[vend]
    ship_fwd = np.round(rate * np.maximum(0.5, w * qty) * zone_mult, 2)
    n_lines_order = np.bincount(o, minlength=n_orders)[o]
    gross = qty * sp
    pay_fee = np.where(cod_l, np.round(35.0 / n_lines_order, 2), np.round(0.02 * gross, 2))
    product_cost = np.round(qty * uc, 2)
    late_pen = np.where(delivered & (delay >= 3), np.minimum(150.0, np.round(0.05 * gross)), 0.0)
    refund = np.where(is_returned, ret_qty * sp, 0.0)
    rev_ship = np.where(is_returned, np.round(rate * np.maximum(0.5, w * ret_qty) * zone_mult * 1.1, 2), 0.0)
    resale = np.isin(reasons, list(RESALEABLE))
    recovered = np.where(is_returned & resale, np.round(0.9 * ret_qty * uc, 2), 0.0)

    status = np.full(N, "delivered", dtype=object)
    status[is_returned] = "returned"
    status[in_transit] = "in_transit"
    status[processing] = "processing"
    status[line_rto & ~processing] = "rto"
    status[line_cancel] = "cancelled"
    zero_rev = line_cancel | (line_rto & ~processing)
    gross_rec = np.where(zero_rev, 0.0, gross)
    product_cost_rec = np.where(zero_rev, 0.0, product_cost)
    rto_ship = np.where(rto_proc, np.round(ship_fwd * 2.0, 2), 0.0)       # forward + return-to-origin
    ship_rec = np.where(line_cancel | processing, 0.0, np.where(rto_proc, rto_ship, ship_fwd))
    pay_rec = np.where(line_cancel, 0.0, np.where(line_rto & ~cod_l, 0.0, pay_fee))
    net = np.round(gross_rec - refund - product_cost_rec + recovered - ship_rec - rev_ship
                   - pay_rec - late_pen, 2)

    shipped_known = (~line_cancel) & (~processing)
    to_date = lambda idx, mask: pd.Series(np.where(mask, (days[0] + pd.to_timedelta(idx, "D")).strftime("%Y-%m-%d"), ""))

    pfx = cfg["sku_prefix"]
    order_ids = np.array([f"{pfx}-O{100001 + i}" for i in range(n_orders)])
    cust_ids = np.array([f"{pfx}-C{200001 + i}" for i in range(n_c)])
    line_no = (np.arange(N) - np.searchsorted(o, o))  # o is non-decreasing
    items = pd.DataFrame({
        "order_id": order_ids[o],
        "order_line_id": [f"{a}-L{b + 1}" for a, b in zip(order_ids[o], line_no)],
        "sku_id": prod.sku_id.values[sku],
        "vendor_id": vendors.vendor_id.values[vend],
        "quantity": qty,
        "list_price": lp,
        "discount_rate": dr,
        "selling_price": sp,
        "gross_revenue": np.round(gross_rec, 2),
        "unit_cost": uc,
        "product_cost": product_cost_rec,
        "shipping_cost": ship_rec,
        "payment_fee": pay_rec,
        "order_date": to_date(day, np.ones(N, bool)),
        "shipped_date": to_date(ship_day, shipped_known),
        "estimated_delivery_date": to_date(promised_day, ~line_cancel),
        "actual_delivery_date": to_date(deliver_day, delivered),
        "is_late_delivery": pd.array(np.where(delivered, (delay > 0).astype(int), -1)).astype("Int64"),
        "delivery_delay_days": pd.array(np.where(delivered, delay, -999)).astype("Int64"),
        "is_returned": is_returned.astype(int),
        "returned_quantity": np.where(is_returned, ret_qty, 0),
        "return_date": to_date(return_day, is_returned),
        "return_reason": np.where(is_returned, reasons, ""),
        "refund_amount": refund,
        "reverse_shipping_cost": rev_ship,
        "recovered_cost": recovered,
        "late_penalty": late_pen,
        "net_profit": net,
        "line_status": status,
    })
    items.loc[~delivered, "is_late_delivery"] = pd.NA
    items.loc[~delivered, "delivery_delay_days"] = pd.NA

    o_status = np.full(n_orders, "delivered", dtype=object)
    line_open = np.isin(status, ["in_transit", "processing"])
    any_open = np.bincount(o, weights=line_open, minlength=n_orders) > 0
    o_status[any_open] = "in_transit"
    o_status[rto] = "rto"
    o_status[cancel] = "cancelled"
    orders = pd.DataFrame({
        "order_id": order_ids, "customer_id": cust_ids[oc],
        "order_date": (days[0] + pd.to_timedelta(order_day, "D")).strftime("%Y-%m-%d"),
        "payment_method": payment, "shipping_mode": np.where(express, "express", "standard"),
        "order_status": o_status,
    })
    used = np.unique(oc)
    customers = pd.DataFrame({
        "customer_id": cust_ids, "signup_date": (days[0] + pd.to_timedelta(c_signup, "D")).strftime("%Y-%m-%d"),
        "region": [ZONES[z] for z in c_zone], "state": c_state, "city_tier": c_tier + 1,
        "acquisition_channel": c_chan,
    }).iloc[used].reset_index(drop=True)
    cust_truth = pd.DataFrame({"customer_id": cust_ids, "segment": np.array(["deal_seeker", "regular", "loyal"])[c_seg],
                               "activity_rate": c_act.round(4),
                               "churn_date": (days[0] + pd.to_timedelta(c_churn, "D")).strftime("%Y-%m-%d")}).iloc[used]

    def idx_date(i):
        return np.where(i >= 10 ** 5, "", (days[0] + pd.to_timedelta(np.minimum(i, 10 ** 5), "D")).strftime("%Y-%m-%d"))

    # The catalog shows each product's current price and cost, i.e. the values on the last day.
    final_lp = pd.Series(list_price[-1], index=prod.index)
    products = pd.DataFrame({
        "sku_id": prod.sku_id, "product_name": prod.product_name, "category": prod.category,
        "list_price": final_lp,
        "unit_cost": unit_cost[-1],
        "weight_kg": prod.weight_kg, "launch_date": idx_date(prod.launch_idx.values),
        "discontinued_date": idx_date(prod.discontinued_idx.values),
        "primary_vendor_id": vendors.vendor_id.values[prod.primary_vendor_idx.values],
    })
    hist = [pd.DataFrame({"sku_id": prod.sku_id, "effective_from": idx_date(np.minimum(prod.launch_idx.values, 0)),
                          "list_price": prod.base_list_price, "unit_cost": prod.base_unit_cost})]
    ch = prod.price_change_idx < D
    hist.append(pd.DataFrame({"sku_id": prod.sku_id[ch], "effective_from": idx_date(prod.price_change_idx.values[ch]),
                              "list_price": final_lp[ch], "unit_cost": products.unit_cost[ch]}))
    price_hist = pd.concat(hist).sort_values(["sku_id", "effective_from"]).reset_index(drop=True)

    prod_truth = prod[["sku_id", "category", "base_demand_weight", "elasticity", "fit_quirk",
                       "listing_quirk", "quality_quirk"]].copy()
    prod_truth["is_cold_start"] = (D - prod.launch_idx) < 56
    prod_truth["weeks_of_history"] = np.clip((D - prod.launch_idx) / 7, 0, None).round(1).clip(upper=D / 7)
    vend_truth = vendors[["vendor_id", "handling_delay_mean", "courier_delay_p", "capacity_sensitivity",
                          "damage_mult", "quality_mult", "pick_error_rate", "is_problem_vendor"]].copy()
    vend_truth["deteriorates_last_120_days"] = vendors.deteriorates_from_day != -1
    vend_public = vendors[["vendor_id", "vendor_name", "warehouse_zone", "warehouse_city", "shipping_cost_per_kg"]].copy()
    vend_public["onboarded_date"] = (pd.Timestamp(cfg["start"]) - pd.to_timedelta(rng.integers(60, 1500, len(vendors)), "D")).strftime("%Y-%m-%d")
    cens = items.loc[censored, ["order_line_id", "sku_id"]].copy()
    cens["true_return_date"] = to_date(return_day, np.ones(N, bool))[censored].values
    cens["true_return_reason"] = reasons[censored]
    all_returns = pd.DataFrame({"order_line_id": items.order_line_id[will_return],
                                "return_reason": reasons[will_return],
                                "return_date": to_date(return_day, np.ones(N, bool))[will_return],
                                "returned_quantity": ret_qty[will_return],
                                "known_at_snapshot": ~censored[will_return]})
    ev_df = pd.DataFrame([{k: v for k, v in e.items() if k in ("name", "start", "end")} |
                          {"categories": "all" if e["cats"] is None else ",".join(e["cats"]),
                           "traffic_boost": e["traffic"]} for e in events])
    return dict(cfg=cfg, days=days, products=products, vendors=vend_public, customers=customers,
                orders=orders, order_items=items, price_history=price_hist,
                truth=dict(products_truth=prod_truth, vendors_truth=vend_truth,
                           customers_truth=cust_truth, censored_returns=cens,
                           all_returns_incl_future=all_returns, sale_events=ev_df))


# ----------------------------------------------------------------------------------------
# Exporters
# ----------------------------------------------------------------------------------------
def export_full(sim, out: Path):
    for name in ("products", "vendors", "customers", "orders", "order_items"):
        sim[name].to_csv(out / f"{name}.csv", index=False)
    sim["price_history"].to_csv(out / "product_price_history.csv", index=False)


def export_sales_export(sim, out: Path, rng):
    """Tenant B: one denormalized, messy export. No vendors, costs, customers or return labels.
    NOTE: UnitPrice here is the PRE-discount MRP (list price), Disc_Percent is the discount.
    That ambiguity is deliberate: a mapping agent must ask the user to confirm it."""
    it = sim["order_items"]
    od = sim["orders"].set_index("order_id")
    cust_state = sim["customers"].set_index("customer_id").state
    names = sim["products"].set_index("sku_id").product_name
    n = len(it)
    d = pd.to_datetime(it.order_date)
    fmt = rng.choice(3, n, p=[0.80, 0.12, 0.08])
    order_date = np.where(fmt == 0, d.dt.strftime("%d/%m/%Y"),
                          np.where(fmt == 1, d.dt.strftime("%Y-%m-%d"), d.dt.strftime("%d-%b-%Y")))
    lp = it.list_price.values
    price_str = np.where(rng.random(n) < 0.15,
                         [f"₹{x:,.2f}" for x in lp], [f"{x:.2f}" for x in lp])
    dr = it.discount_rate.values
    disc_str = np.where(rng.random(n) < 0.30, [f"{round(x * 100)}%" for x in dr], [f"{x:g}" for x in dr])
    smap = {"delivered": ["Delivered", "delivered", "DELIVERED ", "Delivered"],
            "returned": ["Delivered", "delivered", "Delivered", "Delivered"],  # returns not tracked here
            "cancelled": ["Cancelled", "cancelled", "CANCELLED", "Canceled"],
            "rto": ["RTO", "Returned to Origin", "RTO", "rto"],
            "in_transit": ["In Transit", "Shipped", "in transit", "Out for Delivery"],
            "processing": ["Confirmed", "Processing", "Confirmed", "confirmed"]}
    status = [smap[s][rng.integers(4)] for s in it.line_status]
    df = pd.DataFrame({
        "order_id": it.order_id, "OrderDate": order_date, "ProductCode": it.sku_id,
        "ProductName": names.reindex(it.sku_id).values, "Qty": it.quantity.astype(str),
        "UnitPrice": price_str, "Disc_Percent": disc_str,
        "ShipState": cust_state.reindex(od.customer_id.reindex(it.order_id).values).values,
        "ETA": it.estimated_delivery_date, "DeliveredOn": it.actual_delivery_date, "Status": status,
    })
    # messiness
    m = rng.random(n)
    df.loc[m < 0.02, "ProductCode"] = df.loc[m < 0.02, "ProductCode"].str.lower() + " "
    df.loc[(m >= 0.02) & (m < 0.023), "ProductCode"] = ""
    df.loc[(m >= 0.023) & (m < 0.025), "Qty"] = "0"
    df.loc[(m >= 0.025) & (m < 0.028), "ShipState"] = ""
    dups = df.sample(frac=0.01, random_state=int(rng.integers(1e9)))
    df = pd.concat([df, dups]).sort_index(kind="stable").reset_index(drop=True)
    df.to_csv(out / "sales_export.csv", index=False, encoding="utf-8-sig")


def export_orders_minimal(sim, out: Path):
    """Tenant C: POS-style. One row per sale line, returns recorded as NEGATIVE units on the
    return date. No order id, no customers, no vendors, no delivery dates, no costs.
    Cancelled and RTO lines never appear (they were never a sale)."""
    it = sim["order_items"]
    sold = it[~it.line_status.isin(["cancelled", "rto"])]
    a = pd.DataFrame({"date": sold.order_date, "item_id": sold.sku_id, "units": sold.quantity,
                      "price": sold.selling_price})
    r = it[it.is_returned == 1]
    b = pd.DataFrame({"date": r.return_date, "item_id": r.sku_id, "units": -r.returned_quantity,
                      "price": r.selling_price})
    pd.concat([a, b]).sort_values("date", kind="stable").to_csv(out / "orders_minimal.csv", index=False)


def write_calendar(out: Path):
    rows = []
    for y in (2024, 2025, 2026, 2027):
        for e in build_events([y]):
            rows.append(dict(event=e["name"], start_date=e["start"], end_date=e["end"],
                             categories="all" if e["cats"] is None else ",".join(e["cats"]),
                             type="sale", date_is_approximate=e["name"] != "Holi Sale"))
    for y, d in DIWALI.items():
        rows.append(dict(event="Diwali", start_date=d, end_date=d, categories="all", type="festival",
                         date_is_approximate=False))
    for y, d in NAVRATRI_START.items():
        rows.append(dict(event="Navratri begins", start_date=d, end_date=d, categories="all",
                         type="festival", date_is_approximate=False))
    for y, d in HOLI.items():
        rows.append(dict(event="Holi", start_date=d, end_date=d, categories="apparel,beauty",
                         type="festival", date_is_approximate=False))
    pd.DataFrame(rows).drop_duplicates().sort_values("start_date").to_csv(out / "calendar_india_events.csv", index=False)


def summarize(sim) -> dict:
    it, o = sim["order_items"], sim["orders"]
    dl = it[it.actual_delivery_date != ""]
    return {
        "store": sim["cfg"]["name"], "date_range": [sim["cfg"]["start"], sim["cfg"]["end"]],
        "skus": len(sim["products"]), "vendors": len(sim["vendors"]),
        "customers": len(sim["customers"]), "orders": len(o), "order_lines": len(it),
        "lines_per_order": round(len(it) / len(o), 3),
        "late_delivery_rate": round(float(dl.is_late_delivery.astype(float).mean()), 4),
        "return_rate_delivered": round(float(it[it.line_status.isin(["delivered", "returned"])].is_returned.mean()), 4),
        "cancel_rate_orders": round(float((o.order_status == "cancelled").mean()), 4),
        "rto_rate_orders": round(float((o.order_status == "rto").mean()), 4),
        "net_margin": round(float(it.net_profit.sum() / it.gross_revenue.sum()), 4),
        "returns_censored_at_snapshot": int(len(sim["truth"]["censored_returns"])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic_data")
    ap.add_argument("--tenants", nargs="+", default=["A", "B", "C"], choices=list(TENANTS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply dataset size (e.g. 0.2 for quick tests)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_calendar(out)
    summary = {}
    for t in args.tenants:
        cfg = TENANTS[t]
        sim = simulate(cfg, args.scale)
        tdir = out / cfg["folder"]
        (tdir / "_truth").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(cfg["seed"] + 7)
        if cfg["export"] == "full":
            export_full(sim, tdir)
        elif cfg["export"] == "sales_export":
            export_sales_export(sim, tdir, rng)
        else:
            export_orders_minimal(sim, tdir)
        # truth: generator parameters + the clean full-schema version of this tenant
        for k, v in sim["truth"].items():
            v.to_csv(tdir / "_truth" / f"{k}.csv", index=False)
        if cfg["export"] != "full":
            for name in ("products", "vendors", "customers", "orders", "order_items"):
                sim[name].to_csv(tdir / "_truth" / f"clean_{name}.csv", index=False)
        summary[cfg["folder"]] = summarize(sim)
        print(f"[{t}] {cfg['folder']}: {json.dumps(summary[cfg['folder']])}")
    (out / "generation_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
