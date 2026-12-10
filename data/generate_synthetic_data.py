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
    python data/generate_synthetic_data.py                                       # writes data/synthetic_data
    python data/generate_synthetic_data.py --out ./tmp --tenants A --scale 0.2   # quick test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# The dataset lives next to this script, so the default works from any folder.
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "synthetic_data"

# India-specific reference data
ZONES = ["North", "West", "South", "East", "Northeast"]
NORTHEAST = ZONES.index("Northeast")
CUSTOMER_ZONE_SHARE = [0.28, 0.27, 0.27, 0.12, 0.06]
VENDOR_ZONE_SHARE = [0.32, 0.30, 0.26, 0.10, 0.02]
ZONE_STATES = {
    "North": ["Delhi", "Uttar Pradesh", "Haryana", "Punjab", "Rajasthan", "Uttarakhand"],
    "West": ["Maharashtra", "Gujarat", "Goa", "Madhya Pradesh"],
    "South": ["Karnataka", "Tamil Nadu", "Telangana", "Kerala", "Andhra Pradesh"],
    "East": ["West Bengal", "Odisha", "Bihar", "Jharkhand"],
    "Northeast": ["Assam", "Meghalaya", "Manipur", "Tripura"],
}
ZONE_HUB_CITY = {"North": "Delhi NCR", "West": "Mumbai", "South": "Bengaluru",
                 "East": "Kolkata", "Northeast": "Guwahati"}
# Standard surface transit days: vendor warehouse zone (row) -> customer zone (column)
ROUTE_DAYS = np.array([
    [2, 3, 4, 3, 4],
    [3, 2, 3, 4, 5],
    [4, 3, 2, 3, 5],
    [3, 4, 3, 2, 3],
    [4, 5, 5, 3, 2],
])
CITY_TIER_SHARE = [0.45, 0.35, 0.20]                             # tier 1 / 2 / 3
TIER_EXTRA_DAYS = np.array([0, 0, 1])                            # last-mile extra days by tier
MONSOON_DELAY_CHANCE = np.array([0.04, 0.08, 0.05, 0.10, 0.18])  # by customer zone, Jul-Sep
LAST_MILE_SLIP_CHANCE = np.array([0.015, 0.02, 0.015, 0.05, 0.12])  # by customer zone, any month

# Festival and sale dates. Diwali and Holi are real dates; marketplace sale windows are
# approximations of the usual timing (Republic Day, Independence Day, Big festive sale).
DIWALI = {2024: "2024-11-01", 2025: "2025-10-21", 2026: "2026-11-08"}
HOLI = {2024: "2024-03-25", 2025: "2025-03-14", 2026: "2026-03-04"}
NAVRATRI_START = {2024: "2024-10-03", 2025: "2025-09-22", 2026: "2026-10-11"}
BIG_SALE = {2024: ("2024-09-27", "2024-10-06"), 2025: ("2025-09-23", "2025-10-02"),
            2026: ("2026-09-23", "2026-10-02")}

# Category behaviour
RETURN_REASONS = ["size_fit", "changed_mind", "not_as_described", "defective",
                  "damaged", "wrong_item", "allergy_reaction", "late_delivery"]
# Reasons where the item comes back resaleable, so most of its cost is recovered
RESALEABLE = {"size_fit", "changed_mind", "not_as_described", "wrong_item", "late_delivery"}
DAMAGE_REASONS = ["damaged", "defective", "wrong_item"]
# Days from delivery to return pickup, by reason (low, high inclusive)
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
VENDOR_NAME_STARTS = ["Shree", "Om", "Sai", "Balaji", "Ganesh", "Laxmi", "Krishna", "Royal", "Prime",
                      "Galaxy", "Sunrise", "Metro", "Apex", "Vishal", "Supreme"]
VENDOR_NAME_ENDS = ["Traders", "Enterprises", "Distributors", "Industries", "Exports", "Retail",
                    "Supply Co", "Wholesale", "Logistics", "Mart"]

# Customers: index 0 = deal seeker, 1 = regular, 2 = loyal
SEGMENTS = ["deal_seeker", "regular", "loyal"]
DEAL_SEEKER, LOYAL = 0, 2
SEGMENT_LIFETIME_DAYS = np.array([170, 240, 700])   # mean days before a customer churns
SEGMENT_ACTIVITY_MU = np.array([-0.2, -0.4, 0.9])   # log-mean of how often they buy
ACQUISITION_CHANNELS = np.array(["organic", "paid_social", "referral", "coupon_site", "marketplace_ads"])
CHANNEL_SHARE_BY_SEGMENT = {0: [0.15, 0.25, 0.05, 0.40, 0.15], 1: [0.35, 0.30, 0.10, 0.05, 0.20],
                            2: [0.45, 0.15, 0.30, 0.02, 0.08]}

# Each tenant is an independent business. sku_format gets {category} (3 letters) and {number}.
TENANTS = {
    "A": dict(folder="tenant_A_full", name="UrbanCart", seed=101,
              start="2024-11-01", end="2026-10-31",
              categories={"apparel": 0.30, "electronics": 0.20, "home": 0.20,
                          "beauty": 0.15, "sports": 0.15},
              n_skus=180, n_vendors=22, init_customers=6000, target_lines=150_000,
              growth=0.18, n_bad_vendors=3, id_prefix="UC",
              sku_format="UC-{category}-{number}", first_sku_number=1001, export="full"),
    "B": dict(folder="tenant_B_partial", name="StyleKart", seed=202,
              start="2025-04-01", end="2026-10-31",
              categories={"apparel": 0.65, "beauty": 0.35},
              n_skus=120, n_vendors=12, init_customers=2500, target_lines=60_000,
              growth=0.25, n_bad_vendors=2, id_prefix="PRD",
              sku_format="PRD-{number}", first_sku_number=10001, export="sales_export"),
    "C": dict(folder="tenant_C_minimal", name="HomeNest", seed=303,
              start="2025-11-01", end="2026-10-31",
              categories={"home": 0.80, "electronics": 0.20},
              n_skus=50, n_vendors=6, init_customers=1200, target_lines=25_000,
              growth=0.30, n_bad_vendors=1, id_prefix="HN",
              sku_format="HN-{number:03d}", first_sku_number=1, export="orders_minimal"),
}

WEEKDAY_DEMAND = np.array([0.95, 0.97, 0.98, 0.98, 1.00, 1.07, 1.10])  # Mon..Sun
BASKET_SIZES = np.array([1, 2, 3, 4])
BASKET_SIZE_SHARE = [0.72, 0.19, 0.065, 0.025]
NEVER = 10 ** 6   # day index meaning "never" (no discontinuation, no price change)


def indian_price(price: np.ndarray) -> np.ndarray:
    """Round up to psychological INR price points: 199, 249, 1299, 2499 ..."""
    price = np.asarray(price, float)
    step = np.where(price < 1000, 50, np.where(price < 5000, 100, 500))
    return np.maximum(np.ceil(price / step) * step - 1, 99).astype(float)


def daily_profile(monthly, days: pd.DatetimeIndex) -> np.ndarray:
    """Smoothly interpolate a 12-value monthly profile to daily values."""
    mid_month = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    # Repeat the year on both sides so December blends into January.
    known_days = np.concatenate([mid_month - 365, mid_month, mid_month + 365])
    known_values = np.tile(np.asarray(monthly, float), 3)
    return np.interp(days.dayofyear.values, known_days, known_values)


def days_since(days: pd.DatetimeIndex, date: str) -> np.ndarray:
    return (days - pd.Timestamp(date)).days.values


def build_events(years) -> list[dict]:
    """Marketplace sale events: traffic boost + per-category discount options."""
    events = []
    for year in years:
        if year in BIG_SALE:
            start, end = BIG_SALE[year]
            events.append(dict(name="Big Festive Sale", start=start, end=end, categories=None, traffic=1.6,
                               discounts={"electronics": [.15, .25, .35, .45], "apparel": [.2, .3, .4, .5],
                                          "beauty": [.1, .2, .3], "home": [.15, .25, .35],
                                          "sports": [.1, .2, .3, .4]}))
        events.append(dict(name="Republic Day Sale", start=f"{year}-01-17", end=f"{year}-01-22",
                           categories=None, traffic=1.25, discounts={"*": [.1, .15, .2, .25]}))
        events.append(dict(name="Independence Day Sale", start=f"{year}-08-06", end=f"{year}-08-11",
                           categories=None, traffic=1.25, discounts={"*": [.1, .15, .2, .25]}))
        events.append(dict(name="End of Season Sale", start=f"{year}-06-15", end=f"{year}-07-10",
                           categories=["apparel", "sports"], traffic=1.1,
                           discounts={"apparel": [.3, .4, .5], "sports": [.2, .3]}))
        if year in HOLI:
            holi = pd.Timestamp(HOLI[year])
            events.append(dict(name="Holi Sale", start=str((holi - pd.Timedelta(days=6)).date()),
                               end=str(holi.date()), categories=["apparel", "beauty"], traffic=1.15,
                               discounts={"*": [0.0, 0.1]}))
        events.append(dict(name="Year End Sale", start=f"{year}-12-24", end=f"{year + 1}-01-01",
                           categories=["electronics", "home"], traffic=1.1, discounts={"*": [.1, .15]}))
    return events


def festive_multiplier(days: pd.DatetimeIndex, amplitude: float) -> np.ndarray:
    """Navratri -> Diwali ramp (peak ~5 days before Diwali), then a post-Diwali lull."""
    multiplier = np.ones(len(days))
    for diwali in DIWALI.values():
        days_after = days_since(days, diwali)
        ramp = np.exp(-((days_after + 5) / 8.0) ** 2) * ((days_after >= -30) & (days_after <= 1))
        multiplier += amplitude * ramp
        multiplier *= np.where((days_after >= 2) & (days_after <= 9), 0.82, 1.0)
    return multiplier


def is_festive_rush(days: pd.DatetimeIndex) -> np.ndarray:
    """Days when couriers are overloaded: around Diwali and during the big sale."""
    rush = np.zeros(len(days), bool)
    for diwali in DIWALI.values():
        days_after = days_since(days, diwali)
        rush |= (days_after >= -20) & (days_after <= 3)
    for start, end in BIG_SALE.values():
        rush |= (days >= start) & (days <= pd.Timestamp(end) + pd.Timedelta(days=5))
    return rush


def is_wedding_season(days: pd.DatetimeIndex) -> np.ndarray:
    """15 November to 15 February."""
    month_day = days.month * 100 + days.day
    return np.asarray((month_day >= 1115) | (month_day <= 215))


def make_vendors(cfg, categories, rng):
    n_vendors = cfg["n_vendors"]
    zone = rng.choice(5, size=n_vendors, p=VENDOR_ZONE_SHARE)
    vendors = pd.DataFrame({
        "vendor_id": [f"{cfg['id_prefix']}V{100 + i}" for i in range(n_vendors)],
        "vendor_name": [f"{rng.choice(VENDOR_NAME_STARTS)} {rng.choice(VENDOR_NAME_ENDS)}"
                        for _ in range(n_vendors)],
        "warehouse_zone": [ZONES[z] for z in zone],
        "warehouse_city": [ZONE_HUB_CITY[ZONES[z]] for z in zone],
        "shipping_cost_per_kg": np.round(rng.uniform(28, 75, n_vendors), 2),
    })
    vendors["zone_idx"] = zone
    # Hidden behaviour (only written to _truth)
    vendors["handling_delay_mean"] = rng.uniform(0.02, 0.18, n_vendors)   # extra dispatch days (Poisson mean)
    vendors["courier_delay_p"] = rng.uniform(0.005, 0.035, n_vendors)      # chance the courier slips
    vendors["capacity_sensitivity"] = rng.uniform(0.0, 1.2, n_vendors)     # slows down in sale surges
    vendors["damage_mult"] = rng.lognormal(0, 0.35, n_vendors)            # packaging quality
    vendors["quality_mult"] = rng.lognormal(0, 0.30, n_vendors)           # sourcing quality
    vendors["pick_error_rate"] = rng.uniform(0.001, 0.006, n_vendors)     # wrong item shipped
    vendors["deteriorates_from_day"] = -1
    vendors["is_problem_vendor"] = False
    # Each vendor supplies one or two of the tenant's categories.
    vendors["categories"] = [
        list(rng.choice(categories, size=min(len(categories), rng.integers(1, 3)), replace=False))
        for _ in range(n_vendors)]
    return vendors


def assign_problem_vendors(cfg, vendors, catalog, rng):
    """Problem vendors are picked among SMALLER suppliers (as in real stores); one mid/large
    good vendor deteriorates in the last ~4 months so vendor-risk trend logic can be tested."""
    n_vendors = len(vendors)
    skus_per_vendor = np.bincount(catalog.primary_vendor_idx.values, minlength=n_vendors)
    small = np.nonzero(skus_per_vendor <= np.median(skus_per_vendor))[0]
    # Prefer small vendors that sell at least one SKU, if there are enough of them.
    if (skus_per_vendor[small] > 0).sum() >= cfg["n_bad_vendors"]:
        small = small[skus_per_vendor[small] > 0]
    bad = rng.choice(small, size=min(cfg["n_bad_vendors"], len(small)), replace=False)
    vendors.loc[bad, "handling_delay_mean"] = rng.uniform(0.7, 1.2, len(bad))
    vendors.loc[bad, "courier_delay_p"] = rng.uniform(0.07, 0.12, len(bad))
    vendors.loc[bad, "damage_mult"] = rng.uniform(2.5, 3.5, len(bad))
    vendors.loc[bad, "quality_mult"] = rng.uniform(2.0, 2.8, len(bad))
    vendors.loc[bad, "pick_error_rate"] = rng.uniform(0.008, 0.015, len(bad))
    vendors.loc[bad, "is_problem_vendor"] = True
    good = np.setdiff1d(np.arange(n_vendors), bad)
    big_good = good[skus_per_vendor[good] >= np.median(skus_per_vendor[good])]
    if len(big_good):
        vendors.loc[rng.choice(big_good), "deteriorates_from_day"] = -120   # counted back from the last day


def make_products(cfg, days, vendors, rng):
    """The catalog, including hidden per-SKU parameters that are only written to _truth."""
    n_skus, n_days = cfg["n_skus"], len(days)
    category_names = list(cfg["categories"])
    categories = rng.choice(category_names, size=n_skus, p=list(cfg["categories"].values()))
    rows = []
    for i, category in enumerate(categories):
        spec = CATEGORIES[category]
        low, high = spec["price"]
        price = indian_price(np.exp(rng.uniform(np.log(low), np.log(high))))   # log-uniform price
        rows.append(dict(
            sku_id=cfg["sku_format"].format(category=category[:3].upper(), number=cfg["first_sku_number"] + i),
            product_name=f"{rng.choice(BRANDS)} {rng.choice(spec['items'])} {rng.choice(VARIANTS)}",
            category=category,
            base_list_price=price,
            base_unit_cost=round(price * rng.uniform(*spec["cogs"]), 2),
            weight_kg=round(rng.uniform(*spec["weight"]), 3),
            elasticity=rng.uniform(*spec["elasticity"]),
            base_demand_weight=rng.lognormal(0, 0.9),
            fit_quirk=rng.lognormal(0, 0.45),
            listing_quirk=rng.lognormal(0, 0.45),
            quality_quirk=rng.lognormal(0, 0.35),
        ))
    catalog = pd.DataFrame(rows)

    # Launch day, counted from the first day of data (negative = launched before the data starts).
    launch = np.where(rng.random(n_skus) < 0.78, -rng.integers(30, 900, n_skus), rng.integers(0, n_days - 60, n_skus))
    n_cold_start = max(3, int(round(n_skus * 0.04)))   # launched in the last 8 weeks
    cold_start = rng.choice(n_skus, n_cold_start, replace=False)
    launch[cold_start] = n_days - rng.integers(10, 50, n_cold_start)
    catalog["launch_idx"] = launch

    discontinued = np.full(n_skus, NEVER)
    n_discontinued = max(1, int(n_skus * 0.05))
    discontinued_skus = rng.choice(np.where(launch < 0)[0], n_discontinued, replace=False)
    discontinued[discontinued_skus] = rng.integers(n_days // 2, n_days - 30, n_discontinued)
    catalog["discontinued_idx"] = discontinued

    # One list-price change for about half the catalog, mostly increases.
    has_price_change = rng.random(n_skus) < 0.5
    catalog["price_change_idx"] = np.where(has_price_change, rng.integers(60, n_days - 30, n_skus), NEVER)
    is_increase = rng.random(n_skus) < 0.85
    catalog["price_change_factor"] = np.where(
        has_price_change, np.where(is_increase, rng.uniform(1.04, 1.12, n_skus), rng.uniform(0.85, 0.95, n_skus)),
        1.0)

    # Each SKU gets a primary vendor for its category; about half also get a second one,
    # if another vendor sells that category.
    primary, secondary = [], []
    for category in catalog.category:
        suppliers = [j for j, supplied in enumerate(vendors.categories) if category in supplied]
        suppliers = suppliers or list(range(len(vendors)))
        main_vendor = rng.choice(suppliers)
        primary.append(main_vendor)
        others = [j for j in suppliers if j != main_vendor]
        secondary.append(rng.choice(others) if others and rng.random() < 0.5 else -1)
    catalog["primary_vendor_idx"], catalog["secondary_vendor_idx"] = primary, secondary
    return catalog


def simulate_prices(catalog, days, events, rng):
    """Price, cost, discount and sale-traffic boost for every day (rows) and SKU (columns)."""
    n_days, n_skus = len(days), len(catalog)
    day_index = np.arange(n_days)[:, None]
    after_price_change = day_index >= catalog.price_change_idx.values[None, :]
    new_list_price = indian_price(catalog.base_list_price.values * catalog.price_change_factor.values)
    list_price = np.where(after_price_change, new_list_price, catalog.base_list_price.values)
    # After a price change, cost moves 80% as much as the list price.
    cost_factor = 1 + (catalog.price_change_factor.values - 1) * 0.8
    new_unit_cost = np.round(catalog.base_unit_cost.values * cost_factor, 2)
    unit_cost = np.where(after_price_change, new_unit_cost, catalog.base_unit_cost.values)

    discount = np.zeros((n_days, n_skus))
    traffic = np.ones((n_days, n_skus))
    for event in events:
        in_event = (days >= event["start"]) & (days <= event["end"])
        if not in_event.any():
            continue
        for sku in range(n_skus):
            category = catalog.category.iat[sku]
            if event["categories"] is not None and category not in event["categories"]:
                continue
            traffic[in_event, sku] *= event["traffic"]
            discount_options = event["discounts"].get(category, event["discounts"].get("*"))
            if discount_options and rng.random() < 0.75:  # not every SKU joins every sale
                chosen = rng.choice(discount_options)
                discount[in_event, sku] = np.maximum(discount[in_event, sku], chosen)

    lightning_deal = (rng.random((n_days, n_skus)) < 0.025) & (discount == 0)
    discount[lightning_deal] = rng.choice([0.05, 0.10], size=lightning_deal.sum())
    selling_price = np.round(list_price * (1 - discount))
    return list_price, unit_cost, discount, traffic, selling_price


def simulate_demand(cfg, catalog, days, discount, traffic, scale, rng):
    """Number of order lines each SKU gets on each day (rows = days, columns = SKUs)."""
    n_days = len(days)
    day_index = np.arange(n_days)[:, None]

    # Seasonality per category: monthly pattern x Diwali (ramp-up, then a short lull) x wedding season.
    wedding_season = is_wedding_season(days)
    season_by_category = {}
    for category in cfg["categories"]:
        spec = CATEGORIES[category]
        category_season = daily_profile(spec["monthly"], days) * festive_multiplier(days, spec["festive_amp"])
        if spec["wedding"]:
            category_season *= np.where(wedding_season, 1.10, 1.0)
        season_by_category[category] = category_season
    season = np.stack([season_by_category[category] for category in catalog.category], axis=1)

    weekday = WEEKDAY_DEMAND[days.dayofweek.values]
    payday = np.where(days.day.values <= 5, 1.05, 1.0)  # 5% more sales on the 1st-5th of the month
    growth = (1 + cfg["growth"]) ** (np.arange(n_days) / 365.0)
    calendar = weekday * payday * growth

    # A SKU ramps up over its first weeks after launch and stops selling once discontinued.
    days_since_launch = day_index - catalog.launch_idx.values[None, :]
    lifecycle = np.where(days_since_launch < 0, 0.0, 1 / (1 + np.exp(-(days_since_launch - 12) / 4.0)))
    lifecycle *= day_index < catalog.discontinued_idx.values[None, :]

    price_effect = (1 - discount) ** catalog.elasticity.values[None, :]
    expected_lines = (catalog.base_demand_weight.values[None, :] * season * calendar[:, None]
                      * price_effect * lifecycle * traffic)
    # Scale to the target size; about 5% of lines are later lost to cancellation.
    target_lines = cfg["target_lines"] * scale / 0.95
    expected_lines *= target_lines / expected_lines.sum()

    # Negative binomial: like Poisson, but with the extra day-to-day spread that real sales show.
    dispersion = 2.5
    with np.errstate(divide="ignore", invalid="ignore"):
        success_probability = np.where(expected_lines > 0, dispersion / (dispersion + expected_lines), 1.0)
        return rng.negative_binomial(dispersion, success_probability)


def group_into_orders(lines_per_day, rng):
    """Turn daily line counts into individual lines and group each day's lines into baskets."""
    n_days = lines_per_day.shape[0]
    day_index, sku_index = np.nonzero(lines_per_day)
    count = lines_per_day[day_index, sku_index]
    day = np.repeat(day_index, count)
    sku = np.repeat(sku_index, count)
    # Shuffle within each day so a basket can hold any mix of SKUs.
    shuffled = np.lexsort((rng.random(len(day)), day))
    day, sku = day[shuffled], sku[shuffled]

    day_starts = np.searchsorted(day, np.arange(n_days + 1))
    order_of_line = np.empty(len(day), np.int64)
    n_orders = 0
    for d in range(n_days):
        start, end = day_starts[d], day_starts[d + 1]
        n_lines = end - start
        if n_lines == 0:
            continue
        # Draw one basket size per line (always enough), keep the baskets needed to cover
        # the day's lines, and shrink the last one so the total matches exactly.
        sizes = rng.choice(BASKET_SIZES, size=n_lines, p=BASKET_SIZE_SHARE)
        running_total = np.cumsum(sizes)
        last = np.searchsorted(running_total, n_lines)
        sizes = sizes[: last + 1].copy()
        sizes[-1] -= running_total[last] - n_lines
        order_of_line[start:end] = n_orders + np.repeat(np.arange(last + 1), sizes)
        n_orders += last + 1

    order_day = np.zeros(n_orders, np.int64)
    order_day[order_of_line] = day
    lines = pd.DataFrame({"day": day, "sku": sku, "order": order_of_line})
    orders = pd.DataFrame({"day": order_day})
    return lines, orders


def assign_customers(cfg, orders, is_event_day, scale, rng):
    """Create the customer base and pick who places each order.

    A new customer's first order is their signup day. Returning customers are picked in
    proportion to how active they are. Returns the customers table and each order's customer.
    """
    n_days = len(is_event_day)
    n_orders = len(orders)
    capacity = cfg["init_customers"] + n_orders
    signup = np.empty(capacity, np.int64)
    churn = np.empty(capacity, np.int64)
    segment = np.empty(capacity, np.int8)
    activity = np.empty(capacity)

    def new_customers(n, signup_day, during_sale):
        segment_share = [0.45, 0.45, 0.10] if during_sale else [0.28, 0.57, 0.15]
        new_segment = rng.choice(3, size=n, p=segment_share)
        new_signup = np.full(n, signup_day) if np.isscalar(signup_day) else signup_day
        new_churn = new_signup + rng.exponential(SEGMENT_LIFETIME_DAYS[new_segment]).astype(int)
        new_activity = rng.lognormal(SEGMENT_ACTIVITY_MU[new_segment], 0.8)
        return new_segment, new_signup, new_churn, new_activity

    # Customers who signed up before the data starts; keep those who haven't churned by day 0.
    n_initial = int(cfg["init_customers"] * max(scale, 0.2))
    new_segment, new_signup, new_churn, new_activity = new_customers(
        n_initial, -rng.integers(1, 700, n_initial), False)
    still_active = new_churn >= 0
    n_customers = int(still_active.sum())
    segment[:n_customers] = new_segment[still_active]
    signup[:n_customers] = new_signup[still_active]
    churn[:n_customers] = new_churn[still_active]
    activity[:n_customers] = new_activity[still_active]

    order_customer = np.empty(n_orders, np.int64)
    day_starts = np.searchsorted(orders.day.to_numpy(), np.arange(n_days + 1))
    for day in range(n_days):
        start, end = day_starts[day], day_starts[day + 1]
        n_day_orders = end - start
        if n_day_orders == 0:
            continue
        new_share = 0.42 if is_event_day[day] else 0.33
        is_new = rng.random(n_day_orders) < new_share
        active = np.nonzero((signup[:n_customers] <= day) & (churn[:n_customers] >= day))[0]
        if len(active) == 0:
            is_new[:] = True

        n_new = int(is_new.sum())
        if n_new:
            added = slice(n_customers, n_customers + n_new)
            segment[added], signup[added], churn[added], activity[added] = new_customers(
                n_new, day, bool(is_event_day[day]))
            order_customer[start:end][is_new] = np.arange(n_customers, n_customers + n_new)
            n_customers += n_new

        n_returning = n_day_orders - n_new
        if n_returning:
            # Deal seekers come back three times as often on sale days.
            weight = activity[active] * np.where((segment[active] == DEAL_SEEKER) & is_event_day[day], 3.0, 1.0)
            order_customer[start:end][~is_new] = rng.choice(active, size=n_returning, p=weight / weight.sum())

    segment, signup, churn, activity = (segment[:n_customers], signup[:n_customers],
                                        churn[:n_customers], activity[:n_customers])
    zone = rng.choice(5, size=n_customers, p=CUSTOMER_ZONE_SHARE)
    city_tier = rng.choice(3, size=n_customers, p=CITY_TIER_SHARE)
    state = np.array([rng.choice(ZONE_STATES[ZONES[z]]) for z in zone])
    channel = np.array([rng.choice(ACQUISITION_CHANNELS, p=CHANNEL_SHARE_BY_SEGMENT[s]) for s in segment])
    customers = pd.DataFrame({"segment": segment, "signup_day": signup, "churn_day": churn,
                              "activity": activity, "zone": zone, "city_tier": city_tier,
                              "state": state, "channel": channel})
    return customers, order_customer


def simulate_checkout(orders, customers, rng):
    """Payment method, shipping mode, and whether the order is cancelled or returned to origin (RTO)."""
    n_orders = len(orders)
    customer = orders.customer.to_numpy()
    tier = customers.city_tier.to_numpy()[customer]
    segment = customers.segment.to_numpy()[customer]

    # Cash on delivery is more common in smaller cities and among deal seekers.
    cod_chance = np.array([0.25, 0.40, 0.55])[tier] + np.where(segment == DEAL_SEEKER, 0.10, 0.0)
    is_cod = rng.random(n_orders) < cod_chance
    prepaid_method = rng.choice(["UPI", "Card", "NetBanking", "Wallet"], size=n_orders,
                                p=[0.60, 0.28, 0.07, 0.05])
    payment = np.where(is_cod, "COD", prepaid_method)
    express = rng.random(n_orders) < np.array([0.15, 0.07, 0.03])[tier]
    cancelled = rng.random(n_orders) < (0.025 + 0.02 * is_cod + 0.01 * (segment == DEAL_SEEKER))
    # RTO: the customer refuses the parcel at the door, mostly with cash on delivery.
    rto_chance = np.where(is_cod, 0.05 + 0.04 * (tier == 2), 0.008)
    rto = (~cancelled) & (rng.random(n_orders) < rto_chance)
    return pd.DataFrame({"is_cod": is_cod, "payment": payment, "express": express,
                         "cancelled": cancelled, "rto": rto})


def choose_quantity_and_vendor(lines, catalog, categories, rng):
    """Units per line (by category) and which vendor ships it (usually the primary one)."""
    n_lines = len(lines)
    sku = lines.sku.to_numpy()
    category = catalog.category.values[sku]
    quantity = np.empty(n_lines, np.int64)
    for name in categories:
        in_category = category == name
        quantity[in_category] = rng.choice([1, 2, 3, 4], size=in_category.sum(), p=CATEGORIES[name]["qty_p"])
    secondary = catalog.secondary_vendor_idx.values[sku]
    use_secondary = (secondary >= 0) & (rng.random(n_lines) < 0.18)
    vendor = np.where(use_secondary, secondary, catalog.primary_vendor_idx.values[sku])
    return pd.DataFrame({"category": category, "quantity": quantity, "vendor": vendor})


def price_lines(lines, catalog, list_price, discount, selling_price, unit_cost):
    """Each line's price and cost on the day it was ordered."""
    day, sku = lines.day.to_numpy(), lines.sku.to_numpy()
    return pd.DataFrame({"list_price": list_price[day, sku], "discount_rate": discount[day, sku],
                         "selling_price": selling_price[day, sku], "unit_cost": unit_cost[day, sku],
                         "weight_kg": catalog.weight_kg.values[sku]})


def simulate_delivery(lines, orders, customers, vendors, days, rng):
    """Ship, promise and delivery days for each line, and where it stands on the last day."""
    n_lines, n_days = len(lines), len(days)
    day = lines.day.to_numpy()
    order = lines.order.to_numpy()
    vendor = lines.vendor.to_numpy()
    weight = lines.weight_kg.to_numpy()
    quantity = lines.quantity.to_numpy()
    customer = orders.customer.to_numpy()[order]
    customer_zone = customers.zone.to_numpy()[customer]
    tier = customers.city_tier.to_numpy()[customer]
    vendor_zone = vendors.zone_idx.values[vendor]
    express = orders.express.to_numpy()[order]

    route_days = ROUTE_DAYS[vendor_zone, customer_zone]
    standard_transit = np.where(express, np.maximum(1, route_days - 1), route_days)
    promised_days = 1 + standard_transit + TIER_EXTRA_DAYS[tier] + np.where(express, 0, 1)

    # Vendors take longer to dispatch when daily volume surges above normal.
    volume = np.bincount(day, minlength=n_days).astype(float)
    surge = np.maximum(0, volume / np.median(volume) - 1)[day]
    handling_mean = vendors.handling_delay_mean.values[vendor] * (
        1 + vendors.capacity_sensitivity.values[vendor] * surge)
    deteriorates_from = vendors.deteriorates_from_day.values[vendor]
    has_deteriorated = (deteriorates_from != -1) & (day >= n_days + deteriorates_from)
    handling_mean = np.where(has_deteriorated, handling_mean * 2.5 + 0.3, handling_mean)
    handling_days = 1 + rng.poisson(handling_mean)

    # Delays in transit, each with its own cause.
    jitter = rng.choice([-1, 0, 1], size=n_lines, p=[0.25, 0.70, 0.05])
    courier_slip_chance = vendors.courier_delay_p.values[vendor] * np.where(has_deteriorated, 2, 1)
    courier_delay = (rng.random(n_lines) < courier_slip_chance) * (1 + rng.poisson(0.8, n_lines))
    month = days.month.values[day]
    in_monsoon = (month >= 7) & (month <= 9)
    monsoon_delay = (in_monsoon & (rng.random(n_lines) < MONSOON_DELAY_CHANCE[customer_zone])) \
        * rng.integers(1, 4, n_lines)
    festive_delay = (is_festive_rush(days)[day] & (rng.random(n_lines) < 0.07)) * rng.integers(1, 3, n_lines)
    heavy_delay = ((weight * quantity > 5) & (rng.random(n_lines) < 0.20)).astype(int)
    last_mile_delay = (rng.random(n_lines) < LAST_MILE_SLIP_CHANCE[customer_zone] + 0.04 * (tier == 2)) \
        * rng.integers(1, 3, n_lines)
    transit_days = (np.maximum(1, standard_transit + TIER_EXTRA_DAYS[tier] + jitter)
                    + courier_delay + monsoon_delay + festive_delay + heavy_delay + last_mile_delay)

    ship_day = day + handling_days
    deliver_day = ship_day + transit_days
    promised_day = day + promised_days

    # Where each line stands on the last day of data.
    last_day = n_days - 1
    cancelled = orders.cancelled.to_numpy()[order]
    rto = orders.rto.to_numpy()[order]
    processing = (~cancelled) & (ship_day > last_day)
    in_transit = (~cancelled) & (~processing) & (~rto) & (deliver_day > last_day)
    delivered = (~cancelled) & (~rto) & (deliver_day <= last_day)
    rto_shipped = rto & (ship_day <= last_day)   # an RTO only costs shipping once the parcel has left
    return pd.DataFrame({"ship_day": ship_day, "deliver_day": deliver_day, "promised_day": promised_day,
                         "delay": deliver_day - promised_day, "cancelled": cancelled, "rto": rto,
                         "processing": processing, "in_transit": in_transit, "delivered": delivered,
                         "rto_shipped": rto_shipped})


def simulate_returns(lines, orders, customers, vendors, catalog, n_days, rng):
    """Which delivered lines come back, why, when, and how many units.

    Each return reason has its own cause (size, quality, packaging, late delivery ...).
    Returns that happen after the last day are not known yet ("censored").
    """
    n_lines = len(lines)
    sku = lines.sku.to_numpy()
    vendor = lines.vendor.to_numpy()
    order = lines.order.to_numpy()
    category = lines.category.to_numpy()
    quantity = lines.quantity.to_numpy()
    weight = lines.weight_kg.to_numpy()
    discount = lines.discount_rate.to_numpy()
    delay = lines.delay.to_numpy()
    delivered = lines.delivered.to_numpy()
    customer = orders.customer.to_numpy()[order]
    segment = customers.segment.to_numpy()[customer]
    is_cod = orders.is_cod.to_numpy()[order]

    chance = np.zeros((n_lines, len(RETURN_REASONS)))
    reason_column = {reason: i for i, reason in enumerate(RETURN_REASONS)}
    for name, spec in CATEGORIES.items():
        in_category = category == name
        for reason, base_rate in spec["returns"].items():
            chance[in_category, reason_column[reason]] = base_rate
    chance[:, reason_column["changed_mind"]] *= (np.array([1.6, 1.0, 0.6])[segment]
                                                 * np.where(is_cod, 1.3, 1.0) * (1 + 1.2 * discount))
    # "Bracketing": ordering several sizes of the same item and sending back the ones that don't fit.
    bracketing = (quantity > 1) & np.isin(category, ["apparel", "sports"])
    chance[:, reason_column["size_fit"]] *= (catalog.fit_quirk.values[sku] * np.where(bracketing, 1.8, 1.0)
                                             * np.where(segment == LOYAL, 0.8, 1.0))
    chance[:, reason_column["not_as_described"]] *= catalog.listing_quirk.values[sku]
    chance[:, reason_column["defective"]] *= catalog.quality_quirk.values[sku] * vendors.quality_mult.values[vendor]
    chance[:, reason_column["damaged"]] *= vendors.damage_mult.values[vendor] * np.where(weight * quantity > 5, 1.3, 1.0)
    chance[:, reason_column["wrong_item"]] = vendors.pick_error_rate.values[vendor]
    chance[:, reason_column["late_delivery"]] = (np.where(delay >= 2, np.minimum(0.12, 0.03 + 0.02 * (delay - 2)), 0.0)
                                                 * (category != "beauty"))
    chance = np.clip(chance, 0, 0.9)

    chance_of_any_return = 1 - np.prod(1 - chance, axis=1)
    will_return = delivered & (rng.random(n_lines) < chance_of_any_return)
    # Pick one reason per returned line, in proportion to each reason's chance.
    reason_index = np.full(n_lines, -1)
    returning = np.nonzero(will_return)[0]
    cumulative = np.cumsum(chance[returning] / chance[returning].sum(axis=1, keepdims=True), axis=1)
    reason_index[returning] = ((rng.random(len(returning))[:, None] > cumulative).sum(axis=1)
                               .clip(0, len(RETURN_REASONS) - 1))
    reason = np.array(RETURN_REASONS + [""])[reason_index]

    lag = np.zeros(n_lines, np.int64)
    for name, (low, high) in RETURN_LAG.items():
        has_reason = reason == name
        lag[has_reason] = rng.integers(low, high + 1, has_reason.sum())
    return_window = np.array([CATEGORIES[name]["window"] for name in category])
    return_day = lines.deliver_day.to_numpy() + np.minimum(lag, return_window)

    # A size return keeps the one unit that fit; damage usually affects only one unit.
    returned_quantity = np.where(will_return, quantity, 0)
    multi_unit = will_return & (quantity > 1)
    returned_quantity = np.where(multi_unit & (reason == "size_fit"), quantity - 1, returned_quantity)
    one_damaged = multi_unit & np.isin(reason, DAMAGE_REASONS) & (rng.random(n_lines) < 0.6)
    returned_quantity = np.where(one_damaged, 1, returned_quantity)

    censored = will_return & (return_day > n_days - 1)
    return pd.DataFrame({"reason": reason, "will_return": will_return, "return_day": return_day,
                         "returned_quantity": returned_quantity, "censored": censored,
                         "is_returned": will_return & ~censored})


def line_status(lines):
    """Status on the last day. Later assignments win, so cancelled beats everything."""
    status = np.full(len(lines), "delivered", dtype=object)
    status[lines.is_returned.to_numpy()] = "returned"
    status[lines.in_transit.to_numpy()] = "in_transit"
    status[lines.processing.to_numpy()] = "processing"
    status[(lines.rto & ~lines.processing).to_numpy()] = "rto"
    status[lines.cancelled.to_numpy()] = "cancelled"
    return status


def compute_money(lines, orders, customers, vendors):
    """Revenue, costs, refunds and net profit per line, as recognised on the last day."""
    order = lines.order.to_numpy()
    vendor = lines.vendor.to_numpy()
    quantity = lines.quantity.to_numpy()
    weight = lines.weight_kg.to_numpy()
    selling_price = lines.selling_price.to_numpy()
    unit_cost = lines.unit_cost.to_numpy()
    delivered = lines.delivered.to_numpy()
    delay = lines.delay.to_numpy()
    is_returned = lines.is_returned.to_numpy()
    returned_quantity = lines.returned_quantity.to_numpy()
    cancelled = lines.cancelled.to_numpy()
    rto = lines.rto.to_numpy()
    processing = lines.processing.to_numpy()
    rto_shipped = lines.rto_shipped.to_numpy()
    is_cod = orders.is_cod.to_numpy()[order]
    customer_zone = customers.zone.to_numpy()[orders.customer.to_numpy()[order]]
    vendor_zone = vendors.zone_idx.values[vendor]

    # Shipping: same zone costs the base rate, other zones 25% more, the Northeast 60% more.
    zone_multiplier = np.where(vendor_zone == customer_zone, 1.0, np.where(customer_zone == NORTHEAST, 1.6, 1.25))
    rate_per_kg = vendors.shipping_cost_per_kg.values[vendor]
    forward_shipping = np.round(rate_per_kg * np.maximum(0.5, weight * quantity) * zone_multiplier, 2)
    lines_in_order = np.bincount(order, minlength=len(orders))[order]
    gross = quantity * selling_price
    # COD: a flat 35 per order, split across its lines. Prepaid: a 2% gateway fee.
    payment_fee = np.where(is_cod, np.round(35.0 / lines_in_order, 2), np.round(0.02 * gross, 2))
    product_cost = np.round(quantity * unit_cost, 2)
    late_penalty = np.where(delivered & (delay >= 3), np.minimum(150.0, np.round(0.05 * gross)), 0.0)
    refund = np.where(is_returned, returned_quantity * selling_price, 0.0)
    reverse_shipping = np.where(
        is_returned, np.round(rate_per_kg * np.maximum(0.5, weight * returned_quantity) * zone_multiplier * 1.1, 2), 0.0)
    resaleable = np.isin(lines.reason.to_numpy(), list(RESALEABLE))
    recovered_cost = np.where(is_returned & resaleable, np.round(0.9 * returned_quantity * unit_cost, 2), 0.0)

    # Cancelled and refused (RTO) lines earn nothing and use no stock.
    no_sale = cancelled | (rto & ~processing)
    recognised_gross = np.where(no_sale, 0.0, gross)
    recognised_product_cost = np.where(no_sale, 0.0, product_cost)
    rto_shipping = np.where(rto_shipped, np.round(forward_shipping * 2.0, 2), 0.0)   # there and back
    shipping_cost = np.where(cancelled | processing, 0.0, np.where(rto_shipped, rto_shipping, forward_shipping))
    payment_fee = np.where(cancelled, 0.0, np.where(rto & ~is_cod, 0.0, payment_fee))
    net_profit = np.round(recognised_gross - refund - recognised_product_cost + recovered_cost - shipping_cost
                          - reverse_shipping - payment_fee - late_penalty, 2)
    return pd.DataFrame({"gross_revenue": np.round(recognised_gross, 2), "product_cost": recognised_product_cost,
                         "shipping_cost": shipping_cost, "payment_fee": payment_fee, "refund_amount": refund,
                         "reverse_shipping_cost": reverse_shipping, "recovered_cost": recovered_cost,
                         "late_penalty": late_penalty, "net_profit": net_profit, "line_status": line_status(lines)})


def to_date(first_day, day_index, known=True):
    """Day numbers -> 'YYYY-MM-DD' text, blank where the date is not known (all known by default)."""
    dates = (first_day + pd.to_timedelta(day_index, "D")).strftime("%Y-%m-%d")
    return pd.Series(np.where(known, dates, ""))


def to_date_or_blank(first_day, day_index):
    """Day numbers -> dates; the NEVER marker becomes a blank (and is kept out of the date maths)."""
    is_never = day_index >= NEVER
    dates = (first_day + pd.to_timedelta(np.where(is_never, 0, day_index), "D")).strftime("%Y-%m-%d")
    return np.where(is_never, "", dates)


def order_ids(cfg, n_orders):
    return np.array([f"{cfg['id_prefix']}-O{100001 + i}" for i in range(n_orders)])


def customer_ids(cfg, n_customers):
    return np.array([f"{cfg['id_prefix']}-C{200001 + i}" for i in range(n_customers)])


def build_public_tables(cfg, days, catalog, vendors, customers, orders, lines, list_price, unit_cost,
                        vendor_onboarded_days):
    """The tables a real store could export: items, orders, customers, products, prices, vendors."""
    n_days, n_lines = len(days), len(lines)
    first_day = days[0]
    order = lines.order.to_numpy()
    delivered = lines.delivered.to_numpy()
    delay = lines.delay.to_numpy()
    is_returned = lines.is_returned.to_numpy()
    cancelled = lines.cancelled.to_numpy()
    shipped = (~cancelled) & (~lines.processing.to_numpy())

    order_codes = order_ids(cfg, len(orders))
    customer_codes = customer_ids(cfg, len(customers))
    line_number = np.arange(n_lines) - np.searchsorted(order, order)   # lines are sorted by order
    items = pd.DataFrame({
        "order_id": order_codes[order],
        "order_line_id": [f"{code}-L{number + 1}" for code, number in zip(order_codes[order], line_number)],
        "sku_id": catalog.sku_id.values[lines.sku.to_numpy()],
        "vendor_id": vendors.vendor_id.values[lines.vendor.to_numpy()],
        "quantity": lines.quantity.to_numpy(),
        "list_price": lines.list_price.to_numpy(),
        "discount_rate": lines.discount_rate.to_numpy(),
        "selling_price": lines.selling_price.to_numpy(),
        "gross_revenue": lines.gross_revenue.to_numpy(),
        "unit_cost": lines.unit_cost.to_numpy(),
        "product_cost": lines.product_cost.to_numpy(),
        "shipping_cost": lines.shipping_cost.to_numpy(),
        "payment_fee": lines.payment_fee.to_numpy(),
        "order_date": to_date(first_day, lines.day.to_numpy()),
        "shipped_date": to_date(first_day, lines.ship_day.to_numpy(), shipped),
        "estimated_delivery_date": to_date(first_day, lines.promised_day.to_numpy(), ~cancelled),
        "actual_delivery_date": to_date(first_day, lines.deliver_day.to_numpy(), delivered),
        "is_late_delivery": pd.array(np.where(delivered, (delay > 0).astype(int), -1)).astype("Int64"),
        "delivery_delay_days": pd.array(np.where(delivered, delay, -999)).astype("Int64"),
        "is_returned": is_returned.astype(int),
        "returned_quantity": np.where(is_returned, lines.returned_quantity.to_numpy(), 0),
        "return_date": to_date(first_day, lines.return_day.to_numpy(), is_returned),
        "return_reason": np.where(is_returned, lines.reason.to_numpy(), ""),
        "refund_amount": lines.refund_amount.to_numpy(),
        "reverse_shipping_cost": lines.reverse_shipping_cost.to_numpy(),
        "recovered_cost": lines.recovered_cost.to_numpy(),
        "late_penalty": lines.late_penalty.to_numpy(),
        "net_profit": lines.net_profit.to_numpy(),
        "line_status": lines.line_status.to_numpy(),
    })
    # Lateness is only known once a line has been delivered.
    items.loc[~delivered, "is_late_delivery"] = pd.NA
    items.loc[~delivered, "delivery_delay_days"] = pd.NA

    # Order status: any open line keeps the whole order in transit.
    order_status = np.full(len(orders), "delivered", dtype=object)
    line_open = np.isin(lines.line_status.to_numpy(), ["in_transit", "processing"])
    order_status[np.bincount(order, weights=line_open, minlength=len(orders)) > 0] = "in_transit"
    order_status[orders.rto.to_numpy()] = "rto"
    order_status[orders.cancelled.to_numpy()] = "cancelled"
    order_customer = orders.customer.to_numpy()
    orders_table = pd.DataFrame({
        "order_id": order_codes, "customer_id": customer_codes[order_customer],
        "order_date": to_date(first_day, orders.day.to_numpy()),
        "payment_method": orders.payment.to_numpy(),
        "shipping_mode": np.where(orders.express.to_numpy(), "express", "standard"),
        "order_status": order_status,
    })

    # Only customers who placed at least one order appear in the export.
    customers_table = pd.DataFrame({
        "customer_id": customer_codes,
        "signup_date": to_date(first_day, customers.signup_day.to_numpy()),
        "region": [ZONES[z] for z in customers.zone], "state": customers.state.to_numpy(),
        "city_tier": customers.city_tier.to_numpy() + 1,
        "acquisition_channel": customers.channel.to_numpy(),
    }).iloc[np.unique(order_customer)].reset_index(drop=True)

    # The catalog shows each product's current price and cost, i.e. the values on the last day.
    final_list_price = pd.Series(list_price[-1], index=catalog.index)
    products = pd.DataFrame({
        "sku_id": catalog.sku_id, "product_name": catalog.product_name, "category": catalog.category,
        "list_price": final_list_price,
        "unit_cost": unit_cost[-1],
        "weight_kg": catalog.weight_kg, "launch_date": to_date_or_blank(first_day, catalog.launch_idx.values),
        "discontinued_date": to_date_or_blank(first_day, catalog.discontinued_idx.values),
        "primary_vendor_id": vendors.vendor_id.values[catalog.primary_vendor_idx.values],
    })
    original_prices = pd.DataFrame({
        "sku_id": catalog.sku_id,
        "effective_from": to_date_or_blank(first_day, np.minimum(catalog.launch_idx.values, 0)),
        "list_price": catalog.base_list_price, "unit_cost": catalog.base_unit_cost})
    changed = catalog.price_change_idx < n_days
    changed_prices = pd.DataFrame({
        "sku_id": catalog.sku_id[changed],
        "effective_from": to_date_or_blank(first_day, catalog.price_change_idx.values[changed]),
        "list_price": final_list_price[changed], "unit_cost": products.unit_cost[changed]})
    price_history = (pd.concat([original_prices, changed_prices])
                     .sort_values(["sku_id", "effective_from"]).reset_index(drop=True))

    vendors_table = vendors[["vendor_id", "vendor_name", "warehouse_zone", "warehouse_city",
                             "shipping_cost_per_kg"]].copy()
    onboarded = pd.Timestamp(cfg["start"]) - pd.to_timedelta(vendor_onboarded_days, "D")
    vendors_table["onboarded_date"] = onboarded.strftime("%Y-%m-%d")
    return dict(products=products, vendors=vendors_table, customers=customers_table,
                orders=orders_table, order_items=items, price_history=price_history)


def build_truth_tables(cfg, days, events, catalog, vendors, customers, orders, lines, items):
    """The generator's hidden parameters and future returns, for checking models (never app input)."""
    n_days = len(days)
    first_day = days[0]
    reason = lines.reason.to_numpy()
    will_return = lines.will_return.to_numpy()
    censored = lines.censored.to_numpy()

    products_truth = catalog[["sku_id", "category", "base_demand_weight", "elasticity", "fit_quirk",
                              "listing_quirk", "quality_quirk"]].copy()
    products_truth["is_cold_start"] = (n_days - catalog.launch_idx) < 56
    products_truth["weeks_of_history"] = (np.clip((n_days - catalog.launch_idx) / 7, 0, None)
                                          .round(1).clip(upper=n_days / 7))
    vendors_truth = vendors[["vendor_id", "handling_delay_mean", "courier_delay_p", "capacity_sensitivity",
                             "damage_mult", "quality_mult", "pick_error_rate", "is_problem_vendor"]].copy()
    vendors_truth["deteriorates_last_120_days"] = vendors.deteriorates_from_day != -1
    customers_truth = pd.DataFrame({
        "customer_id": customer_ids(cfg, len(customers)),
        "segment": np.array(SEGMENTS)[customers.segment.to_numpy()],
        "activity_rate": customers.activity.to_numpy().round(4),
        "churn_date": to_date(first_day, customers.churn_day.to_numpy()),
    }).iloc[np.unique(orders.customer.to_numpy())]

    all_return_dates = to_date(first_day, lines.return_day.to_numpy())
    censored_returns = items.loc[censored, ["order_line_id", "sku_id"]].copy()
    censored_returns["true_return_date"] = all_return_dates[censored].values
    censored_returns["true_return_reason"] = reason[censored]
    all_returns = pd.DataFrame({"order_line_id": items.order_line_id[will_return],
                                "return_reason": reason[will_return],
                                "return_date": all_return_dates[will_return],
                                "returned_quantity": lines.returned_quantity.to_numpy()[will_return],
                                "known_at_snapshot": ~censored[will_return]})
    sale_events = pd.DataFrame([{"name": event["name"], "start": event["start"], "end": event["end"],
                                 "categories": "all" if event["categories"] is None else ",".join(event["categories"]),
                                 "traffic_boost": event["traffic"]} for event in events])
    return dict(products_truth=products_truth, vendors_truth=vendors_truth, customers_truth=customers_truth,
                censored_returns=censored_returns, all_returns_incl_future=all_returns, sale_events=sale_events)


def simulate(cfg: dict, scale: float = 1.0) -> dict:
    """Simulate one store from its first to its last day and return all its tables."""
    rng = np.random.default_rng(cfg["seed"])
    days = pd.date_range(cfg["start"], cfg["end"], freq="D")
    years = sorted(set(days.year) | {days.year.min() - 1})
    categories = list(cfg["categories"])

    vendors = make_vendors(cfg, categories, rng)
    catalog = make_products(cfg, days, vendors, rng)
    assign_problem_vendors(cfg, vendors, catalog, rng)
    events = build_events(years)

    list_price, unit_cost, discount, traffic, selling_price = simulate_prices(catalog, days, events, rng)
    lines_per_day = simulate_demand(cfg, catalog, days, discount, traffic, scale, rng)
    lines, orders = group_into_orders(lines_per_day, rng)

    is_event_day = traffic.max(axis=1) > 1.05
    customers, orders["customer"] = assign_customers(cfg, orders, is_event_day, scale, rng)
    orders = orders.join(simulate_checkout(orders, customers, rng))

    lines = lines.join(choose_quantity_and_vendor(lines, catalog, categories, rng))
    lines = lines.join(price_lines(lines, catalog, list_price, discount, selling_price, unit_cost))
    lines = lines.join(simulate_delivery(lines, orders, customers, vendors, days, rng))
    lines = lines.join(simulate_returns(lines, orders, customers, vendors, catalog, len(days), rng))
    lines = lines.join(compute_money(lines, orders, customers, vendors))

    # The last random draw: when each vendor joined, before the data starts.
    vendor_onboarded_days = rng.integers(60, 1500, len(vendors))

    tables = build_public_tables(cfg, days, catalog, vendors, customers, orders, lines, list_price, unit_cost,
                                 vendor_onboarded_days)
    tables["truth"] = build_truth_tables(cfg, days, events, catalog, vendors, customers, orders, lines,
                                         tables["order_items"])
    tables["cfg"] = cfg
    return tables


def export_full(sim, out: Path):
    for name in ("products", "vendors", "customers", "orders", "order_items"):
        sim[name].to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    sim["price_history"].to_csv(out / "product_price_history.csv", index=False, lineterminator="\n")


def export_sales_export(sim, out: Path, rng):
    """Tenant B: one denormalized, messy export. No vendors, costs, customers or return labels.
    NOTE: UnitPrice here is the PRE-discount MRP (list price), Disc_Percent is the discount.
    That ambiguity is deliberate: a mapping agent must ask the user to confirm it."""
    items = sim["order_items"]
    orders = sim["orders"].set_index("order_id")
    customer_state = sim["customers"].set_index("customer_id").state
    product_names = sim["products"].set_index("sku_id").product_name
    n_rows = len(items)

    # Mixed date formats: mostly dd/mm/yyyy, some ISO, some dd-Mon-yyyy.
    order_date = pd.to_datetime(items.order_date)
    date_format = rng.choice(3, n_rows, p=[0.80, 0.12, 0.08])
    order_date_text = np.where(date_format == 0, order_date.dt.strftime("%d/%m/%Y"),
                               np.where(date_format == 1, order_date.dt.strftime("%Y-%m-%d"),
                                        order_date.dt.strftime("%d-%b-%Y")))
    list_price = items.list_price.values
    price_text = np.where(rng.random(n_rows) < 0.15,
                          [f"₹{price:,.2f}" for price in list_price], [f"{price:.2f}" for price in list_price])
    discount = items.discount_rate.values
    discount_text = np.where(rng.random(n_rows) < 0.30,
                             [f"{round(rate * 100)}%" for rate in discount], [f"{rate:g}" for rate in discount])
    status_spellings = {
        "delivered": ["Delivered", "delivered", "DELIVERED ", "Delivered"],
        "returned": ["Delivered", "delivered", "Delivered", "Delivered"],  # returns are not tracked here
        "cancelled": ["Cancelled", "cancelled", "CANCELLED", "Canceled"],
        "rto": ["RTO", "Returned to Origin", "RTO", "rto"],
        "in_transit": ["In Transit", "Shipped", "in transit", "Out for Delivery"],
        "processing": ["Confirmed", "Processing", "Confirmed", "confirmed"]}
    status = [status_spellings[status][rng.integers(4)] for status in items.line_status]
    export = pd.DataFrame({
        "order_id": items.order_id, "OrderDate": order_date_text, "ProductCode": items.sku_id,
        "ProductName": product_names.reindex(items.sku_id).values, "Qty": items.quantity.astype(str),
        "UnitPrice": price_text, "Disc_Percent": discount_text,
        "ShipState": customer_state.reindex(orders.customer_id.reindex(items.order_id).values).values,
        "ETA": items.estimated_delivery_date, "DeliveredOn": items.actual_delivery_date, "Status": status,
    })

    # Typical export problems: messy or blank product codes, zero quantities, missing states, duplicate rows.
    roll = rng.random(n_rows)
    messy_code = roll < 0.02
    export.loc[messy_code, "ProductCode"] = export.loc[messy_code, "ProductCode"].str.lower() + " "
    export.loc[(roll >= 0.02) & (roll < 0.023), "ProductCode"] = ""
    export.loc[(roll >= 0.023) & (roll < 0.025), "Qty"] = "0"
    export.loc[(roll >= 0.025) & (roll < 0.028), "ShipState"] = ""
    duplicates = export.sample(frac=0.01, random_state=int(rng.integers(1e9)))
    export = pd.concat([export, duplicates]).sort_index(kind="stable").reset_index(drop=True)
    export.to_csv(out / "sales_export.csv", index=False, lineterminator="\n", encoding="utf-8-sig")


def export_orders_minimal(sim, out: Path):
    """Tenant C: POS-style. One row per sale line, returns recorded as NEGATIVE units on the
    return date. No order id, no customers, no vendors, no delivery dates, no costs.
    Cancelled and RTO lines never appear (they were never a sale)."""
    items = sim["order_items"]
    sold = items[~items.line_status.isin(["cancelled", "rto"])]
    sales = pd.DataFrame({"date": sold.order_date, "item_id": sold.sku_id, "units": sold.quantity,
                          "price": sold.selling_price})
    returned = items[items.is_returned == 1]
    returns = pd.DataFrame({"date": returned.return_date, "item_id": returned.sku_id,
                            "units": -returned.returned_quantity, "price": returned.selling_price})
    pd.concat([sales, returns]).sort_values("date", kind="stable").to_csv(out / "orders_minimal.csv", index=False, lineterminator="\n")


def write_calendar(out: Path):
    rows = []
    for year in (2024, 2025, 2026, 2027):
        for event in build_events([year]):
            rows.append(dict(event=event["name"], start_date=event["start"], end_date=event["end"],
                             categories="all" if event["categories"] is None else ",".join(event["categories"]),
                             type="sale", date_is_approximate=event["name"] != "Holi Sale"))
    for date in DIWALI.values():
        rows.append(dict(event="Diwali", start_date=date, end_date=date, categories="all", type="festival",
                         date_is_approximate=False))
    for date in NAVRATRI_START.values():
        rows.append(dict(event="Navratri begins", start_date=date, end_date=date, categories="all",
                         type="festival", date_is_approximate=False))
    for date in HOLI.values():
        rows.append(dict(event="Holi", start_date=date, end_date=date, categories="apparel,beauty",
                         type="festival", date_is_approximate=False))
    calendar = pd.DataFrame(rows).drop_duplicates().sort_values("start_date")
    calendar.to_csv(out / "calendar_india_events.csv", index=False, lineterminator="\n")


def summarize(sim) -> dict:
    items, orders = sim["order_items"], sim["orders"]
    delivered = items[items.actual_delivery_date != ""]
    delivered_or_returned = items[items.line_status.isin(["delivered", "returned"])]
    return {
        "store": sim["cfg"]["name"], "date_range": [sim["cfg"]["start"], sim["cfg"]["end"]],
        "skus": len(sim["products"]), "vendors": len(sim["vendors"]),
        "customers": len(sim["customers"]), "orders": len(orders), "order_lines": len(items),
        "lines_per_order": round(len(items) / len(orders), 3),
        "late_delivery_rate": round(float(delivered.is_late_delivery.astype(float).mean()), 4),
        "return_rate_delivered": round(float(delivered_or_returned.is_returned.mean()), 4),
        "cancel_rate_orders": round(float((orders.order_status == "cancelled").mean()), 4),
        "rto_rate_orders": round(float((orders.order_status == "rto").mean()), 4),
        "net_margin": round(float(items.net_profit.sum() / items.gross_revenue.sum()), 4),
        "returns_censored_at_snapshot": int(len(sim["truth"]["censored_returns"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tenants", nargs="+", default=["A", "B", "C"], choices=list(TENANTS))
    parser.add_argument("--scale", type=float, default=1.0, help="multiply dataset size (e.g. 0.2 for quick tests)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_calendar(out)

    summary = {}
    for tenant in args.tenants:
        cfg = TENANTS[tenant]
        sim = simulate(cfg, args.scale)
        tenant_dir = out / cfg["folder"]
        (tenant_dir / "_truth").mkdir(parents=True, exist_ok=True)
        export_rng = np.random.default_rng(cfg["seed"] + 7)
        if cfg["export"] == "full":
            export_full(sim, tenant_dir)
        elif cfg["export"] == "sales_export":
            export_sales_export(sim, tenant_dir, export_rng)
        else:
            export_orders_minimal(sim, tenant_dir)
        # _truth: the generator's hidden parameters, plus the clean full-schema version of this tenant
        for name, table in sim["truth"].items():
            table.to_csv(tenant_dir / "_truth" / f"{name}.csv", index=False, lineterminator="\n")
        if cfg["export"] != "full":
            for name in ("products", "vendors", "customers", "orders", "order_items"):
                sim[name].to_csv(tenant_dir / "_truth" / f"clean_{name}.csv", index=False, lineterminator="\n")
        summary[cfg["folder"]] = summarize(sim)
        print(f"[{tenant}] {cfg['folder']}: {json.dumps(summary[cfg['folder']])}")
    (out / "generation_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
