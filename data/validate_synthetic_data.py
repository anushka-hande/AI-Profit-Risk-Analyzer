#!/usr/bin/env python3
"""
Validate a dataset produced by generate_synthetic_data.py.

Checks integrity (keys, arithmetic, no future information), realism (rates inside target
ranges), and that the signals each model needs are actually present (festive uplift, price
elasticity, late delivery driven by more than the vendor, vendor problems visible in returns).

Usage:  python data/validate_synthetic_data.py                # checks data/synthetic_data
        python data/validate_synthetic_data.py --data ./tmp
Exit code 1 if any check fails.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The dataset lives next to this script, so the default works from any folder.
DEFAULT_DATA_DIR = Path(__file__).parent / "synthetic_data"

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {detail}" if detail else ""))


def in_range(name, value, lo, hi, fmt="{:.3f}"):
    check(name, lo <= value <= hi, f"{fmt.format(value)} (target {lo}-{hi})")


def full_schema_checks(folder: Path, label: str, file_prefix=""):
    """Checks on a full normalized tenant (A, or the clean truth copy of B/C)."""

    def read_table(name):
        return pd.read_csv(folder / f"{file_prefix}{name}.csv", keep_default_na=False, na_values=[""])

    items = read_table("order_items")
    orders = read_table("orders")
    products = read_table("products")
    vendors = read_table("vendors")
    customers = read_table("customers")
    snapshot = pd.to_datetime(items.order_date).max()
    print(f"\n== {label}: {len(items):,} lines, {len(orders):,} orders, {len(products)} SKUs, "
          f"{len(vendors)} vendors, {len(customers):,} customers, snapshot {snapshot.date()}")

    # Integrity
    check("FK: sku/vendor/order/customer all resolve",
          items.sku_id.isin(products.sku_id).all()
          and items.vendor_id.isin(vendors.vendor_id).all()
          and items.order_id.isin(orders.order_id).all()
          and orders.customer_id.isin(customers.customer_id).all())
    check("order_line_id unique", items.order_line_id.is_unique)
    recomputed_profit = (items.gross_revenue - items.refund_amount - items.product_cost
                         + items.recovered_cost - items.shipping_cost - items.reverse_shipping_cost
                         - items.payment_fee - items.late_penalty)
    check("net_profit reconciles from its components",
          np.allclose(recomputed_profit, items.net_profit, atol=0.02))
    delivered_lines = items[items.line_status.isin(["delivered", "returned"])]
    check("selling_price = round(list_price x (1-discount))",
          np.allclose(items.selling_price, np.round(items.list_price * (1 - items.discount_rate)), atol=0.51))
    check("no delivery or return dated after snapshot",
          (pd.to_datetime(items.actual_delivery_date).dropna() <= snapshot).all()
          and (pd.to_datetime(items.return_date).dropna() <= snapshot).all())
    arrived_late = (pd.to_datetime(delivered_lines.actual_delivery_date)
                    > pd.to_datetime(delivered_lines.estimated_delivery_date))
    check("is_late_delivery == (actual > estimated)",
          (arrived_late.astype(int) == delivered_lines.is_late_delivery).all())
    hidden_columns = {"base_demand_weight", "elasticity", "avg_daily_demand", "base_return_rate",
                      "is_cold_start", "reliability_score", "handling_delay_mean", "segment"}
    public_columns = set(products.columns) | set(vendors.columns) | set(customers.columns)
    leaked = hidden_columns & public_columns
    check("no generator parameters leak into public files", not leaked, str(leaked) or "")

    # Realism
    in_range("late delivery rate (delivered lines)", delivered_lines.is_late_delivery.mean(), 0.07, 0.13)
    in_range("return rate (delivered lines)", delivered_lines.is_returned.mean(), 0.06, 0.16)
    lines_with_category = delivered_lines.merge(products[["sku_id", "category"]], on="sku_id")
    return_rate_targets = {"apparel": (0.14, 0.26), "beauty": (0.02, 0.06), "electronics": (0.05, 0.10),
                           "home": (0.04, 0.09), "sports": (0.05, 0.11)}
    for category, rate in lines_with_category.groupby("category").is_returned.mean().items():
        in_range(f"return rate {category}", rate, *return_rate_targets[category])
    reason = lines_with_category.return_reason
    category = lines_with_category.category
    check("return reasons fit the category (no allergy outside beauty, no size_fit outside apparel/sports)",
          not ((reason == "allergy_reaction") & (category != "beauty")).any()
          and not ((reason == "size_fit") & ~category.isin(["apparel", "sports"])).any())
    returned_lines = items[items.is_returned == 1]
    in_range("returned lines that lose money", (returned_lines.net_profit < 0).mean(), 0.75, 1.0)
    in_range("net margin on recognised revenue", items.net_profit.sum() / items.gross_revenue.sum(), 0.08, 0.40)
    in_range("cancelled order share", (orders.order_status == "cancelled").mean(), 0.02, 0.07)
    in_range("RTO order share", (orders.order_status == "rto").mean(), 0.01, 0.06)
    lines_per_order = items.groupby("order_id").size()
    in_range("orders with 2+ lines", (lines_per_order > 1).mean(), 0.15, 0.40)
    orders_per_customer = orders.groupby("customer_id").size()
    in_range("one-time customers", (orders_per_customer == 1).mean(), 0.40, 0.80)
    in_range("COD share of orders", (orders.payment_method == "COD").mean(), 0.25, 0.55)

    # Signals each model needs
    items["order_day"] = pd.to_datetime(items.order_date)
    weeks_of_history = (snapshot - items.groupby("sku_id").order_day.min()).dt.days / 7
    n_cold_start = (weeks_of_history < 8).sum()
    check("true cold-start SKUs exist (< 8 weeks of history)", n_cold_start >= 2, f"{n_cold_start} SKUs")

    daily_units = items.groupby("order_day").quantity.sum()
    for diwali in [pd.Timestamp(day) for day in ("2024-11-01", "2025-10-21", "2026-11-08")]:
        days_before = (diwali - daily_units.index).days
        pre_festival = daily_units[(days_before > 0) & (days_before <= 12)]
        two_months_earlier = daily_units[(days_before > 45) & (days_before <= 75)]
        if len(pre_festival) >= 10 and len(two_months_earlier) >= 20:
            in_range(f"pre-Diwali uplift {diwali.year} (vs ~2 months earlier)",
                     pre_festival.mean() / two_months_earlier.mean(), 1.25, 3.5)

    units_per_sku_day = items.groupby(["sku_id", "order_day", "discount_rate"]).quantity.sum().reset_index()
    avg_units = units_per_sku_day.groupby(units_per_sku_day.discount_rate >= 0.2).quantity.mean()
    deep, shallow = avg_units.get(True, 0), avg_units.get(False, 1)
    check("deep discounts sell more units per SKU-day (price elasticity)",
          deep > shallow * 1.2, f"{deep:.2f} vs {avg_units.get(False, 0):.2f}")

    monthly_units = items.groupby(items.order_day.dt.to_period("M")).quantity.sum()
    # The first month and an unfinished last month are partial, so they would distort growth.
    last_month_unfinished = monthly_units.index[-1].end_time.normalize() > snapshot
    monthly_units = monthly_units.iloc[1:-1] if last_month_unfinished else monthly_units.iloc[1:]
    month_pairs = [(month, month + 12) for month in monthly_units.index if (month + 12) in monthly_units.index]
    if month_pairs:
        growth = (sum(monthly_units[later] for _, later in month_pairs)
                  / sum(monthly_units[earlier] for earlier, _ in month_pairs))
        in_range(f"year-over-year growth on {len(month_pairs)} matching months", growth, 1.05, 1.6, "{:.2f}x")

    # Late delivery depends on more than the vendor
    lines_with_context = (delivered_lines
                          .merge(orders[["order_id", "shipping_mode", "customer_id"]], on="order_id")
                          .merge(customers[["customer_id", "region", "city_tier"]], on="customer_id"))
    is_late = lines_with_context.is_late_delivery
    in_monsoon = pd.to_datetime(lines_with_context.order_date).dt.month.isin([7, 8, 9])
    in_range("late: monsoon (Jul-Sep) vs rest", is_late[in_monsoon].mean() / is_late[~in_monsoon].mean(),
             1.15, 3.0, "{:.2f}x")
    shipping_mode = lines_with_context.shipping_mode
    in_range("late: express vs standard",
             is_late[shipping_mode == "express"].mean() / is_late[shipping_mode == "standard"].mean(),
             1.3, 4.0, "{:.2f}x")
    late_by_region = lines_with_context.groupby("region").is_late_delivery.mean()
    in_range("late: worst region / best region", late_by_region.max() / late_by_region.min(), 1.3, 5.0, "{:.2f}x")
    late_by_vendor = lines_with_context.groupby("vendor_id").is_late_delivery.mean()
    in_range("late: worst vendor / best vendor", late_by_vendor.max() / max(late_by_vendor.min(), 1e-3),
             2.0, 30.0, "{:.1f}x")

    # Vendor risk signals beyond lateness, checked against the hidden truth
    truth_file = folder / "_truth" / "vendors_truth.csv"
    if truth_file.exists():
        vendor_truth = pd.read_csv(truth_file)
        damage_returns = delivered_lines.return_reason.isin(["damaged", "defective", "wrong_item"])
        damage_rate_by_vendor = damage_returns.groupby(delivered_lines.vendor_id).mean()
        vendor_stats = (pd.DataFrame({"late": late_by_vendor, "damage": damage_rate_by_vendor})
                        .join(vendor_truth.set_index("vendor_id")))
        problem = vendor_stats[vendor_stats.is_problem_vendor]
        normal = vendor_stats[~vendor_stats.is_problem_vendor]
        check("problem vendors have higher late rate", problem.late.mean() > 1.5 * normal.late.mean(),
              f"{problem.late.mean():.3f} vs {normal.late.mean():.3f}")
        check("problem vendors have more damaged/defective returns",
              problem.damage.mean() > 1.3 * normal.damage.mean(),
              f"{problem.damage.mean():.4f} vs {normal.damage.mean():.4f}")

        deteriorating = vendor_truth[vendor_truth.deteriorates_last_120_days].vendor_id
        if len(deteriorating):
            vendor_lines = lines_with_context[lines_with_context.vendor_id == deteriorating.iloc[0]]
            is_recent = pd.to_datetime(vendor_lines.order_date) >= snapshot - pd.Timedelta(days=120)
            recent = vendor_lines[is_recent].is_late_delivery.mean()
            before = vendor_lines[~is_recent].is_late_delivery.mean()
            check("deteriorating vendor visible in recent late rate", recent > 2 * before,
                  f"{recent:.3f} vs {before:.3f}")
    return set(products.sku_id)


def tenant_b_checks(folder: Path):
    print(f"\n== Tenant B raw export: {folder / 'sales_export.csv'}")
    export = pd.read_csv(folder / "sales_export.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    check("single denormalized file with expected headers",
          list(export.columns) == ["order_id", "OrderDate", "ProductCode", "ProductName", "Qty", "UnitPrice",
                                   "Disc_Percent", "ShipState", "ETA", "DeliveredOn", "Status"])
    check("no vendor / cost / return columns (partial schema)",
          not any(word in " ".join(export.columns).lower() for word in ("vendor", "cost", "return")))
    dd_mm = export.OrderDate.str.match(r"^\d{2}/\d{2}/\d{4}$").mean()
    iso = export.OrderDate.str.match(r"^\d{4}-\d{2}-\d{2}$").mean()
    dd_mon = export.OrderDate.str.match(r"^\d{2}-[A-Za-z]{3}-\d{4}$").mean()
    check("mixed date formats present", min(dd_mm, iso, dd_mon) > 0.02 and abs(dd_mm + iso + dd_mon - 1) < 1e-9,
          f"dd/mm {dd_mm:.2f}, iso {iso:.2f}, dd-Mon {dd_mon:.2f}")
    check("currency-formatted prices present (₹1,299.00)", export.UnitPrice.str.contains("₹").mean() > 0.05)
    check("discounts mix fractions and percent strings", export.Disc_Percent.str.endswith("%").mean() > 0.1)
    n_duplicates = export.duplicated().sum()
    check("exact duplicate rows present", n_duplicates > 0, f"{n_duplicates} rows")
    check("blank / dirty product codes present",
          ((export.ProductCode == "") | export.ProductCode.str.endswith(" ")).sum() > 0)
    check("multi-line orders share an order_id", export.order_id.duplicated().mean() > 0.2)
    n_labels = export.Status.nunique()
    check("inconsistent status labels", n_labels > 6, f"{n_labels} distinct labels")
    return set(export.ProductCode.str.strip().str.upper()) - {""}


def tenant_c_checks(folder: Path):
    print(f"\n== Tenant C raw export: {folder / 'orders_minimal.csv'}")
    sales = pd.read_csv(folder / "orders_minimal.csv")
    check("minimal headers only", list(sales.columns) == ["date", "item_id", "units", "price"])
    check("returns appear as negative units", (sales.units < 0).any(), f"{(sales.units < 0).sum()} return rows")
    dates = pd.to_datetime(sales.date)
    in_range("weeks of history", (dates.max() - dates.min()).days / 7, 40, 60, "{:.0f}")
    return set(sales.item_id)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows defaults to cp1252, which has no ₹ sign
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA_DIR)
    root = Path(parser.parse_args().data)

    skus = {}
    if (root / "tenant_A_full").exists():
        skus["A"] = full_schema_checks(root / "tenant_A_full", "Tenant A (UrbanCart)")
    if (root / "tenant_B_partial").exists():
        skus["B"] = tenant_b_checks(root / "tenant_B_partial")
        full_schema_checks(root / "tenant_B_partial", "Tenant B clean truth (StyleKart)", "_truth/clean_")
    if (root / "tenant_C_minimal").exists():
        skus["C"] = tenant_c_checks(root / "tenant_C_minimal")
        full_schema_checks(root / "tenant_C_minimal", "Tenant C clean truth (HomeNest)", "_truth/clean_")

    if len(skus) > 1:
        print("\n== Cross-tenant")
        tenants = list(skus)
        overlap = sum(len(skus[a] & skus[b]) for i, a in enumerate(tenants) for b in tenants[i + 1:])
        check("tenants are independent (no shared SKU ids)", overlap == 0, f"{overlap} shared")

    if not RESULTS:
        sys.exit(f"No tenant folders found in {root}")
    n_failed = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_failed}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
