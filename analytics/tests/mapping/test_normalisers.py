import re
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from analytics.mapping.normalisers import NORMALISERS, Unreadable, normalise

DATA = Path(__file__).resolve().parents[3] / "data" / "synthetic_data"


def distinct_values(path, column):
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", usecols=[column])
    return set(table[column])


@pytest.fixture(scope="module")
def b_file():
    return DATA / "tenant_B_partial" / "sales_export.csv"


@pytest.fixture(scope="module")
def c_file():
    return DATA / "tenant_C_minimal" / "orders_minimal.csv"


@pytest.mark.parametrize("name", NORMALISERS)
def test_a_blank_cell_becomes_none_whatever_the_normaliser(name):
    assert normalise(name, "  ") is None


@pytest.mark.parametrize("text, options, expected", [
    ("01/04/2025", {"day_first": True}, date(2025, 4, 1)),
    ("04/01/2025", {"day_first": False}, date(2025, 4, 1)),
    ("2025-04-01", {}, date(2025, 4, 1)),
    ("2025-04-01 00:00:00", {}, date(2025, 4, 1)),
    ("01-Apr-2025", {}, date(2025, 4, 1)),
    ("13/04/2025", {}, date(2025, 4, 13)),
    ("45748", {"excel_serial": True}, date(2025, 4, 1)),
    # Amazon writes UTC: 20:30 UTC on 1 April is 02:00 on 2 April in India.
    ("2025-04-01T20:30:00+00:00", {}, date(2025, 4, 2)),
    ("2025-04-01T20:30:00Z", {}, date(2025, 4, 2)),
    ("2025-04-01T20:30:00+05:30", {}, date(2025, 4, 1)),
])
def test_date_multi(text, options, expected):
    assert normalise("date_multi", text, **options) == expected


@pytest.mark.parametrize("text, options", [
    ("01/04/2025", {}),  # day or month first? Only the owner's answer can say.
    ("31/02/2025", {"day_first": True}),
    ("tomorrow", {}),
    ("45748", {}),  # a plain number is only a date in a column known to hold Excel serials
])
def test_date_multi_refuses_what_it_cannot_read(text, options):
    with pytest.raises(Unreadable):
        normalise("date_multi", text, **options)


@pytest.mark.parametrize("text, expected", [
    ("₹1,299.00", "1299.00"), ("1299", "1299.00"), ("1,299", "1299.00"),
    ("₹1,29,999", "129999.00"), ("Rs. 499/-", "499.00"), ("349.0", "349.00"),
])
def test_money_inr(text, expected):
    assert normalise("money_inr", text) == Decimal(expected)


@pytest.mark.parametrize("text", ["12,34", "1,2345", "1,2,3"])
def test_money_refuses_commas_that_are_not_thousands(text):
    # "12,34" is 12.34 in a European export; reading it as 1234 would be 100 times too much.
    with pytest.raises(Unreadable):
        normalise("money_inr", text)


@pytest.mark.parametrize("text, fractions, expected", [
    ("20%", True, "0.20"), ("0.2", True, "0.20"), ("0", True, "0"),
    ("20", False, "0.20"), ("20%", False, "0.20"),
])
def test_percent_auto(text, fractions, expected):
    assert normalise("percent_auto", text, plain_numbers_are_fractions=fractions) == Decimal(expected)


def test_percent_auto_refuses_a_rate_above_100_percent():
    with pytest.raises(Unreadable):
        normalise("percent_auto", "20", plain_numbers_are_fractions=True)


@pytest.mark.parametrize("text, expected", [
    ("DELIVERED ", "delivered"), ("Out for Delivery", "in_transit"), ("Returned to Origin", "rto"),
    ("Canceled", "cancelled"), ("Confirmed", "processing"), ("on_hold", "unknown"),
])
def test_status_map(text, expected):
    assert normalise("status_map", text) == expected


def test_code_clean_trims_and_upper_cases_only_when_asked():
    assert normalise("code_clean", "prd-10060 ", upper=True) == "PRD-10060"
    assert normalise("code_clean", "prd-10060 ") == "prd-10060"


@pytest.mark.parametrize("text, expected", [("450 g", "0.450"), ("0.45", "0.450"), ("1.2 kg", "1.200")])
def test_weight_kg(text, expected):
    assert normalise("weight_kg", text) == Decimal(expected)


@pytest.mark.parametrize("text, expected", [("2", 2), ("2.0", 2), ("-3", -3), ("1,000", 1000)])
def test_integer(text, expected):
    assert normalise("integer", text) == expected


def test_integer_refuses_a_fraction():
    with pytest.raises(Unreadable):
        normalise("integer", "2.5")


@pytest.mark.parametrize("text, expected", [("yes", True), ("Y", True), ("1", True), ("true", True),
                                            ("No", False), ("0", False)])
def test_flag(text, expected):
    assert normalise("flag", text) is expected


def test_every_b_value_is_read(b_file):
    # The real messy values from B, all of them, with the answers the owner would give.
    columns = {"OrderDate": ("date_multi", {"day_first": True}), "ETA": ("date_multi", {}),
               "DeliveredOn": ("date_multi", {}), "UnitPrice": ("money_inr", {}),
               "Disc_Percent": ("percent_auto", {"plain_numbers_are_fractions": True}),
               "Qty": ("integer", {}), "ProductCode": ("code_clean", {"upper": True})}
    for column, (name, options) in columns.items():
        for value in distinct_values(b_file, column):
            normalise(name, value, **options)

    statuses = {normalise("status_map", value) for value in distinct_values(b_file, "Status")}
    assert statuses == {"delivered", "cancelled", "rto", "in_transit", "processing"}
    codes = {normalise("code_clean", value, upper=True) for value in distinct_values(b_file, "ProductCode")}
    assert all(re.fullmatch(r"[A-Z]{3}-\d{5}", code) for code in codes - {None})


def test_b_discounts_with_and_without_a_sign_agree():
    assert normalise("percent_auto", "5%", plain_numbers_are_fractions=True) == \
        normalise("percent_auto", "0.05", plain_numbers_are_fractions=True)


def test_every_c_value_is_read(c_file):
    for value in distinct_values(c_file, "date"):
        normalise("date_multi", value)
    for value in distinct_values(c_file, "price"):
        normalise("money_inr", value)
    units = {normalise("integer", value) for value in distinct_values(c_file, "units")}
    assert min(units) < 0  # returns, kept for the row rules to turn into return events
