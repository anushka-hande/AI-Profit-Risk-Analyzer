import json
from pathlib import Path

import pandas as pd
import pytest

from analytics.mapping.profiling import PROFILE_ROWS, profile_column, profile_table
from analytics.mapping.reading import detect_layout, read_chunks

DATA = Path(__file__).resolve().parents[3] / "data" / "synthetic_data"


def profile_file(path):
    with open(path, "rb") as source:
        first_chunk = next(read_chunks(source, detect_layout(source), chunk_rows=PROFILE_ROWS))
    return profile_table(first_chunk)


@pytest.fixture(scope="module")
def b():
    return profile_file(DATA / "tenant_B_partial" / "sales_export.csv")


@pytest.fixture(scope="module")
def c():
    return profile_file(DATA / "tenant_C_minimal" / "orders_minimal.csv")


def test_b_order_date_is_a_day_first_date_in_three_formats(b):
    order_date = b["OrderDate"]

    assert order_date["kind"] == "date"
    assert order_date["dates"]["day_first"] is True
    assert order_date["dates"]["formats"] == pytest.approx(
        {"dd/mm/yyyy": 0.80, "yyyy-mm-dd": 0.12, "dd-Mon-yyyy": 0.08}, abs=0.02)


def test_b_unit_price_is_money_with_some_rupee_signs(b):
    unit_price = b["UnitPrice"]

    assert unit_price["kind"] == "money"
    assert unit_price["numbers"]["currency_share"] == pytest.approx(0.15, abs=0.03)


def test_b_discount_is_a_percent_even_though_most_values_have_no_sign(b):
    discount = b["Disc_Percent"]

    assert discount["kind"] == "percent"
    assert discount["numbers"]["percent_sign_share"] == pytest.approx(0.30, abs=0.03)


def test_b_text_columns_get_the_right_kind(b):
    assert b["order_id"]["kind"] == "id"
    assert b["ProductCode"]["kind"] == "id"
    assert b["Qty"]["kind"] == "integer"
    assert b["Status"]["kind"] == "status"
    assert b["ShipState"]["kind"] == "category"
    assert b["ProductName"]["kind"] == "text"
    assert b["ShipState"]["blank_share"] > 0


def test_c_negative_units_are_counted_because_they_mean_returns(c):
    assert c["units"]["kind"] == "integer"
    assert c["units"]["numbers"]["negative_share"] == pytest.approx(0.065, abs=0.01)


def test_c_price_without_a_currency_sign_still_fits_money(c):
    # The value alone can't say money or decimal; the header decides, so the fit must still be reported.
    assert c["price"]["kind"] == "decimal"
    assert c["price"]["fits"]["number"] == 1.0


def test_dates_that_never_show_a_day_above_12_are_ambiguous():
    profile = profile_column(pd.Series(["01/02/2026", "03/04/2026", "11/12/2026"]))

    assert profile["kind"] == "date"
    assert profile["dates"]["day_first"] is None


def test_a_month_above_12_in_second_place_means_month_first():
    profile = profile_column(pd.Series(["12/31/2026", "01/15/2026", "02/03/2026"]))

    assert profile["dates"]["day_first"] is False
    assert profile["dates"]["formats"] == {"mm/dd/yyyy": 1.0}


def test_a_blank_column_has_no_kind():
    profile = profile_column(pd.Series(["", " ", ""]))

    assert profile["kind"] is None
    assert profile["blank_share"] == 1.0


def test_the_profile_can_be_saved_as_json(b):
    # It is stored in source_mappings.profile (jsonb).
    json.dumps(b)
    assert len(b["OrderDate"]["samples"]) == 5


def test_b_discount_records_fractions_so_a_plain_5_is_not_read_as_5_percent(b):
    # MAPPING §5: a plain 20 means 20% only when no value in the column is a fraction.
    assert b["Disc_Percent"]["numbers"]["fraction_share"] > 0.1


def test_b_product_codes_are_mostly_upper_case(b):
    # 2% were lower-cased by the export; code_clean upper-cases them back only because most are upper.
    assert b["ProductCode"]["upper_share"] == pytest.approx(0.98, abs=0.01)


@pytest.mark.parametrize("value", ["0", "1"])
def test_a_column_of_one_repeated_number_keeps_its_number_details(value):
    # A store that never discounts, or sells one unit per line. Later steps read these details.
    profile = profile_column(pd.Series([value] * 50))

    assert profile["kind"] == "integer"
    assert "fraction_share" in profile["numbers"]
    assert profile["fits"]["flag"] == 1.0  # it can still be matched to a yes/no field


def test_yes_no_words_are_a_flag():
    assert profile_column(pd.Series(["Yes", "No", "yes"] * 10))["kind"] == "flag"


def test_every_status_spelling_the_normaliser_knows_counts_as_a_status():
    profile = profile_column(pd.Series(["Out for Delivery", "Confirmed", "Returned to Origin"] * 10))

    assert profile["kind"] == "status"
