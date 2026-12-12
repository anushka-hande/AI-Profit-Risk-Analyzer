import io
from pathlib import Path

import pandas as pd
import pytest

from analytics.mapping.reading import detect_layout, read_chunks

B_FILE = Path(__file__).resolve().parents[3] / "data" / "synthetic_data" / "tenant_B_partial" / "sales_export.csv"


def read_all(data):
    layout = detect_layout(io.BytesIO(data))
    return pd.concat(read_chunks(io.BytesIO(data), layout), ignore_index=True)


def test_b_loses_its_byte_order_mark_and_keeps_its_blank_states():
    table = read_all(B_FILE.read_bytes())

    assert list(table.columns)[0] == "order_id"
    assert (table.ShipState == "").sum() == 180
    assert len(table) == 63507


def test_every_cell_stays_text_so_values_like_na_are_not_lost():
    table = read_all(b"code,qty,note\n007,1,NA\n008,2,null\n")

    assert table.code.tolist() == ["007", "008"]
    assert table.note.tolist() == ["NA", "null"]


def test_a_utf16_unicode_text_export_reads_correctly():
    text = "SKU\tUnits\tPrice\nA-1\t2\t₹1,299.00\nA-2\t1\t₹499.00\n"
    table = read_all(text.encode("utf-16"))

    assert list(table.columns) == ["SKU", "Units", "Price"]
    assert table.Price.tolist() == ["₹1,299.00", "₹499.00"]


def test_a_file_without_utf8_falls_back_to_windows_encoding():
    table = read_all("name,price\nCafé Mug,299\n".encode("cp1252"))

    assert table.name.tolist() == ["Café Mug"]


def test_a_windows_character_far_below_the_top_still_picks_windows_encoding():
    # Plain English for the first 64 KB, then one Windows-only byte: a common Excel CSV.
    data = b"name,price\n" + b"Mug,299\n" * 10_000 + "Café Mug,349\n".encode("cp1252")
    table = read_all(data)

    assert table.name.iloc[-1] == "Café Mug"


@pytest.mark.parametrize("data", [b"", b"\n\n"])
def test_an_empty_file_says_so(data):
    with pytest.raises(ValueError, match="no rows"):
        detect_layout(io.BytesIO(data))


def test_semicolon_files_with_quoted_commas_split_on_the_semicolon():
    table = read_all(b'sku;price;qty\nA-1;"1,299.00";2\nA-2;"499.00";1\n')

    assert list(table.columns) == ["sku", "price", "qty"]
    assert table.price.tolist() == ["1,299.00", "499.00"]


def test_a_title_row_above_the_header_is_skipped():
    data = b"Sales report, April 2026\n\norder,sku,qty\nO-1,A-1,2\nO-2,A-2,1\nO-3,A-1,5\n"
    table = read_all(data)

    assert list(table.columns) == ["order", "sku", "qty"]
    assert len(table) == 3


def test_reading_in_chunks_gives_the_same_rows_as_reading_at_once():
    data = B_FILE.read_bytes()
    layout = detect_layout(io.BytesIO(data))

    in_chunks = pd.concat(read_chunks(io.BytesIO(data), layout, chunk_rows=1000), ignore_index=True)
    at_once = pd.concat(read_chunks(io.BytesIO(data), layout, chunk_rows=100_000), ignore_index=True)

    pd.testing.assert_frame_equal(in_chunks, at_once)
