"""The answer keys must match the real test files, or the evaluation would score against the wrong thing."""
import csv
import json
import re
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic_data"
EXPECTED_DIR = Path(__file__).parent / "expected"
HELD_OUT_FILE = Path(__file__).parent / "heldout_headers.json"
# Fields are table-qualified, like orders.order_date (D-33).
FIELD_NAME = re.compile(r"^[a-z_]+\.[a-z_]+$")


def headers(relative_path):
    with open(DATA_DIR / relative_path, encoding="utf-8-sig", newline="") as file:
        return next(csv.reader(file))


def expected_keys():
    return sorted(EXPECTED_DIR.glob("*.json"))


def test_every_test_file_has_an_answer_key():
    keyed = {json.loads(path.read_text(encoding="utf-8"))["file"] for path in expected_keys()}
    test_files = {f"{folder.name}/{csv_file.name}"
                  for folder in DATA_DIR.glob("tenant_*") for csv_file in folder.glob("*.csv")}
    assert keyed == test_files


@pytest.mark.parametrize("key_path", expected_keys(), ids=lambda path: path.stem)
def test_each_column_is_either_mapped_or_ignored_on_purpose(key_path):
    key = json.loads(key_path.read_text(encoding="utf-8"))
    mapped, ignored = key["columns"], key["ignored"]

    assert sorted([*mapped, *ignored]) == sorted(headers(key["file"]))
    assert not set(mapped) & set(ignored)
    for column, fields in mapped.items():
        assert fields and all(FIELD_NAME.match(field) for field in fields), column
    for column, reason in ignored.items():
        assert reason.strip(), f"{column} needs a reason"


def test_every_header_has_four_frozen_renames():
    renames = json.loads(HELD_OUT_FILE.read_text(encoding="utf-8"))["renames"]
    all_headers = {header for path in expected_keys()
                   for header in headers(json.loads(path.read_text(encoding="utf-8"))["file"])}

    assert set(renames) == all_headers
    for header, names in renames.items():
        assert len(names) == 4 and len(set(names)) == 4, header
        # "Order ID" for order_id only changes case and punctuation, which proves nothing.
        assert cleaned(header) not in {cleaned(name) for name in names}, f"{header} is renamed to itself"


def test_no_rename_is_another_files_original_header():
    # Those originals become synonyms (B's and C's real headers), so the case would test nothing.
    renames = json.loads(HELD_OUT_FILE.read_text(encoding="utf-8"))["renames"]
    originals = {cleaned(header) for header in renames}
    for header, names in renames.items():
        copied = [name for name in names if cleaned(name) in originals]
        assert not copied, f"{header}: {copied}"


def cleaned(header):
    return re.sub(r"[^a-z0-9]", "", header.lower())


@pytest.mark.parametrize("variant", range(4))
def test_renamed_headers_never_collide_inside_one_file(variant):
    renames = json.loads(HELD_OUT_FILE.read_text(encoding="utf-8"))["renames"]
    for path in expected_keys():
        file = json.loads(path.read_text(encoding="utf-8"))["file"]
        renamed = [renames[header][variant].lower() for header in headers(file)]
        assert len(renamed) == len(set(renamed)), f"{file}, variant {variant + 1}"
