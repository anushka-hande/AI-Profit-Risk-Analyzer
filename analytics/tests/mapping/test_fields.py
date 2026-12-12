import json
import re
from pathlib import Path

from sqlalchemy import text

from analytics.mapping.fields import FIELDS, KINDS

HERE = Path(__file__).parent
# The tables a store's file is mapped into. The rest (users, jobs ...) are filled by the app.
SALES_TABLES = ("orders", "order_items", "products", "product_price_history", "vendors", "customers", "returns")


def cleaned(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def test_fields_are_exactly_the_columns_a_file_can_fill(db):
    # tenant_id comes from the login, return_id is a counter, and generated columns are computed (D-47).
    columns = db.execute(text(
        "SELECT table_name || '.' || column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = ANY(:tables) "
        "AND column_name NOT IN ('tenant_id', 'return_id') AND is_generated = 'NEVER'"),
        {"tables": list(SALES_TABLES)}).scalars().all()

    assert sorted(FIELDS) == sorted(columns)


def test_every_field_in_the_answer_keys_exists():
    for key_path in (HERE / "expected").glob("*.json"):
        for fields in json.loads(key_path.read_text(encoding="utf-8"))["columns"].values():
            assert set(fields) <= set(FIELDS), key_path.name


def test_each_field_has_a_known_kind_and_a_meaning():
    for name, field in FIELDS.items():
        assert field.kind in KINDS, name
        assert field.meaning.strip(), name


def test_needed_for_names_real_capabilities(db):
    allowed = db.execute(text(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'tenant_capabilities_capability_check'"
    )).scalar_one()
    for name, field in FIELDS.items():
        for capability in field.needed_for:
            assert f"'{capability}'" in allowed, f"{name}: {capability}"


def test_linked_keys_point_at_a_key_field_in_another_table():
    for name, field in FIELDS.items():
        if field.same_as:
            assert field.same_as in FIELDS, name
            assert field.same_as.split(".")[0] != name.split(".")[0], name


def test_no_synonym_comes_from_the_frozen_held_out_list():
    # Copying the held-out names would score the mapper on what it was given (D-35).
    renames = json.loads((HERE / "heldout_headers.json").read_text(encoding="utf-8"))["renames"]
    held_out = {cleaned(name) for names in renames.values() for name in names}
    for name, field in FIELDS.items():
        copied = {synonym for synonym in field.synonyms if cleaned(synonym) in held_out}
        assert not copied, f"{name}: {sorted(copied)}"
