import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from analytics.db import upsert


def test_upserting_the_same_row_twice_keeps_one_row_with_the_latest_values(db, two_stores):
    store, _ = two_stores
    row = {"tenant_id": store["tenant_id"], "sku_id": "SKU-2", "product_name": "Old name"}

    upsert(db, "products", [row], key_columns=["tenant_id", "sku_id"])
    upsert(db, "products", [{**row, "product_name": "New name"}], key_columns=["tenant_id", "sku_id"])

    names = db.execute(text("SELECT product_name FROM products WHERE tenant_id = :t AND sku_id = 'SKU-2'"),
                       {"t": store["tenant_id"]}).scalars().all()
    assert names == ["New name"]


def test_a_batch_that_repeats_a_key_keeps_the_last_row(db, two_stores):
    # B's order lines repeat the same product code, so one chunk can hold the same product many times.
    store, _ = two_stores
    rows = [{"tenant_id": store["tenant_id"], "sku_id": "SKU-3", "product_name": name} for name in ("First", "Last")]

    upsert(db, "products", rows, key_columns=["tenant_id", "sku_id"])

    names = db.execute(text("SELECT product_name FROM products WHERE tenant_id = :t AND sku_id = 'SKU-3'"),
                       {"t": store["tenant_id"]}).scalars().all()
    assert names == ["Last"]


def test_a_full_chunk_loads_even_past_the_limit_of_values_per_statement(db, two_stores):
    # 50,000 rows × 3 columns is 150,000 values; one Postgres statement takes at most 65,535.
    store, _ = two_stores
    rows = [{"tenant_id": store["tenant_id"], "sku_id": f"BULK-{i}", "product_name": "x"} for i in range(50_000)]

    upsert(db, "products", rows, key_columns=["tenant_id", "sku_id"])

    count = db.execute(text("SELECT count(*) FROM products WHERE tenant_id = :t AND sku_id LIKE 'BULK-%'"),
                       {"t": store["tenant_id"]}).scalar_one()
    assert count == 50_000


# Each insert is made for store A but points at something only store B has.
CROSS_STORE_LINKS = {
    "upload by another store's user": (
        "INSERT INTO uploads (tenant_id, uploaded_by) VALUES (:a_tenant, :b_user)",
        "uploads_tenant_id_uploaded_by_fkey"),
    "file inside another store's upload": (
        "INSERT INTO upload_files (tenant_id, upload_id, file_name, size_bytes) VALUES (:a_tenant, :b_upload, 'x.csv', 1)",
        "upload_files_tenant_id_upload_id_fkey"),
    "order line pointing at another store's order": (
        "INSERT INTO order_items (tenant_id, order_line_id, order_id, sku_id, quantity) "
        "VALUES (:a_tenant, 'L-1', 'O-B', 'SKU-A', 1)",
        "order_items_tenant_id_order_id_fkey"),
    "return for another store's product": (
        "INSERT INTO returns (tenant_id, sku_id, return_date, returned_quantity) VALUES (:a_tenant, 'SKU-B', '2026-10-01', 1)",
        "returns_tenant_id_sku_id_fkey"),
    "mapping pointing at another store's file": (
        "INSERT INTO source_mappings (tenant_id, fingerprint, spec, file_id) VALUES (:a_tenant, 'sha256:x', '{}', :b_file)",
        "source_mappings_tenant_id_file_id_fkey"),
}


@pytest.mark.parametrize("case", CROSS_STORE_LINKS)
def test_the_database_refuses_links_between_stores(db, two_stores, case):
    statement, constraint = CROSS_STORE_LINKS[case]
    a, b = two_stores
    params = {"a_tenant": a["tenant_id"], "b_user": b["user_id"],
              "b_upload": b["upload_id"], "b_file": b["file_id"]}

    with pytest.raises(IntegrityError) as refused:
        with db.begin_nested():
            db.execute(text(statement), params)

    assert constraint in str(refused.value)
