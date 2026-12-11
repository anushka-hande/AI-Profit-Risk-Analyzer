import os
from pathlib import Path

import pytest
from sqlalchemy import text

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env_file():
    """Fill in missing settings from the project's .env, like Spring and uvicorn do locally."""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and not name.lstrip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip())


load_env_file()


@pytest.fixture(scope="session")
def engine():
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL is not set, so the database tests can't run")
    from analytics.db import make_engine
    engine = make_engine()
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine):
    """A connection whose work is rolled back after the test, so tests leave no rows behind."""
    with engine.connect() as connection:
        transaction = connection.begin()
        yield connection
        transaction.rollback()


@pytest.fixture
def two_stores(db):
    """Two stores with a user, an upload, a file, a product and an order each. Returns their ids.

    Product and order ids differ between the stores (SKU-A, SKU-B ...), so a link to
    "SKU-B" from store A can only succeed if the database ignores tenant_id.
    """
    stores = {}
    for name, letter in (("store_a", "A"), ("store_b", "B")):
        tenant_id = db.execute(text(
            "INSERT INTO tenants (name, currency) VALUES (:name, 'INR') RETURNING tenant_id"),
            {"name": name}).scalar_one()
        user_id = db.execute(text(
            "INSERT INTO users (tenant_id, email, password_hash) VALUES (:t, :email, 'x') RETURNING user_id"),
            {"t": tenant_id, "email": f"{name}@example.test"}).scalar_one()
        upload_id = db.execute(text(
            "INSERT INTO uploads (tenant_id, uploaded_by) VALUES (:t, :u) RETURNING upload_id"),
            {"t": tenant_id, "u": user_id}).scalar_one()
        file_id = db.execute(text(
            "INSERT INTO upload_files (tenant_id, upload_id, file_name, size_bytes) "
            "VALUES (:t, :up, 'sales.csv', 1) RETURNING file_id"),
            {"t": tenant_id, "up": upload_id}).scalar_one()
        db.execute(text("INSERT INTO products (tenant_id, sku_id) VALUES (:t, :sku)"),
                   {"t": tenant_id, "sku": f"SKU-{letter}"})
        db.execute(text("INSERT INTO orders (tenant_id, order_id, order_date) VALUES (:t, :order, '2026-10-01')"),
                   {"t": tenant_id, "order": f"O-{letter}"})
        stores[name] = dict(tenant_id=tenant_id, user_id=user_id, upload_id=upload_id, file_id=file_id)
    return stores["store_a"], stores["store_b"]
