"""Database connection and the upsert every loader uses. Flyway owns the tables; this only reads and writes rows."""
import os

from sqlalchemy import MetaData, Table, create_engine
from sqlalchemy.dialects.postgresql import insert

# Tables are read from the database once, then reused by every later upsert.
_tables = MetaData()


def make_engine():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    # Neon closes idle connections; pre_ping swaps a dead one for a fresh one instead of failing.
    return create_engine(url, pool_pre_ping=True)


def upsert(connection, table_name, rows, key_columns):
    """Insert rows, or update the existing row with the same key, so a re-upload never adds duplicates."""
    if not rows:
        return
    # Postgres won't update one row twice in a statement, and a chunk often repeats a product. The last row wins.
    rows = list({tuple(row[column] for column in key_columns): row for row in rows}.values())
    table = Table(table_name, _tables, autoload_with=connection)
    # One statement takes at most 65,535 values, so a big chunk goes in slices.
    rows_per_statement = 65_535 // len(rows[0])
    for start in range(0, len(rows), rows_per_statement):
        statement = insert(table).values(rows[start:start + rows_per_statement])
        changed = {column: statement.excluded[column] for column in rows[0] if column not in key_columns}
        if changed:
            statement = statement.on_conflict_do_update(index_elements=key_columns, set_=changed)
        else:
            statement = statement.on_conflict_do_nothing(index_elements=key_columns)
        connection.execute(statement)
