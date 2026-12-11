-- Return events, price history, saved mappings and store policies.

-- Returns that can't be tied to an order line, e.g. a POS file's negative units (C).
-- Identical rows are real here, so there is no natural key. A keyless file is replaced
-- by date range on re-upload (D-32).
CREATE TABLE returns (
    return_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id         bigint NOT NULL REFERENCES tenants (tenant_id),
    sku_id            text NOT NULL,
    return_date       date NOT NULL,
    returned_quantity integer NOT NULL CHECK (returned_quantity > 0),
    refund_amount     numeric(12,2),
    FOREIGN KEY (tenant_id, sku_id) REFERENCES products (tenant_id, sku_id)
);

-- Only filled from a real price-history file, never guessed from sales rows (MAPPING.md §9).
CREATE TABLE product_price_history (
    tenant_id      bigint NOT NULL,
    sku_id         text NOT NULL,
    effective_from date NOT NULL,
    list_price     numeric(12,2),
    unit_cost      numeric(12,2),
    PRIMARY KEY (tenant_id, sku_id, effective_from),
    FOREIGN KEY (tenant_id, sku_id) REFERENCES products (tenant_id, sku_id)
);

-- Needed so source_mappings can point at a file of the same store.
ALTER TABLE upload_files ADD UNIQUE (tenant_id, file_id);

-- One row per file mapping. Next month's export with the same headers has the same
-- fingerprint, so its approved mapping is reused without questions (MAPPING.md §4).
CREATE TABLE source_mappings (
    mapping_id  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id   bigint NOT NULL REFERENCES tenants (tenant_id),
    -- sha256 of the cleaned, sorted header names. Never the file name.
    fingerprint text NOT NULL,
    -- Goes up by one each time the store approves a changed mapping for the same headers.
    version     integer NOT NULL DEFAULT 1 CHECK (version >= 1),
    -- Plain data, checked against the fixed field, normaliser and derivation lists (D-27).
    spec        jsonb NOT NULL,
    -- Column kinds, formats and samples, shown on the confirm screen.
    profile     jsonb,
    -- The file it was proposed from. Its bytes may be gone (D-42); the row stays.
    file_id     bigint NOT NULL,
    status      text NOT NULL DEFAULT 'proposed' CHECK (status IN ('proposed', 'approved')),
    approved_by bigint,
    approved_at timestamptz,
    created_at  timestamptz NOT NULL DEFAULT now(),
    CHECK ((status = 'approved') = (approved_by IS NOT NULL AND approved_at IS NOT NULL)),
    FOREIGN KEY (tenant_id, file_id) REFERENCES upload_files (tenant_id, file_id),
    FOREIGN KEY (tenant_id, approved_by) REFERENCES users (tenant_id, user_id)
);

-- Only approved versions must be unique: the same new file uploaded twice before
-- approval gets two proposals.
CREATE UNIQUE INDEX source_mappings_approved_key ON source_mappings (tenant_id, fingerprint, version)
    WHERE status = 'approved';

-- The store's own policy text, which the assistant quotes.
CREATE TABLE store_policies (
    tenant_id  bigint NOT NULL REFERENCES tenants (tenant_id),
    kind       text NOT NULL CHECK (kind IN ('returns', 'shipping', 'cancellation')),
    body       text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, kind)
);
