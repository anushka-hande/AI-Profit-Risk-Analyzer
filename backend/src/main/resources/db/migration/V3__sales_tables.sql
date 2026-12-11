-- The canonical sales tables every store's file is mapped into (MAPPING.md §3).
-- Ids are the store's own codes, so keys are (tenant_id, <id>), and every link carries tenant_id (D-37).
-- Money is numeric(12,2) in the store's own currency (tenants.currency).

CREATE TABLE vendors (
    tenant_id      bigint NOT NULL REFERENCES tenants (tenant_id),
    vendor_id      text NOT NULL,
    vendor_name    text,
    warehouse_zone text,
    warehouse_city text,
    onboarded_date date,
    PRIMARY KEY (tenant_id, vendor_id)
);

-- A file with SKUs but no product details still creates a row with just sku_id (MAPPING.md §9).
CREATE TABLE products (
    tenant_id         bigint NOT NULL REFERENCES tenants (tenant_id),
    sku_id            text NOT NULL,
    product_name      text,
    category          text,
    list_price        numeric(12,2),
    unit_cost         numeric(12,2),
    weight_kg         numeric(8,3),
    launch_date       date,
    discontinued_date date,
    primary_vendor_id text,
    PRIMARY KEY (tenant_id, sku_id),
    FOREIGN KEY (tenant_id, primary_vendor_id) REFERENCES vendors (tenant_id, vendor_id)
);

CREATE TABLE customers (
    tenant_id           bigint NOT NULL REFERENCES tenants (tenant_id),
    customer_id         text NOT NULL,
    signup_date         date,
    region              text,
    state               text,
    city_tier           smallint CHECK (city_tier BETWEEN 1 AND 3),
    acquisition_channel text,
    PRIMARY KEY (tenant_id, customer_id)
);

-- Statuses after mapping. "unknown" is for files with no status column and no delivered date.
CREATE TABLE orders (
    tenant_id      bigint NOT NULL REFERENCES tenants (tenant_id),
    order_id       text NOT NULL,
    -- Blank when the file has no customers (B, C). No customer rows are made up.
    customer_id    text,
    order_date     date NOT NULL,
    payment_method text,
    shipping_mode  text,
    order_status   text CHECK (order_status IN
                       ('processing', 'in_transit', 'delivered', 'returned', 'cancelled', 'rto', 'unknown')),
    ship_state     text,
    PRIMARY KEY (tenant_id, order_id),
    FOREIGN KEY (tenant_id, customer_id) REFERENCES customers (tenant_id, customer_id)
);

-- order_line_id is the store's own line id, or built as <order_id>-<sku_id>-<n> when it has none (D-32).
CREATE TABLE order_items (
    tenant_id               bigint NOT NULL REFERENCES tenants (tenant_id),
    order_line_id           text NOT NULL,
    order_id                text NOT NULL,
    sku_id                  text NOT NULL,
    vendor_id               text,
    -- Negative units are returns and go to the returns table, never here.
    quantity                integer NOT NULL CHECK (quantity > 0),
    list_price              numeric(12,2),
    discount_rate           numeric(5,4) CHECK (discount_rate BETWEEN 0 AND 1),
    selling_price           numeric(12,2),
    unit_cost               numeric(12,2),
    shipping_cost           numeric(12,2),
    payment_fee             numeric(12,2),
    shipped_date            date,
    estimated_delivery_date date,
    actual_delivery_date    date,
    is_returned             boolean,
    returned_quantity       integer CHECK (returned_quantity BETWEEN 0 AND quantity),
    return_date             date,
    return_reason           text,
    refund_amount           numeric(12,2),
    reverse_shipping_cost   numeric(12,2),
    recovered_cost          numeric(12,2),
    late_penalty            numeric(12,2),
    line_status             text CHECK (line_status IN
                                ('processing', 'in_transit', 'delivered', 'returned', 'cancelled', 'rto', 'unknown')),

    -- Computed here, never taken from a file, so one rule holds for every store (MAPPING.md §3).
    -- Cancelled and refused (RTO) lines earn nothing and use no stock.
    gross_revenue           numeric(12,2) GENERATED ALWAYS AS (
                                CASE WHEN line_status IN ('cancelled', 'rto') THEN 0
                                     ELSE quantity * selling_price END) STORED,
    product_cost            numeric(12,2) GENERATED ALWAYS AS (
                                CASE WHEN line_status IN ('cancelled', 'rto') THEN 0
                                     ELSE quantity * unit_cost END) STORED,
    -- Dates, not timestamps. Null until the line is delivered.
    delivery_delay_days     integer GENERATED ALWAYS AS (actual_delivery_date - estimated_delivery_date) STORED,
    is_late_delivery        boolean GENERATED ALWAYS AS (actual_delivery_date > estimated_delivery_date) STORED,

    PRIMARY KEY (tenant_id, order_line_id),
    FOREIGN KEY (tenant_id, order_id) REFERENCES orders (tenant_id, order_id),
    FOREIGN KEY (tenant_id, sku_id) REFERENCES products (tenant_id, sku_id),
    FOREIGN KEY (tenant_id, vendor_id) REFERENCES vendors (tenant_id, vendor_id)
);
