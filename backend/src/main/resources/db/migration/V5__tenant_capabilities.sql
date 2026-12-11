-- Which features a store can use, and why not when it can't (MAPPING.md §10, D-05).
-- A feature that's off returns 409 with this reason. Nothing is invented to fill the gap.

-- Lets this table and the model result tables point at the job that wrote them,
-- only within the same store.
ALTER TABLE jobs ADD UNIQUE (tenant_id, job_id);

CREATE TABLE tenant_capabilities (
    tenant_id       bigint NOT NULL REFERENCES tenants (tenant_id),
    capability      text NOT NULL CHECK (capability IN
                        ('demand_forecast', 'revenue', 'profit', 'late_delivery_risk',
                         'vendor_risk', 'return_risk', 'returns_by_sku')),
    is_on           boolean NOT NULL,
    -- Plain language for the store owner, e.g. "No cost column in your data".
    reason          text,
    -- A failed run keeps the last good results on screen, labelled with this date (D-39).
    last_success_at timestamptz,
    last_run_id     bigint,
    updated_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, capability),
    CHECK (is_on OR reason IS NOT NULL),
    FOREIGN KEY (tenant_id, last_run_id) REFERENCES jobs (tenant_id, job_id)
);
