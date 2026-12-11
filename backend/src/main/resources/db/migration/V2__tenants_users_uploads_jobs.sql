-- Stores, their logins, uploaded files and background jobs.
-- Every foreign key carries tenant_id, so rows can never point into another store (D-37).

CREATE TABLE tenants (
    tenant_id  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       text NOT NULL,
    -- ISO code like INR or BRL. Money is never summed across currencies.
    currency   char(3) NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE users (
    user_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id     bigint NOT NULL REFERENCES tenants (tenant_id),
    email         text NOT NULL,
    -- Null for Google-only accounts; google_sub is null for password-only ones.
    password_hash text,
    google_sub    text UNIQUE,
    created_at    timestamptz NOT NULL DEFAULT now(),
    CHECK (password_hash IS NOT NULL OR google_sub IS NOT NULL),
    -- Lets other tables check that a user belongs to the same store.
    UNIQUE (tenant_id, user_id)
);

-- Case-insensitive, so Bob@x.com and bob@x.com can't be two accounts.
CREATE UNIQUE INDEX users_email_key ON users (lower(email));

CREATE TABLE uploads (
    upload_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id   bigint NOT NULL REFERENCES tenants (tenant_id),
    uploaded_by bigint NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, upload_id),
    FOREIGN KEY (tenant_id, uploaded_by) REFERENCES users (tenant_id, user_id)
);

-- One row per file; each member of a .zip counts as a file.
CREATE TABLE upload_files (
    file_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id  bigint NOT NULL,
    upload_id  bigint NOT NULL,
    file_name  text NOT NULL,
    size_bytes bigint NOT NULL CHECK (size_bytes >= 0),
    -- Set to null after a successful load, or after 7 days (D-42).
    content    bytea,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, upload_id) REFERENCES uploads (tenant_id, upload_id) ON DELETE CASCADE
);

CREATE INDEX upload_files_upload_idx ON upload_files (tenant_id, upload_id);

-- Written only by FastAPI (D-39). A train job belongs to the store, not to one upload.
CREATE TABLE jobs (
    job_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id    bigint NOT NULL REFERENCES tenants (tenant_id),
    upload_id    bigint,
    kind         text NOT NULL CHECK (kind IN ('propose_mapping', 'load', 'train')),
    status       text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
    -- A job saves its results only while status = 'running' and attempt still matches,
    -- so a run marked dead can't overwrite its retry.
    attempt      integer NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    progress     text,
    -- Plain language, shown to the store owner. Raw errors go to the log.
    error        text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    started_at   timestamptz,
    finished_at  timestamptz,
    -- Updated every 30 s while running. Older than 2 min means the job died (FLOW.md §2).
    heartbeat_at timestamptz,
    CHECK (kind = 'train' OR upload_id IS NOT NULL),
    FOREIGN KEY (tenant_id, upload_id) REFERENCES uploads (tenant_id, upload_id)
);
