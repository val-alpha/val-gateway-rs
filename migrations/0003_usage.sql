-- Usage analytics: upstream model per request and per-model pricing for cost estimation.

ALTER TABLE request_logs ADD COLUMN model TEXT NOT NULL DEFAULT '';

CREATE TABLE IF NOT EXISTS model_prices (
    model TEXT PRIMARY KEY,
    input_per_million REAL NOT NULL,
    output_per_million REAL NOT NULL,
    cached_input_per_million REAL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_request_logs_model ON request_logs(model);
