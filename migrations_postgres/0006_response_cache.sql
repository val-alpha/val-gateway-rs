ALTER TABLE routes ADD COLUMN cache_ttl_seconds BIGINT;
ALTER TABLE request_logs ADD COLUMN cache_hit BIGINT NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    route_id BIGINT NOT NULL,
    route_name TEXT NOT NULL,
    model TEXT NOT NULL,
    format TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_response_cache_route_created
    ON response_cache(route_id, created_at);
