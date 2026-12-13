-- Exact-match response cache (D5 later phase, 0006). A route may opt in by
-- setting cache_ttl_seconds: identical requests (same route, wire format and
-- canonical payload) are answered from the gateway without contacting the
-- upstream. Cache hits are logged in request_logs with cache_hit = 1 and zero
-- token counts, because no upstream tokens are spent.
ALTER TABLE routes ADD COLUMN cache_ttl_seconds INTEGER;
ALTER TABLE request_logs ADD COLUMN cache_hit INTEGER NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    route_id INTEGER NOT NULL,
    route_name TEXT NOT NULL,
    model TEXT NOT NULL,
    format TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_response_cache_route_created
    ON response_cache(route_id, created_at);
