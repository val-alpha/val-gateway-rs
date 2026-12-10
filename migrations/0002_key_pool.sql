-- Key pool: per-provider rotation strategy and cooldown tracking.

ALTER TABLE providers ADD COLUMN rotation TEXT NOT NULL DEFAULT 'round_robin'
    CHECK (rotation IN ('round_robin', 'weighted', 'least_used'));

ALTER TABLE api_keys ADD COLUMN recent_errors INTEGER NOT NULL DEFAULT 0;
ALTER TABLE api_keys ADD COLUMN cooldown_until INTEGER;
