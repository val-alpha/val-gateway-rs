-- Default provider-specific extra fields per route.
-- Stored as a JSON object. Fields are merged into the canonical request's
-- extra map before dispatch; client-provided fields always win.
ALTER TABLE routes ADD COLUMN default_extra TEXT;
