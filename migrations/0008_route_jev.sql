-- Jev pre-generation routing per route.
-- jev_mode: NULL disables Jev; otherwise 'strict', 'smart', or 'per-turn'.
-- jev_confidence: switch threshold in (0, 1]; NULL uses the 0.8 default.
ALTER TABLE routes ADD COLUMN jev_mode TEXT;
ALTER TABLE routes ADD COLUMN jev_confidence REAL;
