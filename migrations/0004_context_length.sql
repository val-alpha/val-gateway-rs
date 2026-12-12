-- Per-model context length limits (tokens), nullable = unknown/unlimited.
-- routes.context_length overrides the alias; route_targets.context_length is
-- per upstream model. Effective limit is the alias value when set, otherwise
-- the smallest non-null target limit on the route.

ALTER TABLE routes ADD COLUMN context_length INTEGER;
ALTER TABLE route_targets ADD COLUMN context_length INTEGER;
