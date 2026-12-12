-- Route targets gain an explicit vision capability flag (0005). The gateway
-- rejects image input for targets without it before contacting the upstream,
-- and fails over to vision-capable targets when one exists.
ALTER TABLE route_targets ADD COLUMN supports_vision INTEGER NOT NULL DEFAULT 0;
