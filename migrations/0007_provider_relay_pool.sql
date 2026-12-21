-- Relay pool: optional JSON array of relay base URLs per provider. When set,
-- upstream requests are sent to the first relay (rotating per failover
-- attempt) with `x-relay-target` and `x-relay-path` headers, letting an edge
-- relay forward the call to the real upstream. NULL keeps direct connections.
ALTER TABLE providers ADD COLUMN relay_pool TEXT;
