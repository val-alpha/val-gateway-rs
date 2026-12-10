# val-gateway-rs

A local proxy gateway for LLM APIs, written in Rust. One uniform OpenAI-compatible
endpoint (plus an Anthropic-compatible endpoint) in front of many providers, with
multi-key rotation, model aliases/combos, per-route system prompts, prompt-cache
aware routing, and client API keys with per-key limits.

Designed to run as a single executable on Windows (no Docker, no external services):
SQLite storage, AES-256-GCM encrypted upstream keys, admin REST API and a small web UI.

## Status

Work in progress. See the plan phases below.

- [x] Project skeleton
- [x] Phase 1: Axum skeleton, database, config, client-key auth, OpenAI-compatible provider (non-streaming)
- [x] Phase 2: Key pool (rotation, cooldown backoff, key encryption)
- [x] Phase 3: Router (aliases, failover, load balancing, per-route system prompts, streaming)
- [x] Phase 4: Anthropic and Gemini adapters
- [x] Phase 5: Prompt caching support (pass-through, session affinity, cache token logging)
- [x] Phase 6: Usage logging and cost estimation (per-request logs, model pricing, aggregates: top models, token and cache-token totals, summary by model/provider/route/client key, cache hit rate)
- [x] Phase 7: Admin REST API (providers, keys, routes, client keys with limits, usage summary and top models)
- [ ] Phase 8: Admin web UI
- [ ] Phase 9: Windows deployment docs and full test pass

## Build

Requires a Rust toolchain (install via [rustup](https://rustup.rs), MSVC target on Windows).

```powershell
cargo build --release
```

## Run

```powershell
Copy-Item .env.example .env
# Fill in ENCRYPTION_KEY and ADMIN_TOKEN in .env
.\target\release\val-gateway-rs.exe
```

## Admin API

All `/admin` endpoints require `Authorization: Bearer <ADMIN_TOKEN>`.

- `GET|POST /admin/providers`, `PATCH|DELETE /admin/providers/{id}`
- `GET|POST /admin/providers/{id}/keys` (upstream keys are stored encrypted and never listed)
- `PATCH|DELETE /admin/keys/{id}`
- `GET|POST /admin/routes`, `PATCH|DELETE /admin/routes/{id}`
- `GET|POST /admin/routes/{id}/targets`, `DELETE /admin/targets/{id}`
- `GET|POST /admin/client-keys` (the raw `sk-gw-` key is returned once at creation), `PATCH|DELETE /admin/client-keys/{id}`
- `GET /admin/usage/summary?group_by=model|provider|route|client_key&from&to`
- `GET /admin/usage/top-models?limit=10&from&to`
- `GET /admin/usage/logs?limit=50`

`from`/`to` are UTC dates (`YYYY-MM-DD`, inclusive) and default to today.

## License

MIT
