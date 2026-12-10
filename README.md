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
- [ ] Phase 1: Axum skeleton, database, config, client-key auth, OpenAI-compatible provider (non-streaming)
- [ ] Phase 2: Key pool (rotation, cooldown backoff, key encryption)
- [ ] Phase 3: Router (aliases, failover, load balancing, per-route system prompts, streaming)
- [ ] Phase 4: Anthropic and Gemini adapters
- [ ] Phase 5: Prompt caching support (pass-through, session affinity, cache token logging)
- [ ] Phase 6: Usage logging and cost estimation
- [ ] Phase 7: Admin REST API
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

## License

MIT
