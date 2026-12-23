# val-gateway-rs

A local proxy gateway for LLM APIs, written in Rust. One uniform OpenAI-compatible
endpoint (plus an Anthropic-compatible endpoint) in front of many providers, with
multi-key rotation, model aliases/combos, per-route system prompts, prompt-cache
aware routing, and client API keys with per-key limits.

Designed to run as a single executable on Windows. SQLite is the default storage,
with optional Postgres support for Supabase and Neon. Upstream keys use AES-256-GCM
encryption, and the gateway includes an admin REST API and a small web UI.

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
- [x] Phase 8: Admin web UI (dashboard at `/admin/ui`, protected by an HttpOnly cookie session)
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

## Database

SQLite remains the default:

```dotenv
DATABASE_URL=sqlite://gateway.db?mode=rwc
```

To use Supabase or another Postgres provider, set `DATABASE_URL` to its Postgres
connection string instead:

```dotenv
DATABASE_URL=postgresql://postgres:password@db.example.supabase.co:5432/postgres
```

The gateway selects the backend from the URL and runs the matching migrations on
startup. Existing SQLite databases keep their original migrations and data. Use a
Postgres connection that supports prepared statements, such as the direct or session
pooler connection. Never commit the connection string because it contains a password.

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
- `DELETE /admin/cache` (drops every cached response, returns `{"deleted": n}`)

`from`/`to` are UTC dates (`YYYY-MM-DD`, inclusive) and default to today.

## Admin Web UI

Open `http://localhost:8000/admin/ui` in a browser and sign in with `ADMIN_TOKEN`
(stored as an HttpOnly cookie). The dashboard covers:

- Usage today: request/token/cost totals per model with cache hit rate
- Providers: add, enable/disable, delete
- Upstream keys: add (stored encrypted, never displayed), delete
- Routes: aliases, system prompts, targets with priority/weight
- Client keys: create with limits (the raw key is shown once), enable/disable, delete
- Model prices: per-million token pricing used for cost estimation

## Windows deployment

The gateway is a single `.exe` with SQLite storage by default, or Postgres when configured. Everything it needs
(`.env`, `gateway.db`, `gateway.db-wal`, `gateway.db-shm`) is resolved
relative to the **working directory**, so run it from a dedicated folder.

### 1. Build

Requires the Rust toolchain with the MSVC target (install via
[rustup](https://rustup.rs) and the Visual Studio Build Tools).

```powershell
cd C:\gateway\val-gateway-rs   # or wherever the repo was cloned
cargo build --release
```

The binary is `target\release\val-gateway-rs.exe`. Deploy by creating a
folder such as `C:\gateway` and copying the exe into it:

```powershell
New-Item -ItemType Directory -Force C:\gateway | Out-Null
Copy-Item target\release\val-gateway-rs.exe C:\gateway\
```

### 2. Configure .env

```powershell
cd C:\gateway
Copy-Item C:\gateway\val-gateway-rs\.env.example .env
```

Generate the two required secrets with PowerShell and put them in `.env`:

```powershell
# 64 hex chars (32 bytes) for upstream key encryption
-join ((1..64 | ForEach-Object { '{0:x}' -f (Get-Random -Max 16) }))

# admin token, at least 16 characters; use a long random string
-join ((1..48 | ForEach-Object { '{0:x}' -f (Get-Random -Max 16) }))
```

Never commit `.env`. If `ENCRYPTION_KEY` is lost, the upstream keys stored
in the database can no longer be decrypted and must be re-entered.

### 3. Run

```powershell
cd C:\gateway
.\val-gateway-rs.exe
```

Startup validates the configuration and migrations before the server is
ready. `GET /healthz` returns a JSON status you can use for monitoring:

```powershell
Invoke-RestMethod http://localhost:8000/healthz
```

By default the gateway binds to `127.0.0.1:8000` (local only). To serve a
LAN, set `GATEWAY_HOST=0.0.0.0` in `.env`. Do **not** expose it to the
internet without a reverse proxy in front.

### 4. Run at startup with Task Scheduler

```powershell
$action  = New-ScheduledTaskAction -Execute "C:\gateway\val-gateway-rs.exe" `
             -WorkingDirectory "C:\gateway"
$trigger = New-ScheduledTaskTrigger -AtStartup
Register-ScheduledTask -TaskName "val-gateway" -Action $action `
    -Trigger $trigger -User "SYSTEM" -RunLevel Highest
```

The `WorkingDirectory` matters: the exe loads `.env` and creates
`gateway.db` in its working directory.

### 5. Run as a service with NSSM

[NSSM](https://nssm.cc) wraps the exe in a Windows service with automatic
restart on crash:

```powershell
nssm install val-gateway C:\gateway\val-gateway-rs.exe
nssm set val-gateway AppDirectory C:\gateway
nssm start val-gateway
```

Stop or remove with `nssm stop val-gateway` / `nssm remove val-gateway confirm`.
A graceful shutdown (Ctrl+C or service stop) drains in-flight requests so
their usage logs are written before exit.

### 6. Back up the SQLite database

The database runs in WAL mode. While the gateway is running, recent writes
live in `gateway.db-wal`, so back up **all three** files together, or stop
the service first for a single-file copy:

```powershell
# Simple: stop, copy, restart
nssm stop val-gateway
Copy-Item C:\gateway\gateway.db C:\backups\gateway-$(Get-Date -Format yyyyMMdd-HHmm).db
nssm start val-gateway

# Online: copy the whole set without stopping
$stamp = Get-Date -Format yyyyMMdd-HHmm
Copy-Item C:\gateway\gateway.db     C:\backups\gateway-$stamp.db
Copy-Item C:\gateway\gateway.db-wal C:\backups\gateway-$stamp.db-wal -ErrorAction SilentlyContinue
Copy-Item C:\gateway\gateway.db-shm C:\backups\gateway-$stamp.db-shm -ErrorAction SilentlyContinue
```

To schedule a daily stop-copy-start backup, wrap the three lines above in a
`.ps1` script and register it with `Register-ScheduledTask` (daily trigger).

### 7. Smoke test with Invoke-RestMethod

After creating at least one provider, upstream key, route, target, and
client key (via the web UI or the admin API below):

```powershell
$admin = "Bearer <ADMIN_TOKEN>"
$gw    = "Bearer sk-gw-..."

# Chat completion (OpenAI format)
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/chat/completions `
    -ContentType "application/json" -Headers @{ Authorization = $gw } `
    -Body '{"model":"my-alias","messages":[{"role":"user","content":"Hello"}]}'

# Anthropic format
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/messages `
    -ContentType "application/json" -Headers @{ Authorization = $gw } `
    -Body '{"model":"my-alias","max_tokens":256,"messages":[{"role":"user","content":"Hello"}]}'

# Admin: add a provider and an upstream key
Invoke-RestMethod -Method Post -Uri http://localhost:8000/admin/providers `
    -ContentType "application/json" -Headers @{ Authorization = $admin } `
    -Body '{"name":"openrouter","adapter_type":"openai_compat","base_url":"https://openrouter.ai/api/v1"}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/admin/providers/1/keys `
    -ContentType "application/json" -Headers @{ Authorization = $admin } `
    -Body '{"api_key":"sk-or-...","weight":1}'

# Admin: usage summary grouped by model
Invoke-RestMethod "http://localhost:8000/admin/usage/summary?group_by=model" -Headers @{ Authorization = $admin }
```

Streaming responses are SSE; for a quick manual check use `curl.exe -N`
(included in Windows 10/11) with the same JSON body plus
`"stream":true`, or point an existing OpenAI/Anthropic SDK at
`http://localhost:8000/v1` (or `/v1` with the Anthropic base URL scheme).

### 8. Admin web UI session notes

- Sign in at `http://localhost:8000/admin/ui` with `ADMIN_TOKEN`.
- The session is an **HttpOnly cookie** valid for 7 days; `POST /admin/ui/logout` clears it.
- The cookie is not `Secure`, which is fine on localhost but one more reason to keep the gateway behind localhost or a TLS-terminating reverse proxy.
- The UI's form actions re-call the admin REST handlers with your token; no separate permissions exist.
## Provider-specific request fields

Extra top-level fields in a `/v1/chat/completions` request are detected
automatically and forwarded verbatim to openai_compat upstreams. This is how
provider-specific options such as NVIDIA's `chat_template_kwargs` reach the
upstream model:

```json
{
  "model": "nemotron",
  "messages": [{ "role": "user", "content": "Hello" }],
  "chat_template_kwargs": { "enable_thinking": true }
}
```

Fields the gateway manages itself (`model`, `messages`, `stream`,
`max_tokens`, `temperature`) always win and are never overridden by extras.
The Anthropic and Gemini adapters ignore extras because their upstream
payload shapes differ.

## Response cache (exact match)

A route can opt in by setting `cache_ttl_seconds` (REST `cache_ttl_seconds`
field, or the UI form on the route). While it is set, the gateway answers
identical requests from its own SQLite table without contacting any upstream:

- The cache key is the SHA-256 of the wire format (`openai` or `anthropic`),
  the route id and the canonical request after the route's system prompt is
  applied, so messages, sampling parameters, tools, provider-specific extras
  and the stream flag all take part.
- Hits and misses are visible in the `X-Cache` response header (`HIT`/`MISS`);
  the header is absent when the route has no TTL set or the request bypassed.
- A client skips the cache for one call with `X-Cache: bypass`.
- Streaming responses are captured as their canonical event sequence and
  replayed through the original render path; cached SSE responses therefore
  repeat the id and timestamps of the original response.
- Cache hits are logged in `request_logs` with `cache_hit = 1` and zero token
  counts: no upstream call was made, so no tokens are charged to the client
  key.
- Entries expire against the route's current TTL (lowering the TTL shortens
  existing entries on the next read); storing prunes the route's expired rows,
  and `DELETE /admin/cache` or the dashboard's Purge cache button clears
  everything.
- The cache lives at the route level: retargeting a route or changing its
  system prompt produces new keys, but changing a target's upstream model does
  not invalidate existing entries.

## Client key limits

Limits are enforced on every `/v1/*` request (D8): `rpm` (in-memory fixed
window), `rpd`, `monthly_quota` (requests), `token_quota`, `budget` (monthly
cost from usage logs), and `allowed_routes` (comma-separated route names).
Exceeding a limit returns `429` (or `403` for a disallowed route) with
`X-RateLimit-Remaining-*` headers on both error and success responses.

## License

MIT