use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use rand::Rng;
use serde_json::{json, Value};
use sqlx::{Row, SqlitePool};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use crate::api::anthropic;
use crate::auth;
use crate::cache;
use crate::error::ApiError;
use crate::limits;
use crate::providers::{
    dispatch_chat, dispatch_chat_stream, CanonicalEvent, ChatRequest, ChatResponse, ImagePart,
    Usage,
};
use crate::router::{self, ResolvedRoute};
use crate::state::AppState;
use crate::usage::{self, LogEntry};

type EventStream = Pin<
    Box<
        dyn futures_util::Stream<Item = Result<CanonicalEvent, crate::providers::ProviderError>>
            + Send,
    >,
>;

fn db_error(e: sqlx::Error) -> ApiError {
    ApiError::internal(format!("database error: {e}"))
}

/// Session identity for key affinity (D5): explicit `X-Session-ID` header,
/// otherwise a hash of the first non-system message prefix.
fn session_id(headers: &HeaderMap, request: &ChatRequest) -> String {
    if let Some(value) = headers.get("x-session-id").and_then(|v| v.to_str().ok()) {
        let value = value.trim();
        if !value.is_empty() {
            return format!("s:{value}");
        }
    }
    let prefix: String = request
        .messages
        .iter()
        .find(|m| m.role != "system")
        .map(|m| m.content.chars().take(256).collect())
        .unwrap_or_default();
    format!("c:{}", auth::hash_key(&prefix))
}

fn random_request_id(prefix: &str) -> String {
    let bytes: [u8; 6] = rand::thread_rng().gen();
    format!("{prefix}-{}", hex::encode(bytes))
}

/// Top-level fields the canonical ChatRequest manages itself. Anything else
/// in a client's /v1/chat/completions body is provider-specific (e.g.
/// NVIDIA's `chat_template_kwargs`) and is forwarded to openai_compat
/// upstreams verbatim.
const MANAGED_REQUEST_FIELDS: [&str; 12] = [
    "model",
    "messages",
    "stream",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "extra",
    "tools",
    "tool_choice",
    "stop",
    "top_p",
    "top_k",
];

fn extra_fields(body: &Value) -> serde_json::Map<String, Value> {
    let mut extra = serde_json::Map::new();
    if let Some(object) = body.as_object() {
        for (key, value) in object {
            if !MANAGED_REQUEST_FIELDS.contains(&key.as_str()) {
                extra.insert(key.clone(), value.clone());
            }
        }
    }
    extra
}

/// Rewrites OpenAI multimodal message content in place: a content-part array
/// becomes the canonical string content plus an `images` field, so the
/// canonical ChatRequest can deserialize it. Text parts are joined with
/// newlines; `image_url` parts are collected (data URIs are split into
/// media type and base64 payload).
fn normalize_openai_messages(body: &mut Value) -> Result<(), ApiError> {
    let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return Ok(());
    };
    for message in messages {
        // Flatten OpenAI-shaped tool_calls into the canonical ToolCall layout
        // ({id, name, arguments}) so ChatMessage deserializes them; build_body
        // restores the OpenAI nesting for upstreams.
        if let Some(calls) = message.get_mut("tool_calls").and_then(|c| c.as_array_mut()) {
            for call in calls {
                let id = call["id"].as_str().unwrap_or_default().to_string();
                let name = call["function"]["name"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let arguments = call["function"]["arguments"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                *call = json!({"id": id, "name": name, "arguments": arguments});
            }
        }
        let parts = match message.get_mut("content").map(|c| c.take()) {
            Some(Value::Array(parts)) => parts,
            // Assistant tool-call turns carry `content: null` on the wire;
            // the canonical shape wants an empty string.
            Some(Value::Null) | None => {
                message["content"] = json!("");
                continue;
            }
            Some(other) => {
                message["content"] = other;
                continue;
            }
        };
        let mut text = Vec::new();
        let mut images = Vec::new();
        for part in parts {
            match part.get("type").and_then(|t| t.as_str()) {
                Some("text") => text.push(part["text"].as_str().unwrap_or_default().to_string()),
                Some("image_url") => {
                    let uri = part["image_url"]["url"].as_str().unwrap_or_default();
                    if uri.is_empty() {
                        return Err(ApiError::bad_request("image_url.url is required"));
                    }
                    let image = ImagePart::from_uri(uri);
                    images.push(match &image.url {
                        Some(url) => json!({"url": url}),
                        None => json!({"media_type": image.media_type, "data": image.data}),
                    });
                }
                Some(other) => {
                    return Err(ApiError::bad_request(format!(
                        "content part '{other}' is not supported yet"
                    )))
                }
                None => return Err(ApiError::bad_request("content part is missing a type")),
            }
        }
        message["content"] = Value::String(text.join("\n"));
        if !images.is_empty() {
            message["images"] = Value::Array(images);
        }
    }
    Ok(())
}

/// The upstream call a request was served by, for usage logging (Phase 6).
#[derive(Debug, Clone)]
struct Served {
    provider: String,
    key_id: i64,
    model: String,
}

/// Persists one request log row and, on success, accumulates the client
/// key's daily and monthly usage counters. Logging failures never fail the
/// request itself.
async fn persist_log(
    db: &SqlitePool,
    entry: LogEntry,
    client_key_id: Option<i64>,
    status: i64,
) -> f64 {
    match usage::log_request(db, &entry).await {
        Ok(cost) => {
            if status == 200 {
                if let Some(client_key_id) = client_key_id {
                    if let Err(error) = usage::record_client_usage(
                        db,
                        client_key_id,
                        entry.prompt_tokens,
                        entry.completion_tokens,
                        cost,
                    )
                    .await
                    {
                        tracing::warn!("client usage update failed: {error}");
                    }
                }
            }
            cost
        }
        Err(error) => {
            tracing::warn!("request log write failed: {error}");
            0.0
        }
    }
}

/// Streaming requests log when their event loop ends, so they carry their own
/// copy of the logging context.
#[derive(Debug, Clone)]
struct StreamLog {
    db: SqlitePool,
    route: String,
    served: Served,
    client_key_id: i64,
    started: Instant,
}

impl StreamLog {
    async fn write(&self, usage: Option<Usage>, status: i64) {
        let latency_ms = self.started.elapsed().as_millis() as i64;
        let entry = LogEntry {
            route: self.route.clone(),
            model: self.served.model.clone(),
            provider: Some(self.served.provider.clone()),
            key_id: Some(self.served.key_id),
            client_key_id: Some(self.client_key_id),
            prompt_tokens: usage.as_ref().map(|u| u.prompt_tokens).unwrap_or(0),
            completion_tokens: usage.as_ref().map(|u| u.completion_tokens).unwrap_or(0),
            cache_read_tokens: usage.as_ref().map(|u| u.cache_read_tokens).unwrap_or(0),
            latency_ms,
            status,
            cache_hit: false,
        };
        let _ = persist_log(&self.db, entry, Some(self.client_key_id), status).await;
    }
}

async fn log_failure(
    state: &AppState,
    route: &str,
    client_key_id: i64,
    error: &ApiError,
    latency_ms: i64,
) {
    let entry = LogEntry {
        route: route.to_string(),
        model: String::new(),
        provider: None,
        key_id: None,
        client_key_id: Some(client_key_id),
        prompt_tokens: 0,
        completion_tokens: 0,
        cache_read_tokens: 0,
        latency_ms,
        status: error.status_code().as_u16() as i64,
        cache_hit: false,
    };
    let status = entry.status;
    persist_log(&state.db, entry, Some(client_key_id), status).await;
}
/// Runs the canonical request against the route's targets in failover order.
///
/// Each attempt picks a fresh key from the provider pool; a failed attempt
/// puts its key into cooldown, so the next pick is always different. Upstream
/// failures count against the global attempt cap (D11).
async fn execute_non_stream(
    state: &AppState,
    route: &ResolvedRoute,
    request: &ChatRequest,
    session: &str,
) -> Result<(ChatResponse, Served), ApiError> {
    let mut last_failure: Option<String> = None;
    let ordered = crate::jev::order_targets(state, route, request, session).await;

    for (attempt_index, target) in ordered.into_iter().enumerate() {
        if attempt_index >= router::MAX_ATTEMPTS {
            break;
        }

        // Capability gate: skip targets that cannot serve this request
        // (e.g. image input to a non-vision model) without spending an
        // upstream attempt, so failover reaches a capable target.
        if let Some(reason) = target.rejection_reason(request) {
            last_failure = Some(reason);
            continue;
        }

        let Some(pool_key) = state
            .pool
            .select_affinity(target.provider_id, &target.rotation, Some(session))
            .await
            .map_err(db_error)?
        else {
            last_failure = Some("no available API key for the provider".to_string());
            continue;
        };

        let Some(api_key) = decrypt_key(state, pool_key.id).await? else {
            continue;
        };

        let mut upstream_request = request.clone();
        upstream_request.model = target.upstream_model.clone();
        match dispatch_chat(
            &state.http,
            &target.adapter_type,
            &target.base_url,
            &api_key,
            &upstream_request,
            target.relay_pool.as_deref(),
            attempt_index,
        )
        .await
        {
            Ok(response) => {
                state
                    .pool
                    .report_success(pool_key.id)
                    .await
                    .map_err(db_error)?;
                let served = Served {
                    provider: target.provider_name.clone(),
                    key_id: pool_key.id,
                    model: target.upstream_model.clone(),
                };
                return Ok((response, served));
            }
            Err(error) => {
                tracing::warn!(
                    provider_id = target.provider_id,
                    key_id = pool_key.id,
                    "{error}"
                );
                state
                    .pool
                    .report_failure(pool_key.id)
                    .await
                    .map_err(db_error)?;
                last_failure = Some(error.to_string());
            }
        }
    }

    Err(exhausted_error(&last_failure))
}

/// Opens a streaming call with failover up to the first successful event.
/// The client receives no bytes until an upstream is committed, so a broken
/// first attempt silently falls over to the next target.
async fn open_stream(
    state: &AppState,
    route: &ResolvedRoute,
    request: &ChatRequest,
    session: &str,
) -> Result<(EventStream, Served), ApiError> {
    let mut last_failure: Option<String> = None;
    let ordered = crate::jev::order_targets(state, route, request, session).await;

    for (attempt_index, target) in ordered.into_iter().enumerate() {
        if attempt_index >= router::MAX_ATTEMPTS {
            break;
        }

        // Capability gate: skip targets that cannot serve this request
        // (e.g. image input to a non-vision model) without spending an
        // upstream attempt, so failover reaches a capable target.
        if let Some(reason) = target.rejection_reason(request) {
            last_failure = Some(reason);
            continue;
        }

        let Some(pool_key) = state
            .pool
            .select_affinity(target.provider_id, &target.rotation, Some(session))
            .await
            .map_err(db_error)?
        else {
            last_failure = Some("no available API key for the provider".to_string());
            continue;
        };

        let Some(api_key) = decrypt_key(state, pool_key.id).await? else {
            continue;
        };

        let mut upstream_request = request.clone();
        upstream_request.model = target.upstream_model.clone();
        let stream = dispatch_chat_stream(
            &state.http,
            &target.adapter_type,
            &target.base_url,
            &api_key,
            &upstream_request,
            target.relay_pool.as_deref(),
            attempt_index,
        )
        .await
        .map_err(|error| {
            tracing::warn!(
                provider_id = target.provider_id,
                key_id = pool_key.id,
                "{error}"
            );
            last_failure = Some(error.to_string());
        })
        .ok();

        let Some(mut stream) = stream else { continue };

        // Commit only after the first event proves the upstream is healthy.
        match stream.next().await {
            Some(Ok(first)) => {
                state
                    .pool
                    .report_success(pool_key.id)
                    .await
                    .map_err(db_error)?;
                let committed = futures_util::stream::iter(vec![Ok(first)]);
                let served = Served {
                    provider: target.provider_name.clone(),
                    key_id: pool_key.id,
                    model: target.upstream_model.clone(),
                };
                return Ok((Box::pin(committed.chain(stream)), served));
            }
            Some(Err(error)) => {
                state
                    .pool
                    .report_failure(pool_key.id)
                    .await
                    .map_err(db_error)?;
                last_failure = Some(error.to_string());
            }
            None => {
                state
                    .pool
                    .report_failure(pool_key.id)
                    .await
                    .map_err(db_error)?;
                last_failure = Some("upstream stream closed without events".to_string());
            }
        }
    }

    Err(exhausted_error(&last_failure))
}

/// Decrypts a key by id. A missing row or undecryptable (poisoned) key must
/// not fail the whole request: it returns `None` so the failover loop moves
/// on to the next target without cooldown (the problem is not the upstream).
/// Database errors still propagate.
async fn decrypt_key(state: &AppState, key_id: i64) -> Result<Option<String>, ApiError> {
    let Some(row) = sqlx::query("SELECT encrypted_key FROM api_keys WHERE id = ?")
        .bind(key_id)
        .fetch_optional(&state.db)
        .await
        .map_err(db_error)?
    else {
        tracing::warn!(
            key_id,
            "pool returned a key that no longer exists; skipping"
        );
        return Ok(None);
    };
    let encrypted_key: String = row.get("encrypted_key");
    let bytes = match crate::crypto::decrypt(&state.config.encryption_key, &encrypted_key) {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(key_id, "upstream key decryption failed; skipping: {e}");
            return Ok(None);
        }
    };
    match String::from_utf8(bytes) {
        Ok(key) => Ok(Some(key)),
        Err(_) => {
            tracing::warn!(
                key_id,
                "decrypted upstream key is not valid UTF-8; skipping"
            );
            Ok(None)
        }
    }
}

fn exhausted_error(last_failure: &Option<String>) -> ApiError {
    let detail = last_failure
        .as_deref()
        .map(|e| format!("; last error: {e}"))
        .unwrap_or_default();
    ApiError::unavailable(format!("all targets and keys failed{detail}"))
}

/// Cache identity for one request (D5 later phase): present only when the
/// route opted in with a positive TTL and the client did not send
/// `X-Cache: bypass`.
#[derive(Clone)]
struct CacheContext {
    key: String,
    ttl_seconds: i64,
    route_id: i64,
    route_name: String,
    format: &'static str,
}

impl CacheContext {
    fn for_request(
        format: &'static str,
        headers: &HeaderMap,
        route: &ResolvedRoute,
        request: &ChatRequest,
    ) -> Option<CacheContext> {
        if route.cache_ttl_seconds <= 0 || cache::is_bypass(headers) {
            return None;
        }
        Some(CacheContext {
            key: cache::cache_key(format, route.id, request),
            ttl_seconds: route.cache_ttl_seconds,
            route_id: route.id,
            route_name: route.name.clone(),
            format,
        })
    }

    async fn lookup(&self, state: &AppState) -> Option<cache::CachedResponse> {
        match cache::lookup(&state.db, &self.key, self.ttl_seconds).await {
            Ok(hit) => hit,
            Err(error) => {
                tracing::warn!("response cache lookup failed: {error}");
                None
            }
        }
    }

    async fn store(&self, db: &SqlitePool, model: &str, body: &str) {
        let entry = cache::Entry {
            key: &self.key,
            route_id: self.route_id,
            route_name: &self.route_name,
            format: self.format,
        };
        if let Err(error) = cache::store(db, &entry, model, body, self.ttl_seconds).await {
            tracing::warn!("response cache store failed: {error}");
        }
    }
}

fn cache_header(response: &mut axum::response::Response, hit: bool) {
    let value = if hit { "HIT" } else { "MISS" };
    if let Ok(value) = axum::http::HeaderValue::from_str(value) {
        response.headers_mut().insert(
            axum::http::header::HeaderName::from_static("x-cache"),
            value,
        );
    }
}

/// Persists a cache hit in request_logs with zero token counts: the response
/// was served locally, so no upstream tokens were spent and the client key is
/// not charged.
async fn log_cache_hit(
    state: &AppState,
    route: &str,
    model: &str,
    client_key_id: i64,
    latency_ms: i64,
) {
    persist_log(
        &state.db,
        LogEntry {
            route: route.to_string(),
            model: model.to_string(),
            provider: None,
            key_id: None,
            client_key_id: Some(client_key_id),
            prompt_tokens: 0,
            completion_tokens: 0,
            cache_read_tokens: 0,
            latency_ms,
            status: 200,
            cache_hit: true,
        },
        Some(client_key_id),
        200,
    )
    .await;
}

/// Accumulates canonical events while the client consumes the stream, so a
/// cache-enabled route can store the finished sequence and replay it through
/// the original render path later. A stream that errors or ends without a
/// Finish event is never stored.
struct StreamCapture {
    db: SqlitePool,
    context: CacheContext,
    model: String,
    events: Vec<CanonicalEvent>,
    stored: bool,
}

impl StreamCapture {
    async fn persist(&mut self) {
        self.stored = true;
        let body = match serde_json::to_string(&self.events) {
            Ok(body) => body,
            Err(error) => {
                tracing::warn!("response cache serialization failed: {error}");
                return;
            }
        };
        self.context.store(&self.db, &self.model, &body).await;
    }
}

fn capture_stream(mut inner: EventStream, mut capture: StreamCapture) -> EventStream {
    Box::pin(async_stream::stream! {
        while let Some(item) = inner.next().await {
            match item {
                Ok(event) => {
                    if !capture.stored {
                        let finished = matches!(event, CanonicalEvent::Finish { .. });
                        capture.events.push(event.clone());
                        if finished {
                            capture.persist().await;
                        }
                    }
                    yield Ok(event);
                }
                Err(error) => {
                    capture.stored = true;
                    yield Err(error);
                }
            }
        }
    })
}

/// Maps OpenAI's newer `max_completion_tokens` onto the canonical
/// `max_tokens` when the client sent only the former.
fn map_max_completion_tokens(body: &mut Value) {
    if body.get("max_tokens").is_none() {
        if let Some(completion) = body.get("max_completion_tokens").cloned() {
            body["max_tokens"] = completion;
        }
    }
}

/// POST /v1/chat/completions (OpenAI format, stream and non-stream).
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    let client_key = auth::require_client_key(&state.db, &headers).await?;

    // Collect extras before parsing so the client body is parsed exactly once
    // (from_value consumes it; cloning it would deep-copy the whole payload).
    let extra = extra_fields(&body);
    let mut body = body;
    // OpenAI's newer max_completion_tokens maps onto the canonical max_tokens.
    map_max_completion_tokens(&mut body);
    normalize_openai_messages(&mut body)?;
    let mut request: ChatRequest = serde_json::from_value(body)
        .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    request.extra = extra;

    let route = router::resolve(&state.db, &request.model).await?;
    let Some(route) = route else {
        return Err(ApiError::not_found(format!(
            "model '{}' not found",
            request.model
        )));
    };
    if route.targets.is_empty() {
        return Err(ApiError::unavailable("route has no enabled targets"));
    }
    if request.has_images() && !route.targets.iter().any(|t| t.supports_vision) {
        return Err(ApiError::bad_request(format!(
            "no target for route '{}' supports vision input; mark a target as vision-capable in the admin UI",
            route.name
        )));
    }
    let session = session_id(&headers, &request);
    route.apply_system_prompt(&mut request);
    route.apply_default_extra(&mut request);

    let remaining = match limits::enforce_limits(&state, &client_key, Some(&route.name)).await {
        Ok(remaining) => remaining,
        Err(response) => return Ok(response),
    };

    let cache_context = CacheContext::for_request("openai", &headers, &route, &request);
    let started = Instant::now();

    if request.stream {
        if let Some(context) = &cache_context {
            if let Some(hit) = context.lookup(&state).await {
                match serde_json::from_str::<Vec<CanonicalEvent>>(&hit.body) {
                    Ok(events) => {
                        let latency_ms = started.elapsed().as_millis() as i64;
                        log_cache_hit(&state, &route.name, &hit.model, client_key.id, latency_ms)
                            .await;
                        let replay: EventStream =
                            Box::pin(futures_util::stream::iter(events.into_iter().map(Ok)));
                        let stream = render_openai_stream(request.model.clone(), replay, None);
                        let mut response = Sse::new(stream)
                            .keep_alive(KeepAlive::default())
                            .into_response();
                        cache_header(&mut response, true);
                        response.headers_mut().extend(remaining.headers());
                        return Ok(response);
                    }
                    Err(error) => {
                        tracing::warn!(
                            "response cache body is not a valid event sequence; serving fresh: {error}"
                        );
                    }
                }
            }
        }
        let (events, served) = open_stream(&state, &route, &request, &session).await?;
        let events = match &cache_context {
            Some(context) => capture_stream(
                events,
                StreamCapture {
                    db: state.db.clone(),
                    context: context.clone(),
                    model: served.model.clone(),
                    events: Vec::new(),
                    stored: false,
                },
            ),
            None => events,
        };
        let log = StreamLog {
            db: state.db.clone(),
            route: route.name.clone(),
            served,
            client_key_id: client_key.id,
            started,
        };
        let stream = render_openai_stream(request.model.clone(), events, Some(log));
        let mut response = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        if cache_context.is_some() {
            cache_header(&mut response, false);
        }
        response.headers_mut().extend(remaining.headers());
        return Ok(response);
    }

    if let Some(context) = &cache_context {
        if let Some(hit) = context.lookup(&state).await {
            let latency_ms = started.elapsed().as_millis() as i64;
            log_cache_hit(&state, &route.name, &hit.model, client_key.id, latency_ms).await;
            let mut response = (
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                hit.body,
            )
                .into_response();
            cache_header(&mut response, true);
            response.headers_mut().extend(remaining.headers());
            return Ok(response);
        }
    }

    match execute_non_stream(&state, &route, &request, &session).await {
        Ok((response, served)) => {
            let latency_ms = started.elapsed().as_millis() as i64;
            let cost = persist_log(
                &state.db,
                LogEntry {
                    route: route.name.clone(),
                    model: served.model.clone(),
                    provider: Some(served.provider.clone()),
                    key_id: Some(served.key_id),
                    client_key_id: Some(client_key.id),
                    prompt_tokens: response.usage.prompt_tokens,
                    completion_tokens: response.usage.completion_tokens,
                    cache_read_tokens: response.usage.cache_read_tokens,
                    latency_ms,
                    status: 200,
                    cache_hit: false,
                },
                Some(client_key.id),
                200,
            )
            .await;
            log_served(&route.name, &served, &response.usage, latency_ms, cost);

            let mut message = json!({"role": "assistant", "content": response.content});
            if !response.tool_calls.is_empty() {
                message["tool_calls"] = json!(response
                    .tool_calls
                    .iter()
                    .map(|call| json!({
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments}
                    }))
                    .collect::<Vec<_>>());
            }
            let mut choice = json!({
                "index": 0,
                "message": message,
                "finish_reason": response.finish_reason,
            });
            if let Some(logprobs) = &response.logprobs {
                choice["logprobs"] = logprobs.clone();
            }
            let payload = json!({
                "id": random_request_id("chatcmpl"),
                "object": "chat.completion",
                "created": auth::unix_now(),
                "model": request.model,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.prompt_tokens + response.usage.completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": response.usage.cache_read_tokens,
                    },
                }
            });
            let body = payload.to_string();
            if let Some(context) = &cache_context {
                context.store(&state.db, &served.model, &body).await;
            }
            let mut response = (
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                body,
            )
                .into_response();
            if cache_context.is_some() {
                cache_header(&mut response, false);
            }
            response.headers_mut().extend(remaining.headers());
            Ok(response)
        }
        Err(error) => {
            let latency_ms = started.elapsed().as_millis() as i64;
            log_failure(&state, &route.name, client_key.id, &error, latency_ms).await;
            Err(error)
        }
    }
}

/// POST /v1/messages (Anthropic format, stream and non-stream).
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    let client_key = auth::require_client_key(&state.db, &headers).await?;

    let mut request = anthropic::parse_request(&body)?;
    let session = session_id(&headers, &request);
    let route = router::resolve(&state.db, &request.model).await?;
    let Some(route) = route else {
        return Err(ApiError::not_found(format!(
            "model '{}' not found",
            request.model
        )));
    };
    if route.targets.is_empty() {
        return Err(ApiError::unavailable("route has no enabled targets"));
    }
    if request.has_images() && !route.targets.iter().any(|t| t.supports_vision) {
        return Err(ApiError::bad_request(format!(
            "no target for route '{}' supports vision input; mark a target as vision-capable in the admin UI",
            route.name
        )));
    }
    route.apply_system_prompt(&mut request);
    route.apply_default_extra(&mut request);

    let remaining = match limits::enforce_limits(&state, &client_key, Some(&route.name)).await {
        Ok(remaining) => remaining,
        Err(response) => return Ok(response),
    };

    let cache_context = CacheContext::for_request("anthropic", &headers, &route, &request);
    let started = Instant::now();

    if request.stream {
        if let Some(context) = &cache_context {
            if let Some(hit) = context.lookup(&state).await {
                match serde_json::from_str::<Vec<CanonicalEvent>>(&hit.body) {
                    Ok(events) => {
                        let latency_ms = started.elapsed().as_millis() as i64;
                        log_cache_hit(&state, &route.name, &hit.model, client_key.id, latency_ms)
                            .await;
                        let replay: EventStream =
                            Box::pin(futures_util::stream::iter(events.into_iter().map(Ok)));
                        let stream = render_anthropic_stream(request.model.clone(), replay, None);
                        let mut response = Sse::new(stream)
                            .keep_alive(KeepAlive::default())
                            .into_response();
                        cache_header(&mut response, true);
                        response.headers_mut().extend(remaining.headers());
                        return Ok(response);
                    }
                    Err(error) => {
                        tracing::warn!(
                            "response cache body is not a valid event sequence; serving fresh: {error}"
                        );
                    }
                }
            }
        }
        let (events, served) = open_stream(&state, &route, &request, &session).await?;
        let events = match &cache_context {
            Some(context) => capture_stream(
                events,
                StreamCapture {
                    db: state.db.clone(),
                    context: context.clone(),
                    model: served.model.clone(),
                    events: Vec::new(),
                    stored: false,
                },
            ),
            None => events,
        };
        let log = StreamLog {
            db: state.db.clone(),
            route: route.name.clone(),
            served,
            client_key_id: client_key.id,
            started,
        };
        let stream = render_anthropic_stream(request.model.clone(), events, Some(log));
        let mut response = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        if cache_context.is_some() {
            cache_header(&mut response, false);
        }
        response.headers_mut().extend(remaining.headers());
        return Ok(response);
    }

    if let Some(context) = &cache_context {
        if let Some(hit) = context.lookup(&state).await {
            let latency_ms = started.elapsed().as_millis() as i64;
            log_cache_hit(&state, &route.name, &hit.model, client_key.id, latency_ms).await;
            let mut response = (
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                hit.body,
            )
                .into_response();
            cache_header(&mut response, true);
            response.headers_mut().extend(remaining.headers());
            return Ok(response);
        }
    }

    match execute_non_stream(&state, &route, &request, &session).await {
        Ok((response, served)) => {
            let latency_ms = started.elapsed().as_millis() as i64;
            persist_log(
                &state.db,
                LogEntry {
                    route: route.name.clone(),
                    model: served.model.clone(),
                    provider: Some(served.provider.clone()),
                    key_id: Some(served.key_id),
                    client_key_id: Some(client_key.id),
                    prompt_tokens: response.usage.prompt_tokens,
                    completion_tokens: response.usage.completion_tokens,
                    cache_read_tokens: response.usage.cache_read_tokens,
                    latency_ms,
                    status: 200,
                    cache_hit: false,
                },
                Some(client_key.id),
                200,
            )
            .await;
            log_served(&route.name, &served, &response.usage, latency_ms, 0.0);

            let payload =
                anthropic::render_response(&request.model, &random_request_id("msg"), &response);
            let body = payload.to_string();
            if let Some(context) = &cache_context {
                context.store(&state.db, &served.model, &body).await;
            }
            let mut response = (
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                body,
            )
                .into_response();
            if cache_context.is_some() {
                cache_header(&mut response, false);
            }
            response.headers_mut().extend(remaining.headers());
            Ok(response)
        }
        Err(error) => {
            let latency_ms = started.elapsed().as_millis() as i64;
            log_failure(&state, &route.name, client_key.id, &error, latency_ms).await;
            Err(error)
        }
    }
}

/// GET /v1/models: lists enabled routes (aliases) in the OpenAI models shape.
pub async fn list_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    auth::require_client_key(&state.db, &headers).await?;

    let rows = sqlx::query("SELECT name FROM routes WHERE enabled = 1 ORDER BY name")
        .fetch_all(&state.db)
        .await
        .map_err(db_error)?;

    let data: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "id": row.get::<String, _>("name"),
                "object": "model",
                "owned_by": "val-gateway",
            })
        })
        .collect();

    Ok(Json(json!({"object": "list", "data": data})))
}

fn log_served(route: &str, served: &Served, usage: &Usage, latency_ms: i64, cost: f64) {
    tracing::info!(
        route,
        provider = served.provider,
        model = served.model,
        prompt_tokens = usage.prompt_tokens,
        completion_tokens = usage.completion_tokens,
        cache_read_tokens = usage.cache_read_tokens,
        latency_ms,
        cost,
        "chat completion served"
    );
}

fn render_openai_stream(
    model: String,
    mut events: EventStream,
    log: Option<StreamLog>,
) -> impl futures_util::Stream<Item = Result<Event, Infallible>> {
    let request_id = random_request_id("chatcmpl");
    let created = auth::unix_now();
    async_stream::stream! {
        let chunk = |delta: Value, finish_reason: Value| {
            json!({
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
            })
            .to_string()
        };
        yield Ok(Event::default().data(chunk(json!({"role": "assistant"}), Value::Null)));

        let mut final_usage: Option<Usage> = None;
        let mut status: i64 = 200;
        while let Some(item) = events.next().await {
            match item {
                Ok(CanonicalEvent::Delta { content }) => {
                    yield Ok(Event::default().data(chunk(json!({"content": content}), Value::Null)));
                }
                Ok(CanonicalEvent::Reasoning { content }) => {
                    yield Ok(Event::default().data(chunk(json!({"reasoning_content": content}), Value::Null)));
                }
                Ok(CanonicalEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments,
                }) => {
                    let mut call = json!({"index": index, "type": "function"});
                    if let Some(id) = id {
                        call["id"] = json!(id);
                    }
                    if name.is_some() || !arguments.is_empty() {
                        let mut function = json!({});
                        if let Some(name) = name {
                            function["name"] = json!(name);
                        }
                        if !arguments.is_empty() {
                            function["arguments"] = json!(arguments);
                        }
                        call["function"] = function;
                    }
                    yield Ok(Event::default().data(chunk(
                        json!({"tool_calls": [call]}),
                        Value::Null,
                    )));
                }
                Ok(CanonicalEvent::Finish {
                    finish_reason,
                    usage,
                    logprobs,
                }) => {
                    if let Some(logprobs) = logprobs {
                        yield Ok(Event::default().data(chunk(
                            json!({"logprobs": logprobs}),
                            Value::Null,
                        )));
                    }
                    let mut final_chunk = chunk(json!({}), json!(finish_reason));
                    if let Some(usage) = usage {
                        let mut value = serde_json::from_str::<Value>(&final_chunk).expect("valid chunk json");
                        value["usage"] = json!({
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": usage.cache_read_tokens},
                        });
                        final_chunk = value.to_string();
                        final_usage = Some(usage);
                    }
                    yield Ok(Event::default().data(final_chunk));
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                Err(error) => {
                    yield Ok(Event::default().data(
                        json!({"error": {"message": error.to_string()}}).to_string(),
                    ));
                    status = 502;
                    break;
                }
            }
        }
        if let Some(log) = log {
            log.write(final_usage, status).await;
        }
    }
}

fn render_anthropic_stream(
    model: String,
    mut events: EventStream,
    log: Option<StreamLog>,
) -> impl futures_util::Stream<Item = Result<Event, Infallible>> {
    let request_id = random_request_id("msg");
    async_stream::stream! {
        let event = |name: &str, data: Value| Ok(Event::default().event(name).data(data.to_string()));
        yield event("message_start", json!({
            "type": "message_start",
            "message": {
                "id": request_id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_sequence": Value::Null,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        }));

        // Blocks are opened lazily: a reasoning trace opens a thinking block
        // first; the first text delta closes it (when present) and opens the
        // text block at the next index, matching the Anthropic event shape.
        let mut next_index: u64 = 0;
        let mut thinking_index: Option<u64> = None;
        let mut text_index: Option<u64> = None;
        // Anthropic clients assume thinking blocks precede text and tool_use.
        // Some upstreams emit reasoning after the answer text; re-emitting it
        // would end the message on a trailing thinking block (empty -p output,
        // answers that vanish in the UI), so late reasoning is dropped here.
        let mut output_started = false;
        let mut saw_tool_calls = false;
        // (tool_index, block_index, id, name, buffered argument fragments)
        let mut tool_blocks: Vec<(usize, Option<u64>, String, String, String)> = Vec::new();

        let mut input_tokens: u64 = 0;
        let mut cache_read_tokens: u64 = 0;
        let mut output_tokens: u64 = 0;
        let mut stop_reason = "end_turn";
        let mut upstream_failed = false;

        while let Some(item) = events.next().await {
            match item {
                Ok(CanonicalEvent::Reasoning { content }) => {
                    if output_started {
                        continue;
                    }
                    if thinking_index.is_none() {
                        yield event("content_block_start", json!({
                            "type": "content_block_start", "index": next_index,
                            "content_block": {"type": "thinking", "thinking": ""}
                        }));
                        thinking_index = Some(next_index);
                        next_index += 1;
                    }
                    yield event("content_block_delta", json!({
                        "type": "content_block_delta", "index": thinking_index.unwrap(),
                        "delta": {"type": "thinking_delta", "thinking": content}
                    }));
                }
                Ok(CanonicalEvent::Delta { content }) => {
                    if text_index.is_none() {
                        if let Some(index) = thinking_index.take() {
                            yield event("content_block_stop", json!({
                                "type": "content_block_stop", "index": index
                            }));
                        }
                        yield event("content_block_start", json!({
                            "type": "content_block_start", "index": next_index,
                            "content_block": {"type": "text", "text": ""}
                        }));
                        text_index = Some(next_index);
                        next_index += 1;
                        output_started = true;
                    }
                    yield event("content_block_delta", json!({
                        "type": "content_block_delta", "index": text_index.unwrap(),
                        "delta": {"type": "text_delta", "text": content}
                    }));
                }
                Ok(CanonicalEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments,
                }) => {
                    // A tool_use block opens once the call's id and name are
                    // both known (they may span fragments); argument fragments
                    // before that are buffered, after that streamed through.
                    let entry = match tool_blocks
                        .iter_mut()
                        .find(|(tool, ..)| *tool == index)
                    {
                        Some(entry) => entry,
                        None => {
                            tool_blocks.push((index, None, String::new(), String::new(), String::new()));
                            tool_blocks.last_mut().unwrap()
                        }
                    };
                    if let Some(id) = id {
                        entry.2 = id;
                    }
                    if let Some(name) = name {
                        entry.3.push_str(&name);
                    }
                    if entry.1.is_none() && !entry.2.is_empty() && !entry.3.is_empty() {
                        for open in [text_index, thinking_index].into_iter().flatten() {
                            yield event("content_block_stop", json!({
                                "type": "content_block_stop", "index": open
                            }));
                        }
                        text_index = None;
                        thinking_index = None;
                        yield event("content_block_start", json!({
                            "type": "content_block_start", "index": next_index,
                            "content_block": {"type": "tool_use", "id": entry.2, "name": entry.3, "input": {}}
                        }));
                        entry.1 = Some(next_index);
                        next_index += 1;
                        output_started = true;
                        saw_tool_calls = true;
                    }
                    if let Some(block) = entry.1 {
                        let mut partial = std::mem::take(&mut entry.4);
                        partial.push_str(&arguments);
                        if !partial.is_empty() {
                            yield event("content_block_delta", json!({
                                "type": "content_block_delta", "index": block,
                                "delta": {"type": "input_json_delta", "partial_json": partial}
                            }));
                        }
                    } else if !arguments.is_empty() {
                        entry.4.push_str(&arguments);
                    }
                }
                Ok(CanonicalEvent::Finish {
                    finish_reason,
                    usage,
                    // The Anthropic wire format has no logprobs; dropped here.
                    logprobs: _,
                }) => {
                    stop_reason = if saw_tool_calls {
                        "tool_use"
                    } else {
                        anthropic::map_stop_reason(&finish_reason)
                    };
                    if let Some(usage) = usage {
                        input_tokens = usage.prompt_tokens.saturating_sub(usage.cache_read_tokens);
                        cache_read_tokens = usage.cache_read_tokens;
                        output_tokens = usage.completion_tokens;
                    }
                    break;
                }
                Err(error) => {
                    yield event("error", json!({
                        "type": "error",
                        "error": {"type": "upstream_error", "message": error.to_string()}
                    }));
                    upstream_failed = true;
                    break;
                }
            }
        }

        if !upstream_failed {
            for index in [text_index, thinking_index].into_iter().flatten() {
                yield event("content_block_stop", json!({
                    "type": "content_block_stop", "index": index
                }));
            }
            for (_, block, ..) in tool_blocks.iter() {
                if let Some(block) = block {
                    yield event("content_block_stop", json!({
                        "type": "content_block_stop", "index": block
                    }));
                }
            }
            yield event("message_delta", json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                "usage": {
                    "output_tokens": output_tokens,
                    "cache_read_input_tokens": cache_read_tokens,
                }
            }));
            yield event("message_stop", json!({"type": "message_stop"}));
        }

        let usage = (!upstream_failed).then(|| Usage {
            prompt_tokens: input_tokens + cache_read_tokens,
            completion_tokens: output_tokens,
            cache_read_tokens,
        });
        let status: i64 = if upstream_failed { 502 } else { 200 };
        if let Some(log) = log {
            log.write(usage, status).await;
        }
    }
}

#[cfg(test)]
mod extra_field_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extra_fields_captures_unknown_and_skips_managed() {
        let body = json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": true},
            "top_p": 0.95
        });

        let extra = extra_fields(&body);
        // top_p is a managed canonical field now, so only the provider-specific
        // key lands in extra.
        assert_eq!(extra.len(), 1);
        assert_eq!(extra["chat_template_kwargs"]["enable_thinking"], true);
        assert!(extra.get("top_p").is_none());
        assert!(extra.get("model").is_none());
        assert!(extra.get("messages").is_none());
        assert!(extra.get("max_tokens").is_none());
    }

    #[test]
    fn extra_fields_is_empty_for_managed_only_body() {
        let body = json!({"model": "x", "messages": [], "stream": true});
        assert!(extra_fields(&body).is_empty());
    }

    #[test]
    fn maps_max_completion_tokens_onto_max_tokens() {
        let mut body = json!({
            "model": "m",
            "messages": [],
            "max_completion_tokens": 2048,
            "top_p": 0.9,
            "stop": ["SELESAI"],
            "top_k": 40
        });
        // All four are managed now: none of them may leak into extra.
        assert_eq!(extra_fields(&body).len(), 0);
        map_max_completion_tokens(&mut body);
        assert_eq!(body["max_tokens"], 2048);
        // The leftover key is inert: it is excluded from extra by the managed
        // field list and never emitted by build_body.

        // An explicit max_tokens wins and max_completion_tokens is ignored.
        let mut body = json!({"max_tokens": 128, "max_completion_tokens": 4096});
        map_max_completion_tokens(&mut body);
        assert_eq!(body["max_tokens"], 128);
    }

    #[test]
    fn normalize_openai_messages_splits_multimodal_content() {
        let mut body = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "one"},
                    {"type": "text", "text": "two"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
                    {"type": "image_url", "image_url": {"url": "https://example.test/cat.png"}}
                ]},
                {"role": "user", "content": "plain"}
            ]
        });
        normalize_openai_messages(&mut body).unwrap();

        let first = &body["messages"][0];
        assert_eq!(first["content"], "one\ntwo");
        assert_eq!(first["images"][0]["media_type"], "image/png");
        assert_eq!(first["images"][0]["data"], "aGk=");
        assert_eq!(first["images"][1]["url"], "https://example.test/cat.png");
        assert_eq!(body["messages"][1]["content"], "plain");
        assert!(body["messages"][1].get("images").is_none());
    }

    #[test]
    fn normalize_openai_messages_rejects_unknown_parts() {
        let mut body = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}
            ]
        });
        let error = normalize_openai_messages(&mut body).unwrap_err();
        assert!(error.to_string().contains("not supported yet"));
    }
}

#[cfg(test)]
mod failover_tests {
    use super::*;
    use axum::extract::State;
    use serde_json::json;

    async fn app_state() -> Arc<AppState> {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        sqlx::migrate!("./migrations").run(&pool).await.unwrap();
        let config = crate::config::Config {
            host: "127.0.0.1".to_string(),
            port: 0,
            database_url: "sqlite::memory:".to_string(),
            encryption_key: [7u8; 32],
            admin_token: "test-admin-token-0123456789".to_string(),
            connect_timeout_secs: 5,
            read_timeout_secs: 60,
        };
        AppState::new(pool, config).unwrap()
    }

    async fn seed_route_with_poisoned_key(state: &AppState, route: &str) {
        let provider = sqlx::query(
            "INSERT INTO providers (name, adapter_type, base_url, rotation) \
             VALUES ('poisoned-provider', 'openai_compat', 'http://127.0.0.1:9/v1', 'round_robin')",
        )
        .execute(&state.db)
        .await
        .unwrap();
        let provider_id = provider.last_insert_rowid();
        // A stored ciphertext that cannot be decrypted with the configured key.
        sqlx::query("INSERT INTO api_keys (provider_id, encrypted_key, weight) VALUES (?, 'not-a-valid-ciphertext', 1)")
            .bind(provider_id)
            .execute(&state.db)
            .await
            .unwrap();
        let route_row = sqlx::query(
            "INSERT INTO routes (name, system_prompt, system_prompt_mode, enabled) \
             VALUES (?, '', 'off', 1)",
        )
        .bind(route)
        .execute(&state.db)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO route_targets (route_id, provider_id, upstream_model, priority, weight) \
             VALUES (?, ?, 'upstream-model', 1, 1)",
        )
        .bind(route_row.last_insert_rowid())
        .bind(provider_id)
        .execute(&state.db)
        .await
        .unwrap();
        sqlx::query("INSERT INTO client_keys (name, key_hash, enabled) VALUES ('test', ?, 1)")
            .bind(crate::auth::hash_key("sk-gw-failover-test"))
            .execute(&state.db)
            .await
            .unwrap();
    }

    /// A poisoned (undecryptable) upstream key must fail over, not fail the
    /// whole request with an internal error. Baseline regression: this used
    /// to return 500 instead of exhausting targets with 503.
    #[tokio::test]
    async fn poisoned_key_skips_without_failing_the_request() {
        let state = app_state().await;
        seed_route_with_poisoned_key(&state, "poisoned").await;

        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer sk-gw-failover-test".parse().unwrap(),
        );
        let body = json!({
            "model": "poisoned",
            "messages": [{"role": "user", "content": "hi"}]
        });

        let result = chat_completions(State(state.clone()), headers, Json(body)).await;

        let error = result.expect_err("no usable key exists, so this must fail");
        assert_eq!(
            error.status_code(),
            503,
            "expected failover exhaustion, got a different error"
        );

        // The poisoned key was skipped, not punished: still active, no cooldown.
        let (status, cooldown): (String, Option<i64>) =
            sqlx::query_as("SELECT status, cooldown_until FROM api_keys")
                .fetch_one(&state.db)
                .await
                .unwrap();
        assert_eq!(status, "active");
        assert!(cooldown.is_none());
    }
}

#[cfg(test)]
mod stream_render_tests {
    use super::*;
    use http_body_util::BodyExt;

    fn canonical_events() -> EventStream {
        let events: Vec<Result<CanonicalEvent, crate::providers::ProviderError>> = vec![
            Ok(CanonicalEvent::Reasoning {
                content: "pondering".to_string(),
            }),
            Ok(CanonicalEvent::Delta {
                content: "answer".to_string(),
            }),
            Ok(CanonicalEvent::Finish {
                finish_reason: "stop".to_string(),
                usage: Some(Usage {
                    prompt_tokens: 5,
                    completion_tokens: 3,
                    cache_read_tokens: 0,
                }),
                logprobs: None,
            }),
        ];
        Box::pin(futures_util::stream::iter(events))
    }

    async fn sse_lines(stream: EventStream, anthropic: bool) -> Vec<(String, Value)> {
        let log = StreamLog {
            db: sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap(),
            route: "test".to_string(),
            served: Served {
                provider: "p".to_string(),
                key_id: 1,
                model: "m".to_string(),
            },
            client_key_id: 1,
            started: std::time::Instant::now(),
        };
        let response = if anthropic {
            Sse::new(render_anthropic_stream("m".to_string(), stream, Some(log))).into_response()
        } else {
            Sse::new(render_openai_stream("m".to_string(), stream, Some(log))).into_response()
        };
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        let mut lines = Vec::new();
        for block in text.split("\n\n") {
            let mut name = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(rest) = line.strip_prefix("event: ") {
                    name = rest.to_string();
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data = rest.to_string();
                }
            }
            if !data.is_empty() && data != "[DONE]" {
                lines.push((name, serde_json::from_str(&data).unwrap()));
            }
        }
        lines
    }

    #[tokio::test]
    async fn openai_stream_forwards_reasoning_content() {
        let lines = sse_lines(canonical_events(), false).await;
        let reasoning: Vec<&Value> = lines
            .iter()
            .filter_map(|(_, data)| {
                if data["choices"][0]["delta"]["reasoning_content"].is_string() {
                    Some(&data["choices"][0]["delta"]["reasoning_content"])
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reasoning.len(), 1);
        assert!(lines
            .iter()
            .any(|(_, data)| { data["choices"][0]["delta"]["content"] == "answer" }));
    }

    #[tokio::test]
    async fn anthropic_stream_emits_thinking_then_text_blocks() {
        let lines = sse_lines(canonical_events(), true).await;
        let kinds: Vec<(String, Value)> = lines
            .iter()
            .filter_map(|(name, data)| {
                let block = &data["content_block"];
                if block.is_object() {
                    Some((name.clone(), block["type"].clone()))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("content_block_start".to_string(), json!("thinking")),
                ("content_block_start".to_string(), json!("text")),
            ]
        );

        let deltas: Vec<Value> = lines
            .iter()
            .filter_map(|(_, data)| {
                if data["type"] == "content_block_delta" {
                    Some(data["delta"].clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(deltas[0]["type"], "thinking_delta");
        assert_eq!(deltas[0]["thinking"], "pondering");
        assert_eq!(deltas[1]["type"], "text_delta");
        assert_eq!(deltas[1]["text"], "answer");

        // thinking block closed before the text block opened.
        let stops: Vec<u64> = lines
            .iter()
            .filter_map(|(_, data)| {
                if data["type"] == "content_block_stop" {
                    Some(data["index"].as_u64().unwrap())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(stops, vec![0, 1]);
    }

    #[tokio::test]
    async fn anthropic_stream_drops_reasoning_after_text() {
        // Regression: upstreams that emit a thinking delta after the answer
        // text must not end the message on a trailing thinking block.
        let events: Vec<Result<CanonicalEvent, crate::providers::ProviderError>> = vec![
            Ok(CanonicalEvent::Reasoning {
                content: "early".to_string(),
            }),
            Ok(CanonicalEvent::Delta {
                content: "answer".to_string(),
            }),
            Ok(CanonicalEvent::Reasoning {
                content: "late leak".to_string(),
            }),
            Ok(CanonicalEvent::Finish {
                finish_reason: "stop".to_string(),
                usage: Some(Usage {
                    prompt_tokens: 5,
                    completion_tokens: 3,
                    cache_read_tokens: 0,
                }),
                logprobs: None,
            }),
        ];
        let lines = sse_lines(Box::pin(futures_util::stream::iter(events)), true).await;

        let block_starts: Vec<String> = lines
            .iter()
            .filter_map(|(_, data)| {
                let block = &data["content_block"];
                if block.is_object() {
                    Some(block["type"].as_str().unwrap().to_string())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            block_starts,
            vec!["thinking".to_string(), "text".to_string()],
            "no block may open after the text block"
        );

        let late: Vec<&Value> = lines
            .iter()
            .filter_map(|(_, data)| {
                let delta = &data["delta"];
                if delta["type"] == "thinking_delta" && delta["thinking"] == "late leak" {
                    Some(&data["delta"])
                } else {
                    None
                }
            })
            .collect();
        assert!(
            late.is_empty(),
            "reasoning after text must be dropped, got {late:?}"
        );
    }

    fn tool_call_events() -> EventStream {
        let events: Vec<Result<CanonicalEvent, crate::providers::ProviderError>> = vec![
            Ok(CanonicalEvent::Delta {
                content: "menghitung".to_string(),
            }),
            Ok(CanonicalEvent::ToolCallDelta {
                index: 0,
                id: Some("call_1".to_string()),
                name: Some("get_weather".to_string()),
                arguments: String::new(),
            }),
            Ok(CanonicalEvent::ToolCallDelta {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"city\":".to_string(),
            }),
            Ok(CanonicalEvent::ToolCallDelta {
                index: 0,
                id: None,
                name: None,
                arguments: "\"Jayapura\"}".to_string(),
            }),
            Ok(CanonicalEvent::Finish {
                finish_reason: "tool_calls".to_string(),
                usage: Some(Usage {
                    prompt_tokens: 5,
                    completion_tokens: 3,
                    cache_read_tokens: 0,
                }),
                logprobs: None,
            }),
        ];
        Box::pin(futures_util::stream::iter(events))
    }

    #[tokio::test]
    async fn anthropic_stream_renders_tool_use_blocks() {
        let lines = sse_lines(tool_call_events(), true).await;

        let starts: Vec<Value> = lines
            .iter()
            .filter_map(|(name, data)| {
                if name == "content_block_start" {
                    Some(data["content_block"].clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(starts[0]["type"], "text");
        assert_eq!(starts[1]["type"], "tool_use");
        assert_eq!(starts[1]["id"], "call_1");
        assert_eq!(starts[1]["name"], "get_weather");

        let json_deltas: Vec<&Value> = lines
            .iter()
            .filter_map(|(_, data)| {
                if data["delta"]["type"] == "input_json_delta" {
                    Some(&data["delta"])
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(json_deltas.len(), 2);
        // Argument fragments stream through incrementally.
        assert_eq!(json_deltas[0]["partial_json"], "{\"city\":");
        assert_eq!(json_deltas[1]["partial_json"], "\"Jayapura\"}");

        // The text block closes before the tool_use block opens.
        let stops: Vec<u64> = lines
            .iter()
            .filter_map(|(_, data)| {
                if data["type"] == "content_block_stop" {
                    Some(data["index"].as_u64().unwrap())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(stops, vec![0, 1]);

        let stop_reason = lines
            .iter()
            .find_map(|(name, data)| {
                if name == "message_delta" {
                    Some(data["delta"]["stop_reason"].clone())
                } else {
                    None
                }
            })
            .expect("message_delta present");
        assert_eq!(stop_reason, "tool_use");
    }

    #[tokio::test]
    async fn openai_stream_renders_tool_call_deltas() {
        let lines = sse_lines(tool_call_events(), false).await;
        let tool_deltas: Vec<&Value> = lines
            .iter()
            .filter_map(|(_, data)| data["choices"][0]["delta"]["tool_calls"].as_array())
            .flat_map(|calls| calls.iter())
            .collect();
        assert_eq!(tool_deltas.len(), 3);
        // First fragment carries id and name; the rest stream arguments.
        assert_eq!(tool_deltas[0]["index"], 0);
        assert_eq!(tool_deltas[0]["id"], "call_1");
        assert_eq!(tool_deltas[0]["function"]["name"], "get_weather");
        assert_eq!(tool_deltas[1]["function"]["arguments"], "{\"city\":");
        assert_eq!(tool_deltas[2]["function"]["arguments"], "\"Jayapura\"}");
    }
}
