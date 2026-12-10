use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use rand::Rng;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;

use crate::api::anthropic;
use crate::auth;
use crate::error::ApiError;
use crate::providers::{
    dispatch_chat, dispatch_chat_stream, CanonicalEvent, ChatRequest, ChatResponse,
};
use crate::router::{self, ResolvedRoute};
use crate::state::AppState;
use sqlx::Row;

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
) -> Result<ChatResponse, ApiError> {
    let mut last_failure: Option<String> = None;

    for (attempt_index, target) in route.ordered_targets().into_iter().enumerate() {
        if attempt_index >= router::MAX_ATTEMPTS {
            break;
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
        )
        .await
        {
            Ok(response) => {
                state
                    .pool
                    .report_success(pool_key.id)
                    .await
                    .map_err(db_error)?;
                return Ok(response);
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
) -> Result<EventStream, ApiError> {
    let mut last_failure: Option<String> = None;

    for (attempt_index, target) in route.ordered_targets().into_iter().enumerate() {
        if attempt_index >= router::MAX_ATTEMPTS {
            break;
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
                return Ok(Box::pin(committed.chain(stream)));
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

/// Decrypts a key by id; a decryption failure poisons the stored key, so the
/// attempt is skipped without cooldown (the problem is not the upstream).
async fn decrypt_key(state: &AppState, key_id: i64) -> Result<Option<String>, ApiError> {
    let row = sqlx::query("SELECT encrypted_key FROM api_keys WHERE id = ?")
        .bind(key_id)
        .fetch_optional(&state.db)
        .await
        .map_err(db_error)?
        .ok_or_else(|| ApiError::internal("pool returned a key that no longer exists"))?;
    let encrypted_key: String = row.get("encrypted_key");
    let bytes = crate::crypto::decrypt(&state.config.encryption_key, &encrypted_key)
        .map_err(|e| ApiError::internal(format!("upstream key decryption failed: {e}")))?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| ApiError::internal("decrypted upstream key is not valid UTF-8"))
}

fn exhausted_error(last_failure: &Option<String>) -> ApiError {
    let detail = last_failure
        .as_deref()
        .map(|e| format!("; last error: {e}"))
        .unwrap_or_default();
    ApiError::unavailable(format!("all targets and keys failed{detail}"))
}

/// POST /v1/chat/completions (OpenAI format, stream and non-stream).
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    auth::require_client_key(&state.db, &headers).await?;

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
    let mut request = request;
    let session = session_id(&headers, &request);
    route.apply_system_prompt(&mut request);

    if request.stream {
        let events = open_stream(&state, &route, &request, &session).await?;
        let stream = render_openai_stream(request.model.clone(), events);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let started = std::time::Instant::now();
    let response = execute_non_stream(&state, &route, &request, &session).await?;
    let latency_ms = started.elapsed().as_millis() as i64;
    log_served(&request.model, &response, latency_ms);

    Ok(Json(json!({
        "id": random_request_id("chatcmpl"),
        "object": "chat.completion",
        "created": auth::unix_now(),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": response.content},
            "finish_reason": response.finish_reason,
        }],
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.prompt_tokens + response.usage.completion_tokens,
        }
    }))
    .into_response())
}

/// POST /v1/messages (Anthropic format, stream and non-stream).
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    auth::require_client_key(&state.db, &headers).await?;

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
    route.apply_system_prompt(&mut request);

    if request.stream {
        let events = open_stream(&state, &route, &request, &session).await?;
        let stream = render_anthropic_stream(request.model.clone(), events);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let started = std::time::Instant::now();
    let response = execute_non_stream(&state, &route, &request, &session).await?;
    let latency_ms = started.elapsed().as_millis() as i64;
    log_served(&request.model, &response, latency_ms);

    Ok(Json(anthropic::render_response(
        &request.model,
        &random_request_id("msg"),
        &response,
    ))
    .into_response())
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

fn log_served(route: &str, response: &ChatResponse, latency_ms: i64) {
    tracing::info!(
        route,
        prompt_tokens = response.usage.prompt_tokens,
        completion_tokens = response.usage.completion_tokens,
        cache_read_tokens = response.usage.cache_read_tokens,
        latency_ms,
        "chat completion served"
    );
}

fn render_openai_stream(
    model: String,
    mut events: EventStream,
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
        while let Some(item) = events.next().await {
            match item {
                Ok(CanonicalEvent::Delta { content }) => {
                    yield Ok(Event::default().data(chunk(json!({"content": content}), Value::Null)));
                }
                Ok(CanonicalEvent::Finish { finish_reason, usage }) => {
                    let mut final_chunk = chunk(json!({}), json!(finish_reason));
                    if let Some(usage) = usage {
                        let mut value = serde_json::from_str::<Value>(&final_chunk).expect("valid chunk json");
                        value["usage"] = json!({
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                        });
                        final_chunk = value.to_string();
                    }
                    yield Ok(Event::default().data(final_chunk));
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                Err(error) => {
                    yield Ok(Event::default().data(
                        json!({"error": {"message": error.to_string()}}).to_string(),
                    ));
                    break;
                }
            }
        }
    }
}

fn render_anthropic_stream(
    model: String,
    mut events: EventStream,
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
        yield event("content_block_start", json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""}
        }));

        let mut input_tokens: u64 = 0;
        let mut output_tokens: u64 = 0;
        let mut stop_reason = "end_turn";
        let mut upstream_failed = false;

        while let Some(item) = events.next().await {
            match item {
                Ok(CanonicalEvent::Delta { content }) => {
                    yield event("content_block_delta", json!({
                        "type": "content_block_delta", "index": 0,
                        "delta": {"type": "text_delta", "text": content}
                    }));
                }
                Ok(CanonicalEvent::Finish { finish_reason, usage }) => {
                    stop_reason = anthropic::map_stop_reason(&finish_reason);
                    if let Some(usage) = usage {
                        input_tokens = usage.prompt_tokens;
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
            yield event("content_block_stop", json!({"type": "content_block_stop", "index": 0}));
            yield event("message_delta", json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                "usage": {"output_tokens": output_tokens}
            }));
            yield event("message_stop", json!({"type": "message_stop"}));
        }
        let _ = input_tokens;
    }
}
