use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use rand::Rng;
use serde_json::{json, Value};
use sqlx::Row;
use std::sync::Arc;

use crate::auth;
use crate::error::ApiError;
use crate::providers::{openai_compat, ChatRequest};
use crate::state::AppState;

fn db_error(e: sqlx::Error) -> ApiError {
    ApiError::internal(format!("database error: {e}"))
}

fn random_request_id() -> String {
    let bytes: [u8; 6] = rand::thread_rng().gen();
    hex::encode(bytes)
}

/// POST /v1/chat/completions (non-streaming in this phase).
///
/// Resolves the requested model name as a route alias, picks the highest
/// priority enabled target, and forwards to the provider via its adapter.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Result<Json<Value>, ApiError> {
    auth::require_client_key(&state.db, &headers).await?;

    if request.stream {
        return Err(ApiError::bad_request(
            "streaming is not supported until phase 3",
        ));
    }

    let route = sqlx::query("SELECT id FROM routes WHERE name = ? AND enabled = 1")
        .bind(&request.model)
        .fetch_optional(&state.db)
        .await
        .map_err(db_error)?
        .ok_or_else(|| ApiError::not_found(format!("model '{}' not found", request.model)))?;
    let route_id: i64 = route.get("id");

    let target = sqlx::query(
        "SELECT rt.upstream_model, p.id AS provider_id, p.adapter_type, p.base_url, p.rotation \
         FROM route_targets rt \
         JOIN providers p ON p.id = rt.provider_id \
         WHERE rt.route_id = ? AND p.enabled = 1 \
         ORDER BY rt.priority ASC, rt.weight DESC \
         LIMIT 1",
    )
    .bind(route_id)
    .fetch_optional(&state.db)
    .await
    .map_err(db_error)?
    .ok_or_else(|| ApiError::unavailable("route has no enabled targets"))?;

    let provider_id: i64 = target.get("provider_id");
    let adapter: String = target.get("adapter_type");
    let base_url: String = target.get("base_url");
    let upstream_model: String = target.get("upstream_model");
    let rotation: String = target.get("rotation");

    if adapter != "openai_compat" {
        return Err(ApiError::unavailable(format!(
            "adapter '{adapter}' is not implemented yet"
        )));
    }

    let started = std::time::Instant::now();
    let mut upstream_request = request.clone();
    upstream_request.model = upstream_model;

    // Try up to three keys from the provider pool; every failed attempt puts
    // its key into cooldown, so the next pick is always a different key.
    let mut last_failure: Option<String> = None;
    let response = loop {
        let pool_key = match state
            .pool
            .select(provider_id, &rotation)
            .await
            .map_err(db_error)?
        {
            Some(key) => key,
            None => {
                let detail = last_failure
                    .map(|e| format!("; last error: {e}"))
                    .unwrap_or_default();
                return Err(ApiError::unavailable(format!(
                    "all API keys for the provider are cooling down or disabled{detail}"
                )));
            }
        };

        let key_row = sqlx::query("SELECT encrypted_key FROM api_keys WHERE id = ?")
            .bind(pool_key.id)
            .fetch_optional(&state.db)
            .await
            .map_err(db_error)?
            .ok_or_else(|| ApiError::internal("pool returned a key that no longer exists"))?;
        let encrypted_key: String = key_row.get("encrypted_key");
        let api_key_bytes = crate::crypto::decrypt(&state.config.encryption_key, &encrypted_key)
            .map_err(|e| ApiError::internal(format!("upstream key decryption failed: {e}")))?;
        let api_key = String::from_utf8(api_key_bytes)
            .map_err(|_| ApiError::internal("decrypted upstream key is not valid UTF-8"))?;

        match openai_compat::chat(&state.http, &base_url, &api_key, &upstream_request).await {
            Ok(response) => {
                state
                    .pool
                    .report_success(pool_key.id)
                    .await
                    .map_err(db_error)?;
                break response;
            }
            Err(error) => {
                state
                    .pool
                    .report_failure(pool_key.id)
                    .await
                    .map_err(db_error)?;
                last_failure = Some(error.to_string());
            }
        }
    };
    let latency_ms = started.elapsed().as_millis() as i64;

    tracing::info!(
        route = %request.model,
        provider_id,
        prompt_tokens = response.usage.prompt_tokens,
        completion_tokens = response.usage.completion_tokens,
        latency_ms,
        "chat completion served"
    );

    let body = json!({
        "id": format!("chatcmpl-{}", random_request_id()),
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
    });
    Ok(Json(body))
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
