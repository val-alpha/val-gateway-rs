use axum::extract::{Path, Query, State};
use axum::http::HeaderMap;
use axum::Json;
use rand::Rng;
use serde_json::{json, Value};
use sqlx::{AnyPool, Row};
use std::sync::Arc;

use crate::auth;
use crate::error::ApiError;
use crate::state::AppState;
use crate::usage;

const ADAPTER_TYPES: [&str; 3] = ["openai_compat", "anthropic", "gemini"];
const ROTATIONS: [&str; 3] = ["round_robin", "weighted", "least_used"];
const KEY_STATUSES: [&str; 3] = ["active", "cooldown", "disabled"];

fn db_error(e: sqlx::Error) -> ApiError {
    ApiError::internal(format!("database error: {e}"))
}

fn is_foreign_key_violation(e: &sqlx::Error) -> bool {
    e.as_database_error()
        .map(|d| d.is_foreign_key_violation())
        .unwrap_or(false)
}

/// All admin endpoints require the configured admin token as a bearer token,
/// entirely separate from client keys and upstream keys.
fn require_admin(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let provided = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .ok_or_else(|| ApiError::unauthorized("missing admin bearer token"))?;
    if provided != state.config.admin_token {
        return Err(ApiError::unauthorized("invalid admin token"));
    }
    Ok(())
}

fn required_string(body: &Value, field: &str) -> Result<String, ApiError> {
    body[field]
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| ApiError::bad_request(format!("{field} is required")))
}

fn optional_string(body: &Value, field: &str) -> Result<Option<String>, ApiError> {
    match &body[field] {
        Value::Null => Ok(None),
        Value::String(value) => Ok(Some(value.clone())),
        _ => Err(ApiError::bad_request(format!("{field} must be a string"))),
    }
}

/// Normalizes the `relay_pool` request field into the stored JSON text form:
/// a JSON array of relay base URLs. Absent keeps the caller-provided default
/// (None on create; on update the caller passes the current value to keep).
/// An explicit `null` clears it (returns `Some(None)`). Entries are trimmed
/// and empty ones dropped; an empty array also clears.
fn relay_pool_json(body: &Value) -> Result<Option<Option<String>>, ApiError> {
    match &body["relay_pool"] {
        Value::Null => Ok(None),
        Value::Array(items) => {
            let mut urls: Vec<String> = Vec::new();
            for item in items {
                match item.as_str() {
                    Some(url) => {
                        let trimmed = url.trim().to_string();
                        if !trimmed.is_empty() {
                            urls.push(trimmed);
                        }
                    }
                    None => {
                        return Err(ApiError::bad_request("relay_pool entries must be strings"))
                    }
                }
            }
            if urls.is_empty() {
                Ok(Some(None))
            } else {
                Ok(Some(Some(serde_json::to_string(&urls).map_err(|_| {
                    ApiError::internal("serialize relay_pool failed")
                })?)))
            }
        }
        _ => Err(ApiError::bad_request(
            "relay_pool must be an array of relay URLs or null",
        )),
    }
}

/// True when the field is explicitly present as JSON null in the request
/// body. Absent and null are different for PATCH: absent (or null to the
/// optional_* helpers) keeps the stored value, while an explicit null on a
/// nullable column means "clear it".
fn explicit_null(body: &Value, field: &str) -> bool {
    body.as_object()
        .and_then(|o| o.get(field))
        .is_some_and(|v| v.is_null())
}

fn optional_bool(body: &Value, field: &str) -> Result<Option<bool>, ApiError> {
    match &body[field] {
        Value::Null => Ok(None),
        Value::Bool(value) => Ok(Some(*value)),
        _ => Err(ApiError::bad_request(format!("{field} must be a boolean"))),
    }
}

fn optional_i64(body: &Value, field: &str) -> Result<Option<i64>, ApiError> {
    match &body[field] {
        Value::Null => Ok(None),
        Value::Number(value) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| ApiError::bad_request(format!("{field} must be an integer"))),
        _ => Err(ApiError::bad_request(format!("{field} must be an integer"))),
    }
}

fn optional_f64(body: &Value, field: &str) -> Result<Option<f64>, ApiError> {
    match &body[field] {
        Value::Null => Ok(None),
        Value::Number(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| ApiError::bad_request(format!("{field} must be a number"))),
        _ => Err(ApiError::bad_request(format!("{field} must be a number"))),
    }
}

/// Optional JSON object field stored as text (provider-specific extras such
/// as `chat_template_kwargs`). Absent and explicit null both yield None; the
/// caller uses `explicit_null` to tell them apart on update.
fn optional_json_object(body: &Value, field: &str) -> Result<Option<String>, ApiError> {
    match &body[field] {
        Value::Null => Ok(None),
        Value::Object(map) => Ok(Some(Value::Object(map.clone()).to_string())),
        _ => Err(ApiError::bad_request(format!(
            "{field} must be a JSON object"
        ))),
    }
}

/// Jev routing policy: one of the three modes, or absent/null to disable.
fn optional_jev_mode(body: &Value) -> Result<Option<String>, ApiError> {
    match optional_string(body, "jev_mode")? {
        Some(value) => Ok(Some(validated_option(
            Some(value),
            &["strict", "smart", "per-turn"],
            "jev_mode",
        )?)),
        None => Ok(None),
    }
}

/// Jev switch threshold: a number in (0, 1]; absent or null keeps the default.
fn optional_confidence(body: &Value, field: &str) -> Result<Option<f64>, ApiError> {
    match optional_f64(body, field)? {
        Some(value) if value > 0.0 && value <= 1.0 => Ok(Some(value)),
        Some(_) => Err(ApiError::bad_request(format!("{field} must be in (0, 1]"))),
        None => Ok(None),
    }
}

fn validated_option(
    value: Option<String>,
    allowed: &[&str],
    field: &str,
) -> Result<String, ApiError> {
    let value = value.unwrap_or_default();
    if allowed.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(ApiError::bad_request(format!(
            "{field} must be one of: {}",
            allowed.join(", ")
        )))
    }
}

/// UTC date defaults (`YYYY-MM-DD`) for usage range filters.
async fn today(_db: &AnyPool) -> Result<String, ApiError> {
    Ok(crate::time::today())
}

// ---------------------------------------------------------------- providers

pub async fn list_providers(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let rows = sqlx::query(
        "SELECT p.id, p.name, p.adapter_type, p.base_url, p.rotation, p.enabled, \
                (SELECT COUNT(*) FROM api_keys k WHERE k.provider_id = p.id) AS key_count \
         FROM providers p ORDER BY p.id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let providers: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "id": row.get::<i64, _>("id"),
                "name": row.get::<String, _>("name"),
                "adapter_type": row.get::<String, _>("adapter_type"),
                "base_url": row.get::<String, _>("base_url"),
                "rotation": row.get::<String, _>("rotation"),
                "enabled": row.get::<i64, _>("enabled") == 1,
                "key_count": row.get::<i64, _>("key_count"),
            })
        })
        .collect();

    Ok(Json(json!({"providers": providers})))
}

pub async fn create_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let name = required_string(&body, "name")?;
    let adapter_type = validated_option(
        optional_string(&body, "adapter_type")?.or_else(|| Some("openai_compat".to_string())),
        &ADAPTER_TYPES,
        "adapter_type",
    )?;
    let base_url = required_string(&body, "base_url")?;
    let rotation = validated_option(
        optional_string(&body, "rotation")?.or_else(|| Some("round_robin".to_string())),
        &ROTATIONS,
        "rotation",
    )?;
    let relay_pool = relay_pool_json(&body)?;

    let result = sqlx::query(
        "INSERT INTO providers (name, adapter_type, base_url, rotation, relay_pool) VALUES ($1, $2, $3, $4, $5) RETURNING id",
    )
    .bind(name)
    .bind(adapter_type)
    .bind(base_url)
    .bind(rotation)
    .bind(relay_pool)
    .fetch_one(&state.db)
    .await
    .map_err(|e| {
        if e.as_database_error()
            .map(|d| d.is_unique_violation())
            .unwrap_or(false)
        {
            ApiError::bad_request("a provider with this name already exists")
        } else {
            db_error(e)
        }
    })?;

    Ok(Json(json!({"id": result.get::<i64, _>("id")})))
}

pub async fn update_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let row = sqlx::query(
        "SELECT name, adapter_type, base_url, rotation, enabled, relay_pool FROM providers WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await
    .map_err(db_error)?
    .ok_or_else(|| ApiError::not_found(format!("provider {id} not found")))?;

    let mut name: String = row.get("name");
    let mut adapter_type: String = row.get("adapter_type");
    let mut base_url: String = row.get("base_url");
    let mut rotation: String = row.get("rotation");
    let mut enabled: i64 = row.get("enabled");
    let mut relay_pool: Option<String> = row.get("relay_pool");

    if let Some(value) = optional_string(&body, "name")? {
        name = value;
    }
    if let Some(value) = optional_string(&body, "adapter_type")? {
        adapter_type = validated_option(Some(value), &ADAPTER_TYPES, "adapter_type")?;
    }
    if let Some(value) = optional_string(&body, "base_url")? {
        base_url = value;
    }
    if let Some(value) = optional_string(&body, "rotation")? {
        rotation = validated_option(Some(value), &ROTATIONS, "rotation")?;
    }
    if let Some(value) = optional_bool(&body, "enabled")? {
        enabled = value as i64;
    }
    if let Some(value) = relay_pool_json(&body)? {
        relay_pool = value;
    }

    sqlx::query("UPDATE providers SET name = $1, adapter_type = $2, base_url = $3, rotation = $4, enabled = $5, relay_pool = $6 WHERE id = $7")
        .bind(&name)
        .bind(&adapter_type)
        .bind(&base_url)
        .bind(&rotation)
        .bind(enabled)
        .bind(&relay_pool)
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(db_error)?;

    Ok(Json(json!({"id": id})))
}

pub async fn delete_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    sqlx::query("DELETE FROM providers WHERE id = $1")
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(|e| {
            if is_foreign_key_violation(&e) {
                ApiError::bad_request("provider is still referenced by route targets")
            } else {
                db_error(e)
            }
        })?;
    Ok(Json(json!({"deleted": id})))
}

// --------------------------------------------------------------------- keys

pub async fn create_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let raw_key = required_string(&body, "api_key")?;
    let weight = optional_i64(&body, "weight")?.unwrap_or(1);

    let encrypted = crate::crypto::encrypt(&state.config.encryption_key, raw_key.as_bytes())
        .map_err(|e| ApiError::internal(format!("key encryption failed: {e}")))?;

    let exists: Option<i64> = sqlx::query_scalar("SELECT id FROM providers WHERE id = $1")
        .bind(id)
        .fetch_optional(&state.db)
        .await
        .map_err(db_error)?;
    if exists.is_none() {
        return Err(ApiError::not_found(format!("provider {id} not found")));
    }

    let result =
        sqlx::query("INSERT INTO api_keys (provider_id, encrypted_key, weight) VALUES ($1, $2, $3) RETURNING id")
            .bind(id)
            .bind(&encrypted)
            .bind(weight)
            .fetch_one(&state.db)
            .await
            .map_err(db_error)?;

    Ok(Json(json!({"id": result.get::<i64, _>("id")})))
}

pub async fn list_keys(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let rows = sqlx::query(
        "SELECT id, weight, status, cooldown_until, total_requests, total_errors, created_at \
         FROM api_keys WHERE provider_id = $1 ORDER BY id",
    )
    .bind(id)
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let keys: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "id": row.get::<i64, _>("id"),
                "weight": row.get::<i64, _>("weight"),
                "status": row.get::<String, _>("status"),
                "cooldown_until": row.get::<Option<i64>, _>("cooldown_until"),
                "total_requests": row.get::<i64, _>("total_requests"),
                "total_errors": row.get::<i64, _>("total_errors"),
                "created_at": row.get::<String, _>("created_at"),
            })
        })
        .collect();

    Ok(Json(json!({"keys": keys})))
}

pub async fn update_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let row = sqlx::query("SELECT weight, status FROM api_keys WHERE id = $1")
        .bind(id)
        .fetch_optional(&state.db)
        .await
        .map_err(db_error)?
        .ok_or_else(|| ApiError::not_found(format!("key {id} not found")))?;

    let mut weight: i64 = row.get("weight");
    let mut status: String = row.get("status");

    if let Some(value) = optional_i64(&body, "weight")? {
        weight = value;
    }
    if let Some(value) = optional_string(&body, "status")? {
        status = validated_option(Some(value), &KEY_STATUSES, "status")?;
    }

    // Re-activating a key clears its cooldown and error streak.
    if status == "active" {
        sqlx::query(
            "UPDATE api_keys SET weight = $1, status = $2, cooldown_until = NULL, recent_errors = 0 WHERE id = $3",
        )
        .bind(weight)
        .bind(status)
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(db_error)?;
    } else {
        sqlx::query("UPDATE api_keys SET weight = $1, status = $2 WHERE id = $3")
            .bind(weight)
            .bind(&status)
            .bind(id)
            .execute(&state.db)
            .await
            .map_err(db_error)?;
    }

    Ok(Json(json!({"id": id})))
}

pub async fn delete_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    sqlx::query("DELETE FROM api_keys WHERE id = $1")
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(db_error)?;
    Ok(Json(json!({"deleted": id})))
}

// ------------------------------------------------------------------- routes

pub async fn list_routes(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let route_rows = sqlx::query(
        "SELECT id, name, system_prompt, system_prompt_mode, enabled, context_length, cache_ttl_seconds, \
                jev_mode, jev_confidence, default_extra FROM routes ORDER BY id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let target_rows = sqlx::query(
        "SELECT t.id, t.route_id, t.provider_id, p.name AS provider_name, t.upstream_model, \
                t.priority, t.weight, t.context_length, t.supports_vision \
         FROM route_targets t JOIN providers p ON p.id = t.provider_id ORDER BY t.route_id, t.priority, t.id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let routes: Vec<Value> = route_rows
        .iter()
        .map(|row| {
            let route_id: i64 = row.get("id");
            let targets: Vec<Value> = target_rows
                .iter()
                .filter(|t| t.get::<i64, _>("route_id") == route_id)
                .map(|t| {
                    json!({
                        "id": t.get::<i64, _>("id"),
                        "provider_id": t.get::<i64, _>("provider_id"),
                        "provider_name": t.get::<String, _>("provider_name"),
                        "upstream_model": t.get::<String, _>("upstream_model"),
                        "priority": t.get::<i64, _>("priority"),
                        "weight": t.get::<i64, _>("weight"),
                        "context_length": t.get::<Option<i64>, _>("context_length"),
                        "supports_vision": t.get::<i64, _>("supports_vision") == 1,
                    })
                })
                .collect();
            json!({
                "id": route_id,
                "name": row.get::<String, _>("name"),
                "system_prompt": row.get::<String, _>("system_prompt"),
                "system_prompt_mode": row.get::<String, _>("system_prompt_mode"),
                "enabled": row.get::<i64, _>("enabled") == 1,
                "context_length": row.get::<Option<i64>, _>("context_length"),
                "cache_ttl_seconds": row.get::<Option<i64>, _>("cache_ttl_seconds"),
                "jev_mode": row.get::<Option<String>, _>("jev_mode"),
                "jev_confidence": row.get::<Option<f64>, _>("jev_confidence"),
                "default_extra": row
                    .get::<Option<String>, _>("default_extra")
                    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                    .unwrap_or(Value::Null),
                "targets": targets,
            })
        })
        .collect();

    Ok(Json(json!({"routes": routes})))
}

pub async fn create_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let name = required_string(&body, "name")?;
    let system_prompt = optional_string(&body, "system_prompt")?.unwrap_or_default();
    let mode = validated_option(
        optional_string(&body, "system_prompt_mode")?.or_else(|| Some("off".to_string())),
        &["prepend", "replace", "off"],
        "system_prompt_mode",
    )?;
    let context_length = optional_i64(&body, "context_length")?.filter(|v| *v > 0);
    let cache_ttl_seconds = optional_i64(&body, "cache_ttl_seconds")?.filter(|v| *v > 0);
    let jev_mode = optional_jev_mode(&body)?;
    let jev_confidence = optional_confidence(&body, "jev_confidence")?;
    let default_extra = optional_json_object(&body, "default_extra")?;

    let result = sqlx::query(
        "INSERT INTO routes (name, system_prompt, system_prompt_mode, context_length, cache_ttl_seconds, jev_mode, jev_confidence, default_extra) VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING id",
    )
    .bind(name)
    .bind(system_prompt)
    .bind(mode)
    .bind(context_length)
    .bind(cache_ttl_seconds)
    .bind(jev_mode)
    .bind(jev_confidence)
    .bind(default_extra)
    .fetch_one(&state.db)
    .await
    .map_err(|e| {
        if e.as_database_error()
            .map(|d| d.is_unique_violation())
            .unwrap_or(false)
        {
            ApiError::bad_request("a route with this name already exists")
        } else {
            db_error(e)
        }
    })?;

    Ok(Json(json!({"id": result.get::<i64, _>("id")})))
}

pub async fn update_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let row = sqlx::query(
        "SELECT name, system_prompt, system_prompt_mode, enabled, context_length, cache_ttl_seconds, \
                jev_mode, jev_confidence, default_extra FROM routes WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await
    .map_err(db_error)?
    .ok_or_else(|| ApiError::not_found(format!("route {id} not found")))?;

    let mut name: String = row.get("name");
    let mut system_prompt: String = row.get("system_prompt");
    let mut mode: String = row.get("system_prompt_mode");
    let mut enabled: i64 = row.get("enabled");
    let mut context_length: Option<i64> = row.get("context_length");
    let mut cache_ttl_seconds: Option<i64> = row.get("cache_ttl_seconds");
    let mut jev_mode: Option<String> = row.get("jev_mode");
    let mut jev_confidence: Option<f64> = row.get("jev_confidence");
    let mut default_extra: Option<String> = row.get("default_extra");

    if let Some(value) = optional_string(&body, "name")? {
        name = value;
    }
    if let Some(value) = optional_string(&body, "system_prompt")? {
        system_prompt = value;
    }
    if let Some(value) = optional_string(&body, "system_prompt_mode")? {
        mode = validated_option(
            Some(value),
            &["prepend", "replace", "off"],
            "system_prompt_mode",
        )?;
    }
    if let Some(value) = optional_bool(&body, "enabled")? {
        enabled = value as i64;
    }
    if let Some(value) = optional_i64(&body, "context_length")? {
        if value <= 0 {
            return Err(ApiError::bad_request(
                "context_length must be a positive token count",
            ));
        }
        context_length = Some(value);
    } else if explicit_null(&body, "context_length") {
        context_length = None;
    }
    if let Some(value) = optional_i64(&body, "cache_ttl_seconds")? {
        if value <= 0 {
            return Err(ApiError::bad_request(
                "cache_ttl_seconds must be a positive second count",
            ));
        }
        cache_ttl_seconds = Some(value);
    } else if explicit_null(&body, "cache_ttl_seconds") {
        cache_ttl_seconds = None;
    }
    if let Some(value) = optional_jev_mode(&body)? {
        jev_mode = Some(value);
    } else if explicit_null(&body, "jev_mode") {
        jev_mode = None;
    }
    if body.get("jev_confidence").is_some_and(|v| !v.is_null()) {
        jev_confidence = Some(
            optional_confidence(&body, "jev_confidence")?.ok_or_else(|| {
                ApiError::bad_request("jev_confidence must be a number in (0, 1]")
            })?,
        );
    } else if explicit_null(&body, "jev_confidence") {
        jev_confidence = None;
    }
    if let Some(value) = optional_json_object(&body, "default_extra")? {
        default_extra = Some(value);
    } else if explicit_null(&body, "default_extra") {
        default_extra = None;
    }

    sqlx::query(
        "UPDATE routes SET name = $1, system_prompt = $2, system_prompt_mode = $3, enabled = $4, context_length = $5, cache_ttl_seconds = $6, jev_mode = $7, jev_confidence = $8, default_extra = $9 WHERE id = $10",
    )
    .bind(&name)
    .bind(&system_prompt)
    .bind(&mode)
    .bind(enabled)
    .bind(context_length)
    .bind(cache_ttl_seconds)
    .bind(&jev_mode)
    .bind(jev_confidence)
    .bind(&default_extra)
    .bind(id)
    .execute(&state.db)
    .await
    .map_err(db_error)?;

    Ok(Json(json!({"id": id})))
}

pub async fn delete_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    sqlx::query("DELETE FROM routes WHERE id = $1")
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(db_error)?;
    Ok(Json(json!({"deleted": id})))
}

pub async fn create_target(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let provider_id = optional_i64(&body, "provider_id")?
        .ok_or_else(|| ApiError::bad_request("provider_id is required"))?;
    let upstream_model = required_string(&body, "upstream_model")?;
    let priority = optional_i64(&body, "priority")?.unwrap_or(1);
    let weight = optional_i64(&body, "weight")?.unwrap_or(1);
    let context_length = optional_i64(&body, "context_length")?.filter(|v| *v > 0);
    let supports_vision = optional_bool(&body, "supports_vision")?.unwrap_or(false);

    let result = sqlx::query(
        "INSERT INTO route_targets (route_id, provider_id, upstream_model, priority, weight, context_length, supports_vision) \
         VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id",
    )
    .bind(id)
    .bind(provider_id)
    .bind(upstream_model)
    .bind(priority)
    .bind(weight)
    .bind(context_length)
    .bind(supports_vision as i64)
    .fetch_one(&state.db)
    .await
    .map_err(|e| {
        if is_foreign_key_violation(&e) {
            ApiError::bad_request("route or provider does not exist")
        } else {
            db_error(e)
        }
    })?;

    Ok(Json(json!({"id": result.get::<i64, _>("id")})))
}

pub async fn list_targets(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let rows = sqlx::query(
        "SELECT t.id, t.provider_id, p.name AS provider_name, t.upstream_model, t.priority, t.weight, t.context_length, t.supports_vision \
         FROM route_targets t JOIN providers p ON p.id = t.provider_id \
         WHERE t.route_id = $1 ORDER BY t.priority, t.id",
    )
    .bind(id)
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let targets: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "id": row.get::<i64, _>("id"),
                "provider_id": row.get::<i64, _>("provider_id"),
                "provider_name": row.get::<String, _>("provider_name"),
                "upstream_model": row.get::<String, _>("upstream_model"),
                "priority": row.get::<i64, _>("priority"),
                "weight": row.get::<i64, _>("weight"),
                "context_length": row.get::<Option<i64>, _>("context_length"),
                "supports_vision": row.get::<i64, _>("supports_vision") == 1,
            })
        })
        .collect();

    Ok(Json(json!({"targets": targets})))
}

pub async fn delete_target(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    sqlx::query("DELETE FROM route_targets WHERE id = $1")
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(db_error)?;
    Ok(Json(json!({"deleted": id})))
}

pub async fn update_target(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let row = sqlx::query(
        "SELECT provider_id, upstream_model, priority, weight, context_length, supports_vision FROM route_targets WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await
    .map_err(db_error)?
    .ok_or_else(|| ApiError::not_found(format!("target {id} not found")))?;

    let mut provider_id: i64 = row.get("provider_id");
    let mut upstream_model: String = row.get("upstream_model");
    let mut priority: i64 = row.get("priority");
    let mut weight: i64 = row.get("weight");
    let mut context_length: Option<i64> = row.get("context_length");
    let mut supports_vision: bool = row.get::<i64, _>("supports_vision") == 1;

    if let Some(value) = optional_i64(&body, "provider_id")? {
        provider_id = value;
    }
    if let Some(value) = optional_string(&body, "upstream_model")? {
        upstream_model = value;
    }
    if let Some(value) = optional_i64(&body, "priority")? {
        priority = value;
    }
    if let Some(value) = optional_i64(&body, "weight")? {
        weight = value;
    }
    if let Some(value) = optional_i64(&body, "context_length")? {
        if value <= 0 {
            return Err(ApiError::bad_request(
                "context_length must be a positive token count",
            ));
        }
        context_length = Some(value);
    } else if explicit_null(&body, "context_length") {
        context_length = None;
    }
    if let Some(value) = optional_bool(&body, "supports_vision")? {
        supports_vision = value;
    }

    let result = sqlx::query(
        "UPDATE route_targets SET provider_id = $1, upstream_model = $2, priority = $3, weight = $4, context_length = $5, supports_vision = $6 WHERE id = $7",
    )
    .bind(provider_id)
    .bind(&upstream_model)
    .bind(priority)
    .bind(weight)
    .bind(context_length)
    .bind(supports_vision as i64)
    .bind(id)
    .execute(&state.db)
    .await
    .map_err(|e| {
        if is_foreign_key_violation(&e) {
            ApiError::bad_request("provider does not exist")
        } else {
            db_error(e)
        }
    })?;

    if result.rows_affected() == 0 {
        return Err(ApiError::not_found(format!("target {id} not found")));
    }

    Ok(Json(json!({"id": id})))
}

// -------------------------------------------------------------- client keys

fn client_key_rows(rows: &[sqlx::any::AnyRow]) -> Vec<Value> {
    rows.iter()
        .map(|row| {
            json!({
                "id": row.get::<i64, _>("id"),
                "name": row.get::<String, _>("name"),
                "enabled": row.get::<i64, _>("enabled") == 1,
                "expires_at": row.get::<Option<i64>, _>("expires_at"),
                "rpm": row.get::<Option<i64>, _>("rpm"),
                "rpd": row.get::<Option<i64>, _>("rpd"),
                "monthly_quota": row.get::<Option<i64>, _>("monthly_quota"),
                "token_quota": row.get::<Option<i64>, _>("token_quota"),
                "budget": row.get::<Option<f64>, _>("budget"),
                "allowed_routes": row.get::<Option<String>, _>("allowed_routes"),
                "created_at": row.get::<String, _>("created_at"),
            })
        })
        .collect()
}

pub async fn list_client_keys(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let rows = sqlx::query(
        "SELECT id, name, enabled, expires_at, rpm, rpd, monthly_quota, token_quota, budget, \
                allowed_routes, created_at \
         FROM client_keys ORDER BY id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    Ok(Json(json!({"client_keys": client_key_rows(&rows)})))
}

pub async fn create_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let name = required_string(&body, "name")?;
    let raw_key = format!(
        "sk-gw-{}",
        hex::encode(rand::thread_rng().gen::<[u8; 24]>())
    );
    let key_hash = auth::hash_key(&raw_key);

    let result = sqlx::query(
        "INSERT INTO client_keys (name, key_hash, expires_at, rpm, rpd, monthly_quota, \
         token_quota, budget, allowed_routes) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING id",
    )
    .bind(name)
    .bind(&key_hash)
    .bind(optional_i64(&body, "expires_at")?)
    .bind(optional_i64(&body, "rpm")?)
    .bind(optional_i64(&body, "rpd")?)
    .bind(optional_i64(&body, "monthly_quota")?)
    .bind(optional_i64(&body, "token_quota")?)
    .bind(optional_f64(&body, "budget")?)
    .bind(optional_string(&body, "allowed_routes")?)
    .fetch_one(&state.db)
    .await
    .map_err(db_error)?;

    Ok(Json(json!({
        "id": result.get::<i64, _>("id"),
        "key": raw_key,
        "note": "store this key now; it is not retrievable later",
    })))
}

pub async fn update_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let row = sqlx::query(
        "SELECT name, enabled, expires_at, rpm, rpd, monthly_quota, token_quota, budget, allowed_routes \
         FROM client_keys WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await
    .map_err(db_error)?
    .ok_or_else(|| ApiError::not_found(format!("client key {id} not found")))?;

    let mut name: String = row.get("name");
    let mut enabled: i64 = row.get("enabled");
    let mut expires_at: Option<i64> = row.get("expires_at");
    let mut rpm: Option<i64> = row.get("rpm");
    let mut rpd: Option<i64> = row.get("rpd");
    let mut monthly_quota: Option<i64> = row.get("monthly_quota");
    let mut token_quota: Option<i64> = row.get("token_quota");
    let mut budget: Option<f64> = row.get("budget");
    let mut allowed_routes: Option<String> = row.get("allowed_routes");

    if let Some(value) = optional_string(&body, "name")? {
        name = value;
    }
    if let Some(value) = optional_bool(&body, "enabled")? {
        enabled = value as i64;
    }
    if let Some(value) = optional_i64(&body, "expires_at")? {
        expires_at = Some(value);
    } else if explicit_null(&body, "expires_at") {
        expires_at = None;
    }
    if let Some(value) = optional_i64(&body, "rpm")? {
        rpm = Some(value);
    } else if explicit_null(&body, "rpm") {
        rpm = None;
    }
    if let Some(value) = optional_i64(&body, "rpd")? {
        rpd = Some(value);
    } else if explicit_null(&body, "rpd") {
        rpd = None;
    }
    if let Some(value) = optional_i64(&body, "monthly_quota")? {
        monthly_quota = Some(value);
    } else if explicit_null(&body, "monthly_quota") {
        monthly_quota = None;
    }
    if let Some(value) = optional_i64(&body, "token_quota")? {
        token_quota = Some(value);
    } else if explicit_null(&body, "token_quota") {
        token_quota = None;
    }
    if let Some(value) = optional_f64(&body, "budget")? {
        budget = Some(value);
    } else if explicit_null(&body, "budget") {
        budget = None;
    }
    if let Some(value) = optional_string(&body, "allowed_routes")? {
        allowed_routes = Some(value);
    } else if explicit_null(&body, "allowed_routes") {
        allowed_routes = None;
    }

    sqlx::query(
        "UPDATE client_keys SET name = $1, enabled = $2, expires_at = $3, rpm = $4, rpd = $5, \
         monthly_quota = $6, token_quota = $7, budget = $8, allowed_routes = $9 WHERE id = $10",
    )
    .bind(&name)
    .bind(enabled)
    .bind(expires_at)
    .bind(rpm)
    .bind(rpd)
    .bind(monthly_quota)
    .bind(token_quota)
    .bind(budget)
    .bind(&allowed_routes)
    .bind(id)
    .execute(&state.db)
    .await
    .map_err(db_error)?;

    Ok(Json(json!({"id": id})))
}

pub async fn delete_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    sqlx::query("DELETE FROM client_keys WHERE id = $1")
        .bind(id)
        .execute(&state.db)
        .await
        .map_err(db_error)?;
    Ok(Json(json!({"deleted": id})))
}

// -------------------------------------------------------------------- usage

#[derive(Debug, serde::Deserialize)]
pub struct UsageQuery {
    pub group_by: Option<String>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub limit: Option<i64>,
}

fn with_cache_hit_rate(row: &usage::UsageSummaryRow) -> Value {
    let rate = if row.prompt_tokens > 0 {
        row.cache_read_tokens as f64 / row.prompt_tokens as f64
    } else {
        0.0
    };
    json!({
        "group": row.group_name,
        "requests": row.requests,
        "prompt_tokens": row.prompt_tokens,
        "completion_tokens": row.completion_tokens,
        "cache_read_tokens": row.cache_read_tokens,
        "cache_hit_rate": (rate * 1000.0).round() / 1000.0,
        "cost": row.cost,
    })
}

/// GET /admin/usage/summary?group_by=model|provider|route|client_key&from&to
pub async fn usage_summary(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<UsageQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let group_by = query.group_by.unwrap_or_else(|| "model".to_string());
    let from = match query.from {
        Some(from) => from,
        None => today(&state.db).await?,
    };
    let to = match query.to {
        Some(to) => to,
        None => today(&state.db).await?,
    };

    let rows = usage::summary(&state.db, &group_by, &from, &to)
        .await
        .map_err(db_error)?;
    let rows: Vec<Value> = rows.iter().map(with_cache_hit_rate).collect();
    Ok(Json(
        json!({"group_by": group_by, "from": from, "to": to, "rows": rows}),
    ))
}

/// GET /admin/usage/top-models?limit=10&from&to
pub async fn usage_top_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<UsageQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let limit = query.limit.unwrap_or(10);
    let from = match query.from {
        Some(from) => from,
        None => today(&state.db).await?,
    };
    let to = match query.to {
        Some(to) => to,
        None => today(&state.db).await?,
    };

    let rows = usage::top_models(&state.db, &from, &to, limit)
        .await
        .map_err(db_error)?;
    let rows: Vec<Value> = rows.iter().map(with_cache_hit_rate).collect();
    Ok(Json(json!({"from": from, "to": to, "models": rows})))
}

/// GET /admin/usage/logs?limit=50: most recent request logs.
pub async fn usage_logs(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<UsageQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let limit = query.limit.unwrap_or(50);
    let rows = sqlx::query(
        "SELECT id, route, model, provider, key_id, client_key_id, prompt_tokens, \
         completion_tokens, cache_read_tokens, cost, latency_ms, status, cache_hit, created_at \
         FROM request_logs ORDER BY id DESC LIMIT $1",
    )
    .bind(limit)
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let logs: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "id": row.get::<i64, _>("id"),
                "route": row.get::<String, _>("route"),
                "model": row.get::<String, _>("model"),
                "provider": row.get::<Option<String>, _>("provider"),
                "key_id": row.get::<Option<i64>, _>("key_id"),
                "client_key_id": row.get::<Option<i64>, _>("client_key_id"),
                "prompt_tokens": row.get::<i64, _>("prompt_tokens"),
                "completion_tokens": row.get::<i64, _>("completion_tokens"),
                "cache_read_tokens": row.get::<i64, _>("cache_read_tokens"),
                "cost": row.get::<f64, _>("cost"),
                "latency_ms": row.get::<i64, _>("latency_ms"),
                "status": row.get::<i64, _>("status"),
                "cache_hit": row.get::<i64, _>("cache_hit") == 1,
                "created_at": row.get::<String, _>("created_at"),
            })
        })
        .collect();

    Ok(Json(json!({"logs": logs})))
}

// ----------------------------------------------------------- response cache

/// DELETE /admin/cache: drops every cached response; returns how many
/// entries were removed.
pub async fn purge_cache(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let deleted = crate::cache::purge(&state.db).await.map_err(db_error)?;
    Ok(Json(json!({"deleted": deleted})))
}

// ------------------------------------------------------------ model prices

/// GET /admin/model-prices: configured per-model pricing used for cost
/// estimation (per million tokens).
pub async fn list_model_prices(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let rows = sqlx::query(
        "SELECT model, input_per_million, output_per_million, cached_input_per_million          FROM model_prices ORDER BY model",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;

    let prices: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "model": row.get::<String, _>("model"),
                "input_per_million": row.get::<f64, _>("input_per_million"),
                "output_per_million": row.get::<f64, _>("output_per_million"),
                "cached_input_per_million": row.get::<Option<f64>, _>("cached_input_per_million"),
            })
        })
        .collect();

    Ok(Json(json!({"prices": prices})))
}

/// POST /admin/model-prices: upserts pricing for one model.
pub async fn set_model_price(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    require_admin(&state, &headers)?;

    let model = required_string(&body, "model")?;
    let input = optional_f64(&body, "input_per_million")?
        .ok_or_else(|| ApiError::bad_request("input_per_million is required"))?;
    let output = optional_f64(&body, "output_per_million")?
        .ok_or_else(|| ApiError::bad_request("output_per_million is required"))?;
    if input < 0.0 || output < 0.0 {
        return Err(ApiError::bad_request("prices must not be negative"));
    }
    let cached = optional_f64(&body, "cached_input_per_million")?;

    sqlx::query(
        "INSERT INTO model_prices (model, input_per_million, output_per_million, cached_input_per_million, updated_at) \
         VALUES ($1, $2, $3, $4, $5) \
         ON CONFLICT(model) DO UPDATE SET \
             input_per_million = excluded.input_per_million, \
             output_per_million = excluded.output_per_million, \
             cached_input_per_million = excluded.cached_input_per_million, \
             updated_at = excluded.updated_at",
    )
    .bind(&model)
    .bind(input)
    .bind(output)
    .bind(cached)
    .bind(crate::time::timestamp())
    .execute(&state.db)
    .await
    .map_err(db_error)?;

    Ok(Json(json!({"model": model})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    async fn app_state() -> Arc<AppState> {
        let pool = crate::db::init("sqlite::memory:").await.unwrap();
        let config = Config {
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

    fn admin_headers() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer test-admin-token-0123456789".parse().unwrap(),
        );
        headers
    }

    fn state_of(state: &Arc<AppState>) -> State<Arc<AppState>> {
        State(state.clone())
    }

    async fn seed_provider(state: &AppState, name: &str) -> i64 {
        sqlx::query("INSERT INTO providers (name, adapter_type, base_url) VALUES ($1, 'openai_compat', 'https://example.test/v1') RETURNING id")
            .bind(name)
            .fetch_one(&state.db)
            .await
            .unwrap()
            .get::<i64, _>("id")
    }

    #[tokio::test]
    async fn admin_endpoints_reject_missing_or_wrong_token() {
        let state = app_state().await;

        let missing = list_providers(state_of(&state), HeaderMap::new()).await;
        assert!(matches!(missing, Err(ApiError::Unauthorized(_))));

        let mut wrong = HeaderMap::new();
        wrong.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer nope".parse().unwrap(),
        );
        let rejected = list_providers(state_of(&state), wrong).await;
        assert!(matches!(rejected, Err(ApiError::Unauthorized(_))));
    }

    #[tokio::test]
    async fn provider_crud_roundtrip() {
        let state = app_state().await;
        let headers = admin_headers();

        let created = create_provider(
            state_of(&state),
            headers.clone(),
            Json(json!({"name": "openrouter", "adapter_type": "openai_compat", "base_url": "https://openrouter.test/v1"})),
        )
        .await
        .unwrap();
        let id = created.0["id"].as_i64().unwrap();

        let listed = list_providers(state_of(&state), headers.clone())
            .await
            .unwrap();
        let providers = listed.0["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0]["name"], "openrouter");
        assert_eq!(providers[0]["rotation"], "round_robin");
        assert_eq!(providers[0]["enabled"], true);
        assert_eq!(providers[0]["key_count"], 0);

        let _ = update_provider(
            state_of(&state),
            headers.clone(),
            Path(id),
            Json(json!({"enabled": false, "rotation": "least_used"})),
        )
        .await
        .unwrap();
        let listed = list_providers(state_of(&state), headers.clone())
            .await
            .unwrap();
        assert_eq!(listed.0["providers"][0]["enabled"], false);
        assert_eq!(listed.0["providers"][0]["rotation"], "least_used");

        let _ = delete_provider(state_of(&state), headers.clone(), Path(id))
            .await
            .unwrap();
        let listed = list_providers(state_of(&state), headers).await.unwrap();
        assert_eq!(listed.0["providers"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn provider_delete_blocked_when_referenced_by_target() {
        let state = app_state().await;
        let headers = admin_headers();
        let provider_id = seed_provider(&state, "p").await;

        let route_id = create_route(
            state_of(&state),
            headers.clone(),
            Json(json!({"name": "alias"})),
        )
        .await
        .unwrap()
        .0["id"]
            .as_i64()
            .unwrap();
        let _ = create_target(
            state_of(&state),
            headers.clone(),
            Path(route_id),
            Json(json!({"provider_id": provider_id, "upstream_model": "m"})),
        )
        .await
        .unwrap();

        let blocked = delete_provider(state_of(&state), headers, Path(provider_id)).await;
        assert!(
            matches!(blocked, Err(ApiError::BadRequest(message)) if message.contains("referenced"))
        );
    }

    #[tokio::test]
    async fn duplicate_provider_name_is_rejected() {
        let state = app_state().await;
        let headers = admin_headers();
        let _ = create_provider(
            state_of(&state),
            headers.clone(),
            Json(json!({"name": "dup", "base_url": "https://a.test"})),
        )
        .await
        .unwrap();
        let again = create_provider(
            state_of(&state),
            headers,
            Json(json!({"name": "dup", "base_url": "https://b.test"})),
        )
        .await;
        assert!(
            matches!(again, Err(ApiError::BadRequest(message)) if message.contains("already exists"))
        );
    }

    #[tokio::test]
    async fn provider_keys_are_encrypted_and_never_listed_raw() {
        let state = app_state().await;
        let headers = admin_headers();
        let provider_id = seed_provider(&state, "p").await;

        let created = create_key(
            state_of(&state),
            headers.clone(),
            Path(provider_id),
            Json(json!({"api_key": "sk-upstream-secret", "weight": 2})),
        )
        .await
        .unwrap();
        let key_id = created.0["id"].as_i64().unwrap();

        let listed = list_keys(state_of(&state), headers.clone(), Path(provider_id))
            .await
            .unwrap();
        let rendered = listed.0.to_string();
        assert!(!rendered.contains("sk-upstream-secret"));
        assert_eq!(listed.0["keys"][0]["weight"], 2);
        assert_eq!(listed.0["keys"][0]["status"], "active");

        let encrypted: String =
            sqlx::query_scalar("SELECT encrypted_key FROM api_keys WHERE id = $1")
                .bind(key_id)
                .fetch_one(&state.db)
                .await
                .unwrap();
        let decrypted = crate::crypto::decrypt(&state.config.encryption_key, &encrypted).unwrap();
        assert_eq!(decrypted, b"sk-upstream-secret");

        let _ = update_key(
            state_of(&state),
            headers.clone(),
            Path(key_id),
            Json(json!({"status": "disabled"})),
        )
        .await
        .unwrap();
        let status: String = sqlx::query_scalar("SELECT status FROM api_keys WHERE id = $1")
            .bind(key_id)
            .fetch_one(&state.db)
            .await
            .unwrap();
        assert_eq!(status, "disabled");

        let _ = delete_key(state_of(&state), headers, Path(key_id))
            .await
            .unwrap();
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM api_keys")
            .fetch_one(&state.db)
            .await
            .unwrap();
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn reactivating_key_clears_cooldown() {
        let state = app_state().await;
        let headers = admin_headers();
        let provider_id = seed_provider(&state, "p").await;
        let key_id = create_key(
            state_of(&state),
            headers.clone(),
            Path(provider_id),
            Json(json!({"api_key": "sk-x"})),
        )
        .await
        .unwrap()
        .0["id"]
            .as_i64()
            .unwrap();

        sqlx::query("UPDATE api_keys SET status = 'cooldown', cooldown_until = $1, recent_errors = 2 WHERE id = $2")
            .bind(auth::unix_now() + 600)
            .bind(key_id)
            .execute(&state.db)
            .await
            .unwrap();

        let _ = update_key(
            state_of(&state),
            headers,
            Path(key_id),
            Json(json!({"status": "active"})),
        )
        .await
        .unwrap();
        let (status, recent, cooldown): (String, i64, Option<i64>) = sqlx::query_as(
            "SELECT status, recent_errors, cooldown_until FROM api_keys WHERE id = $1",
        )
        .bind(key_id)
        .fetch_one(&state.db)
        .await
        .unwrap();
        assert_eq!(status, "active");
        assert_eq!(recent, 0);
        assert_eq!(cooldown, None);
    }

    #[tokio::test]
    async fn route_crud_with_targets() {
        let state = app_state().await;
        let headers = admin_headers();
        let provider_id = seed_provider(&state, "p").await;

        let route_id = create_route(
            state_of(&state),
            headers.clone(),
            Json(json!({"name": "fast", "system_prompt": "be brief", "system_prompt_mode": "prepend"})),
        )
        .await
        .unwrap()
        .0["id"]
            .as_i64()
            .unwrap();

        let target_id = create_target(
            state_of(&state),
            headers.clone(),
            Path(route_id),
            Json(json!({"provider_id": provider_id, "upstream_model": "gpt-x", "priority": 1, "weight": 3})),
        )
        .await
        .unwrap()
        .0["id"]
            .as_i64()
            .unwrap();

        let listed = list_routes(state_of(&state), headers.clone())
            .await
            .unwrap();
        let route = &listed.0["routes"][0];
        assert_eq!(route["name"], "fast");
        assert_eq!(route["targets"][0]["provider_name"], "p");
        assert_eq!(route["targets"][0]["upstream_model"], "gpt-x");
        assert_eq!(route["targets"][0]["weight"], 3);

        let targets = list_targets(state_of(&state), headers.clone(), Path(route_id))
            .await
            .unwrap();
        assert_eq!(targets.0["targets"].as_array().unwrap().len(), 1);

        let _ = update_route(
            state_of(&state),
            headers.clone(),
            Path(route_id),
            Json(json!({"system_prompt_mode": "replace"})),
        )
        .await
        .unwrap();
        let mode: String =
            sqlx::query_scalar("SELECT system_prompt_mode FROM routes WHERE id = $1")
                .bind(route_id)
                .fetch_one(&state.db)
                .await
                .unwrap();
        assert_eq!(mode, "replace");

        let _ = delete_target(state_of(&state), headers.clone(), Path(target_id))
            .await
            .unwrap();
        let _ = delete_route(state_of(&state), headers, Path(route_id))
            .await
            .unwrap();
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM route_targets")
            .fetch_one(&state.db)
            .await
            .unwrap();
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn target_with_unknown_provider_is_rejected() {
        let state = app_state().await;
        let headers = admin_headers();
        let route_id = create_route(
            state_of(&state),
            headers.clone(),
            Json(json!({"name": "r"})),
        )
        .await
        .unwrap()
        .0["id"]
            .as_i64()
            .unwrap();

        let rejected = create_target(
            state_of(&state),
            headers,
            Path(route_id),
            Json(json!({"provider_id": 9999, "upstream_model": "m"})),
        )
        .await;
        assert!(matches!(rejected, Err(ApiError::BadRequest(_))));
    }

    #[tokio::test]
    async fn client_key_created_raw_once_and_hash_stored() {
        let state = app_state().await;
        let headers = admin_headers();

        let created = create_client_key(
            state_of(&state),
            headers.clone(),
            Json(json!({"name": "cli", "rpm": 60, "monthly_quota": 1000})),
        )
        .await
        .unwrap();
        let raw = created.0["key"].as_str().unwrap().to_string();
        let id = created.0["id"].as_i64().unwrap();
        assert!(raw.starts_with("sk-gw-"));

        let listed = list_client_keys(state_of(&state), headers.clone())
            .await
            .unwrap();
        let rendered = listed.0.to_string();
        assert!(!rendered.contains(&raw));
        assert!(!rendered.contains(&auth::hash_key(&raw)));
        assert_eq!(listed.0["client_keys"][0]["rpm"], 60);

        let _ = update_client_key(
            state_of(&state),
            headers.clone(),
            Path(id),
            Json(json!({"monthly_quota": 5000, "enabled": false})),
        )
        .await
        .unwrap();
        let (quota, enabled): (i64, i64) =
            sqlx::query_as("SELECT monthly_quota, enabled FROM client_keys WHERE id = $1")
                .bind(id)
                .fetch_one(&state.db)
                .await
                .unwrap();
        assert_eq!(quota, 5000);
        assert_eq!(enabled, 0);

        let _ = delete_client_key(state_of(&state), headers, Path(id))
            .await
            .unwrap();
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM client_keys")
            .fetch_one(&state.db)
            .await
            .unwrap();
        assert_eq!(count, 0);
    }

    async fn seed_log(
        state: &AppState,
        model: &str,
        prompt: i64,
        cached: i64,
        completion: i64,
        cost: f64,
    ) {
        sqlx::query(
            "INSERT INTO request_logs (route, model, provider, prompt_tokens, completion_tokens, \
             cache_read_tokens, cost, latency_ms, status, created_at) \
             VALUES ('r', $1, 'p', $2, $3, $4, $5, 10, 200, $6)",
        )
        .bind(model)
        .bind(prompt)
        .bind(completion)
        .bind(cached)
        .bind(cost)
        .bind(crate::time::timestamp())
        .execute(&state.db)
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn usage_summary_and_top_models_endpoints() {
        let state = app_state().await;
        let headers = admin_headers();
        seed_log(&state, "m1", 100, 50, 10, 0.5).await;
        seed_log(&state, "m1", 200, 0, 20, 0.25).await;
        seed_log(&state, "m2", 40, 0, 4, 0.1).await;

        let summary = usage_summary(
            state_of(&state),
            headers.clone(),
            Query(UsageQuery {
                group_by: Some("model".to_string()),
                from: None,
                to: None,
                limit: None,
            }),
        )
        .await
        .unwrap();
        let rows = summary.0["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["group"], "m1");
        assert_eq!(rows[0]["requests"], 2);
        assert_eq!(rows[0]["cache_read_tokens"], 50);
        assert_eq!(rows[0]["cache_hit_rate"], 0.167);
        assert!((rows[0]["cost"].as_f64().unwrap() - 0.75).abs() < 1e-9);

        let top = usage_top_models(
            state_of(&state),
            headers.clone(),
            Query(UsageQuery {
                group_by: None,
                from: None,
                to: None,
                limit: Some(1),
            }),
        )
        .await
        .unwrap();
        let models = top.0["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["group"], "m1");
    }

    #[tokio::test]
    async fn usage_summary_rejects_unknown_group_by() {
        let state = app_state().await;
        let rejected = usage_summary(
            state_of(&state),
            admin_headers(),
            Query(UsageQuery {
                group_by: Some("bogus".to_string()),
                from: None,
                to: None,
                limit: None,
            }),
        )
        .await;
        assert!(matches!(rejected, Err(ApiError::Internal(_))));
    }

    #[tokio::test]
    async fn model_prices_upsert_and_list() {
        let state = app_state().await;
        let headers = admin_headers();

        let body = json!({"model": "gpt-x", "input_per_million": 3.0, "output_per_million": 15.0,
                          "cached_input_per_million": 0.3});
        let _ = set_model_price(state_of(&state), headers.clone(), Json(body.clone()))
            .await
            .unwrap();
        let mut updated = body.clone();
        updated["input_per_million"] = json!(4.0);
        updated["cached_input_per_million"] = json!(Value::Null);
        let _ = set_model_price(state_of(&state), headers.clone(), Json(updated)).await;

        let listed = list_model_prices(state_of(&state), headers).await.unwrap();
        let prices = listed.0["prices"].as_array().unwrap();
        assert_eq!(prices.len(), 1);
        assert_eq!(prices[0]["model"], "gpt-x");
        assert_eq!(prices[0]["input_per_million"], 4.0);
        assert_eq!(prices[0]["output_per_million"], 15.0);
        assert!(prices[0]["cached_input_per_million"].is_null());
    }

    #[tokio::test]
    async fn model_price_with_negative_value_is_rejected() {
        let state = app_state().await;
        let rejected = set_model_price(
            state_of(&state),
            admin_headers(),
            Json(json!({"model": "m", "input_per_million": -1.0, "output_per_million": 1.0})),
        )
        .await;
        assert!(
            matches!(rejected, Err(ApiError::BadRequest(message)) if message.contains("negative"))
        );
    }

    #[tokio::test]
    async fn usage_logs_returns_most_recent_first() {
        let state = app_state().await;
        let headers = admin_headers();
        seed_log(&state, "m1", 10, 0, 1, 0.0).await;
        seed_log(&state, "m2", 20, 0, 2, 0.0).await;

        let logs = usage_logs(
            state_of(&state),
            headers,
            Query(UsageQuery {
                group_by: None,
                from: None,
                to: None,
                limit: Some(1),
            }),
        )
        .await
        .unwrap();
        let rows = logs.0["logs"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["model"], "m2");
    }
}
