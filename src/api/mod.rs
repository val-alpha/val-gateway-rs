pub mod admin;
pub mod anthropic;
pub mod v1;
pub mod web;

use axum::Json;
use serde_json::json;

/// Liveness probe. Returns 200 as soon as the server is serving; database and
/// config validation already happened during startup.
pub async fn health() -> Json<serde_json::Value> {
    Json(json!({"status": "ok"}))
}
