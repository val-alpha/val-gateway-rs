use axum::http::HeaderMap;
use sha2::{Digest, Sha256};
use sqlx::SqlitePool;

use crate::error::ApiError;

/// A verified gateway client key with its usage limits (D8).
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct ClientKey {
    pub id: i64,
    #[allow(dead_code)] // surfaced by logging and the admin UI
    pub name: String,
    pub rpm: Option<i64>,
    pub rpd: Option<i64>,
    pub monthly_quota: Option<i64>,
    pub token_quota: Option<i64>,
    pub budget: Option<f64>,
    pub allowed_routes: Option<String>,
}

/// Hashes a raw client key for storage/lookup. Raw keys are never persisted.
pub fn hash_key(raw: &str) -> String {
    hex::encode(Sha256::digest(raw.as_bytes()))
}

pub fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn extract_bearer(headers: &HeaderMap) -> Option<String> {
    let token = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(str::trim)
        .filter(|token| !token.is_empty());
    if token.is_some() {
        return token.map(str::to_string);
    }
    // Anthropic-native clients authenticate with x-api-key instead of the
    // Authorization header; accept both on /v1/messages.
    headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_string)
}

/// Verifies the Authorization header against an enabled, unexpired client key.
pub async fn require_client_key(
    pool: &SqlitePool,
    headers: &HeaderMap,
) -> Result<ClientKey, ApiError> {
    let raw = extract_bearer(headers)
        .ok_or_else(|| ApiError::unauthorized("missing Authorization bearer token"))?;

    if !raw.starts_with("sk-gw-") {
        return Err(ApiError::unauthorized("client keys must start with sk-gw-"));
    }

    let key_hash = hash_key(&raw);
    let now = unix_now();
    let client_key = sqlx::query_as::<_, ClientKey>(
        "SELECT id, name, rpm, rpd, monthly_quota, token_quota, budget, allowed_routes \
         FROM client_keys \
         WHERE key_hash = ? AND enabled = 1 AND (expires_at IS NULL OR expires_at > ?)",
    )
    .bind(&key_hash)
    .bind(now)
    .fetch_optional(pool)
    .await
    .map_err(|e| ApiError::internal(format!("client key lookup failed: {e}")))?
    .ok_or_else(|| ApiError::unauthorized("unknown, disabled, or expired client key"))?;

    Ok(client_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_deterministic_and_does_not_leak_raw_key() {
        let a = hash_key("sk-gw-abcdef");
        let b = hash_key("sk-gw-abcdef");
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
        assert!(!a.contains("abcdef"));
    }

    #[test]
    fn hash_differs_per_key() {
        assert_ne!(hash_key("sk-gw-a"), hash_key("sk-gw-b"));
    }

    #[test]
    fn x_api_key_header_is_accepted_when_authorization_absent() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-api-key",
            axum::http::HeaderValue::from_static("sk-gw-abc"),
        );
        assert_eq!(extract_bearer(&headers).as_deref(), Some("sk-gw-abc"));
    }

    #[test]
    fn authorization_header_wins_over_x_api_key() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-api-key",
            axum::http::HeaderValue::from_static("sk-gw-abc"),
        );
        headers.insert(
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Bearer sk-gw-xyz"),
        );
        assert_eq!(extract_bearer(&headers).as_deref(), Some("sk-gw-xyz"));
    }
}
