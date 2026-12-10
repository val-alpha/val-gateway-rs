use axum::http::HeaderMap;
use sha2::{Digest, Sha256};
use sqlx::SqlitePool;

use crate::error::ApiError;

/// A verified gateway client key.
#[derive(Debug, Clone, sqlx::FromRow)]
#[allow(dead_code)] // id and name are surfaced by admin endpoints in phase 7
pub struct ClientKey {
    pub id: i64,
    pub name: String,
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
    let value = headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?;
    let token = value.strip_prefix("Bearer ")?;
    let token = token.trim();
    if token.is_empty() {
        None
    } else {
        Some(token.to_string())
    }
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
        "SELECT id, name FROM client_keys \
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
}
