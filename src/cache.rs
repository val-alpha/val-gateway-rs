//! Exact-match response cache (D5 later phase).
//!
//! A route that sets `cache_ttl_seconds` opts in: after the system prompt is
//! applied, the canonical request is hashed together with the route id and the
//! client wire format. On a hit the stored response body is replayed without
//! contacting any upstream; on a miss the fresh response body is stored. Hits
//! are bypassed per request with an `X-Cache: bypass` header.
//!
//! Semantics and limits:
//! - Exact match only: any difference in messages, sampling parameters, tools
//!   or provider-specific extra fields produces a different key.
//! - The stored body is replayed verbatim, so cached responses repeat the
//!   request id and timestamps of the original response.
//! - The cache lives at the route level: retargeting a route does not
//!   invalidate it. Entries expire lazily against the route's current TTL and
//!   storing prunes the route's expired rows; `purge` clears everything.

use sha2::{Digest, Sha256};
use sqlx::{AnyPool, Row};

use crate::providers::ChatRequest;

/// Hashes the cache identity of a request: wire format, route and the full
/// canonical request (messages, sampling parameters, tools, extras and the
/// stream flag, which also separates stream from non-stream bodies).
pub fn cache_key(format: &str, route_id: i64, request: &ChatRequest) -> String {
    let request_json =
        serde_json::to_string(request).expect("ChatRequest serialization cannot fail");
    let mut hasher = Sha256::new();
    hasher.update(format.as_bytes());
    hasher.update([0x1f]);
    hasher.update(route_id.to_le_bytes());
    hasher.update([0x1f]);
    hasher.update(request_json.as_bytes());
    hex::encode(hasher.finalize())
}

/// True when the request asks to skip the cache for this call.
pub fn is_bypass(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get("x-cache")
        .and_then(|value| value.to_str().ok())
        .map(|value| value.trim().eq_ignore_ascii_case("bypass"))
        .unwrap_or(false)
}

pub struct CachedResponse {
    pub model: String,
    pub body: String,
}

/// Returns the cached body for the key when it exists and is still inside the
/// route's TTL. Expiry is checked against the current TTL, so lowering a
/// route's TTL immediately shortens its cached entries.
pub async fn lookup(
    db: &AnyPool,
    key: &str,
    ttl_seconds: i64,
) -> Result<Option<CachedResponse>, sqlx::Error> {
    if ttl_seconds <= 0 {
        return Ok(None);
    }
    let cutoff = crate::auth::unix_now() - ttl_seconds;
    let row = sqlx::query(
        "SELECT model, body FROM response_cache WHERE cache_key = $1 AND created_at >= $2",
    )
    .bind(key)
    .bind(cutoff)
    .fetch_optional(db)
    .await?;
    Ok(row.map(|row| CachedResponse {
        model: row.get("model"),
        body: row.get("body"),
    }))
}

/// Identity of one cacheable response, built by the caller from the resolved
/// route and canonical request.
pub struct Entry<'a> {
    pub key: &'a str,
    pub route_id: i64,
    pub route_name: &'a str,
    pub format: &'a str,
}

/// Stores a response body and prunes the route's expired entries in the same
/// write, which keeps the table bounded without a background job.
pub async fn store(
    db: &AnyPool,
    entry: &Entry<'_>,
    model: &str,
    body: &str,
    ttl_seconds: i64,
) -> Result<(), sqlx::Error> {
    let now = crate::auth::unix_now();
    let mut transaction = db.begin().await?;
    sqlx::query(
        "INSERT INTO response_cache \
         (cache_key, route_id, route_name, model, format, body, created_at) \
         VALUES ($1, $2, $3, $4, $5, $6, $7) \
         ON CONFLICT(cache_key) DO UPDATE SET \
             route_id = excluded.route_id, \
             route_name = excluded.route_name, \
             model = excluded.model, \
             format = excluded.format, \
             body = excluded.body, \
             created_at = excluded.created_at",
    )
    .bind(entry.key)
    .bind(entry.route_id)
    .bind(entry.route_name)
    .bind(model)
    .bind(entry.format)
    .bind(body)
    .bind(now)
    .execute(&mut *transaction)
    .await?;
    sqlx::query("DELETE FROM response_cache WHERE route_id = $1 AND created_at < $2")
        .bind(entry.route_id)
        .bind(now - ttl_seconds)
        .execute(&mut *transaction)
        .await?;
    transaction.commit().await?;
    Ok(())
}

/// Deletes every cached response; returns the number of removed entries.
pub async fn purge(db: &AnyPool) -> Result<u64, sqlx::Error> {
    let result = sqlx::query("DELETE FROM response_cache")
        .execute(db)
        .await?;
    Ok(result.rows_affected())
}

/// Number of cached responses, for the admin dashboard.
pub async fn entry_count(db: &AnyPool) -> Result<i64, sqlx::Error> {
    let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM response_cache")
        .fetch_one(db)
        .await?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{CanonicalEvent, ChatMessage, Usage};

    fn request(model: &str, content: &str, stream: bool) -> ChatRequest {
        ChatRequest {
            model: model.to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: content.to_string(),
                images: Vec::new(),
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            stream,
            max_tokens: Some(64),
            temperature: None,
            extra: Default::default(),
            tools: Vec::new(),
            tool_choice: None,
            stop: None,
            top_p: None,
            top_k: None,
            ..Default::default()
        }
    }

    #[test]
    fn key_separates_format_route_and_request() {
        let plain = request("alias", "hello", false);
        let same = request("alias", "hello", false);
        assert_eq!(
            cache_key("openai", 1, &plain),
            cache_key("openai", 1, &same)
        );
        assert_ne!(
            cache_key("openai", 1, &plain),
            cache_key("anthropic", 1, &plain)
        );
        assert_ne!(
            cache_key("openai", 1, &plain),
            cache_key("openai", 2, &plain)
        );
        let streamed = request("alias", "hello", true);
        assert_ne!(
            cache_key("openai", 1, &plain),
            cache_key("openai", 1, &streamed)
        );
        let changed = request("alias", "hello!", false);
        assert_ne!(
            cache_key("openai", 1, &plain),
            cache_key("openai", 1, &changed)
        );
    }

    #[test]
    fn bypass_requires_exact_value() {
        use axum::http::HeaderMap;
        let mut headers = HeaderMap::new();
        assert!(!is_bypass(&headers));
        headers.insert("x-cache", "bypass".parse().unwrap());
        assert!(is_bypass(&headers));
        headers.insert("x-cache", "BYPASS".parse().unwrap());
        assert!(is_bypass(&headers));
        headers.insert("x-cache", "hit".parse().unwrap());
        assert!(!is_bypass(&headers));
    }

    async fn pool() -> sqlx::AnyPool {
        let pool = crate::db::init("sqlite::memory:").await.unwrap();
        pool
    }

    #[tokio::test]
    async fn store_lookup_and_purge_roundtrip() {
        let pool = pool().await;
        let key = cache_key("openai", 1, &request("alias", "hello", false));
        let entry = Entry {
            key: &key,
            route_id: 1,
            route_name: "alias",
            format: "openai",
        };
        store(&pool, &entry, "upstream-model", "{\"ok\":true}", 300)
            .await
            .unwrap();
        let hit = lookup(&pool, &key, 300)
            .await
            .unwrap()
            .expect("fresh entry");
        assert_eq!(hit.model, "upstream-model");
        assert_eq!(hit.body, "{\"ok\":true}");

        assert!(
            lookup(&pool, &key, 0).await.unwrap().is_none(),
            "ttl 0 disables reads"
        );
        assert_eq!(purge(&pool).await.unwrap(), 1);
        assert_eq!(entry_count(&pool).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn store_prunes_expired_route_entries() {
        let pool = pool().await;
        sqlx::query(
            "INSERT INTO response_cache (cache_key, route_id, route_name, model, format, body, created_at) \
             VALUES ('old', 1, 'alias', 'm', 'openai', '{}', 0)",
        )
        .execute(&pool)
        .await
        .unwrap();
        let entry = Entry {
            key: "new",
            route_id: 1,
            route_name: "alias",
            format: "openai",
        };
        store(&pool, &entry, "m", "{}", 300).await.unwrap();
        let remaining: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM response_cache")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(remaining, 1, "the expired row is pruned by the next store");
    }

    #[test]
    fn canonical_events_roundtrip_through_json() {
        let events = vec![
            CanonicalEvent::Reasoning {
                content: "think".to_string(),
            },
            CanonicalEvent::Delta {
                content: "answer".to_string(),
            },
            CanonicalEvent::ToolCallDelta {
                index: 0,
                id: Some("call_1".to_string()),
                name: Some("get_weather".to_string()),
                arguments: "{\"city\":".to_string(),
            },
            CanonicalEvent::Finish {
                finish_reason: "tool_calls".to_string(),
                usage: Some(Usage {
                    prompt_tokens: 10,
                    completion_tokens: 4,
                    cache_read_tokens: 2,
                }),
                logprobs: None,
            },
        ];
        let json = serde_json::to_string(&events).unwrap();
        let parsed: Vec<CanonicalEvent> = serde_json::from_str(&json).unwrap();
        assert_eq!(format!("{events:?}"), format!("{parsed:?}"));
    }
}
