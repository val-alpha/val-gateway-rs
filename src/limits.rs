use std::collections::HashMap;
use std::sync::Mutex;

use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use sqlx::Row;

use crate::auth::{unix_now, ClientKey};
use crate::state::AppState;

/// Remaining allowances for a client key, rendered as `X-RateLimit-Remaining-*`
/// response headers (D8). Fields left as `None` mean the limit is not set.
#[derive(Debug, Default, Clone)]
pub struct Remaining {
    pub rpm: Option<i64>,
    pub rpd: Option<i64>,
    pub monthly_quota: Option<i64>,
    pub token_quota: Option<i64>,
    pub budget: Option<f64>,
}

fn insert_header(headers: &mut HeaderMap, name: &'static str, value: Option<String>) {
    if let Some(value) = value {
        if let Ok(value) = HeaderValue::from_str(&value) {
            headers.insert(name, value);
        }
    }
}

impl Remaining {
    pub fn headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        insert_header(
            &mut headers,
            "x-ratelimit-remaining-rpm",
            self.rpm.map(|v| v.to_string()),
        );
        insert_header(
            &mut headers,
            "x-ratelimit-remaining-rpd",
            self.rpd.map(|v| v.to_string()),
        );
        insert_header(
            &mut headers,
            "x-ratelimit-remaining-monthly-requests",
            self.monthly_quota.map(|v| v.to_string()),
        );
        insert_header(
            &mut headers,
            "x-ratelimit-remaining-monthly-tokens",
            self.token_quota.map(|v| v.to_string()),
        );
        insert_header(
            &mut headers,
            "x-ratelimit-remaining-budget",
            self.budget.map(|v| format!("{v:.4}")),
        );
        headers
    }
}

/// In-memory fixed one-minute request windows per client key (D8). Survives
/// only within the process; day and month counters live in SQLite instead.
pub struct RateLimiter {
    windows: Mutex<HashMap<i64, (i64, i64)>>,
}

impl RateLimiter {
    pub fn new() -> Self {
        Self {
            windows: Mutex::new(HashMap::new()),
        }
    }

    /// Counts one request in the current window. Returns `Ok(remaining)` or
    /// `Err(retry_after_seconds)` when the per-minute limit is exceeded.
    fn hit(&self, key_id: i64, limit: i64, now: i64) -> Result<i64, i64> {
        let mut windows = self.windows.lock().expect("rate limiter mutex poisoned");
        let window_start = now - (now % 60);
        let entry = windows.entry(key_id).or_insert((window_start, 0));
        if entry.0 != window_start {
            *entry = (window_start, 0);
        }
        if entry.1 + 1 > limit {
            return Err(window_start + 60 - now);
        }
        entry.1 += 1;
        Ok(limit - entry.1)
    }
}

impl Default for RateLimiter {
    fn default() -> Self {
        Self::new()
    }
}

fn error_response(
    status: StatusCode,
    error_type: &str,
    message: String,
    headers: HeaderMap,
) -> Response {
    let mut response = (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": error_type,
                "code": status.as_u16(),
            }
        })),
    )
        .into_response();
    response.headers_mut().extend(headers);
    response
}

fn limited_response(remaining: &Remaining, retry_after: Option<i64>, message: String) -> Response {
    let mut headers = remaining.headers();
    if let Some(retry_after) = retry_after {
        if let Ok(value) = HeaderValue::from_str(&retry_after.to_string()) {
            headers.insert(header::RETRY_AFTER, value);
        }
    }
    error_response(
        StatusCode::TOO_MANY_REQUESTS,
        "rate_limit_error",
        message,
        headers,
    )
}

fn forbidden_route(route: &str, allowed: &str) -> Response {
    let mut headers = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(allowed) {
        headers.insert("x-allowed-routes", value);
    }
    error_response(
        StatusCode::FORBIDDEN,
        "permission_error",
        format!("client key is not allowed to use route '{route}'"),
        headers,
    )
}

/// Enforces the client key's limits (D8) before a request is dispatched.
/// Returns the remaining allowances on success, or a ready-to-send 429/403
/// response on violation.
pub async fn enforce_limits(
    state: &AppState,
    client_key: &ClientKey,
    route: Option<&str>,
) -> Result<Remaining, Response> {
    if let Some(allowed) = client_key.allowed_routes.as_deref() {
        if let Some(route) = route {
            let allowed_routes: Vec<&str> = allowed
                .split(',')
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .collect();
            // "all" is a wildcard: the key may call every route.
            if !allowed_routes.contains(&"all") && !allowed_routes.contains(&route) {
                return Err(forbidden_route(route, allowed));
            }
        }
    }

    let mut remaining = Remaining::default();
    let now = unix_now();

    if let Some(limit) = client_key.rpm {
        match state.limiter.hit(client_key.id, limit, now) {
            Ok(left) => remaining.rpm = Some(left),
            Err(retry_after) => {
                remaining.rpm = Some(0);
                return Err(limited_response(
                    &remaining,
                    Some(retry_after),
                    format!("rate limit exceeded: {limit} requests per minute"),
                ));
            }
        }
    }

    let today = crate::time::today();
    let month_period = crate::time::month();
    let day_requests: i64 =
        sqlx::query("SELECT requests FROM client_key_usage WHERE key_id = $1 AND period = $2")
            .bind(client_key.id)
            .bind(&today)
            .fetch_optional(&state.db)
            .await
            .ok()
            .flatten()
            .and_then(|row| row.try_get("requests").ok())
            .unwrap_or(0);

    let month: Option<(i64, i64, f64)> = sqlx::query_as(
        "SELECT requests, tokens, cost FROM client_key_usage WHERE key_id = $1 AND period = $2",
    )
    .bind(client_key.id)
    .bind(&month_period)
    .fetch_optional(&state.db)
    .await
    .ok()
    .flatten();
    let (month_requests, month_tokens, month_cost) = month.unwrap_or((0, 0, 0.0));

    if let Some(limit) = client_key.rpd {
        if day_requests + 1 > limit {
            return Err(limited_response(
                &remaining,
                None,
                format!("daily limit exceeded: {limit} requests per day"),
            ));
        }
        remaining.rpd = Some((limit - day_requests - 1).max(0));
    }

    if let Some(limit) = client_key.monthly_quota {
        if month_requests + 1 > limit {
            return Err(limited_response(
                &remaining,
                None,
                format!("monthly quota exceeded: {limit} requests per month"),
            ));
        }
        remaining.monthly_quota = Some((limit - month_requests - 1).max(0));
    }

    if let Some(limit) = client_key.token_quota {
        if month_tokens >= limit {
            return Err(limited_response(
                &remaining,
                None,
                format!("token quota exceeded: {limit} tokens this month"),
            ));
        }
        remaining.token_quota = Some((limit - month_tokens).max(0));
    }

    if let Some(limit) = client_key.budget {
        if month_cost >= limit {
            return Err(limited_response(
                &remaining,
                None,
                format!("budget exceeded: {limit:.2} this month"),
            ));
        }
        remaining.budget = Some((limit - month_cost).max(0.0));
    }

    Ok(remaining)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::sync::Arc;

    async fn app_state() -> Arc<AppState> {
        let pool = crate::db::init("sqlite::memory:").await.unwrap();
        let config = Config {
            host: "127.0.0.1".to_string(),
            port: 0,
            database_url: "sqlite::memory:".to_string(),
            encryption_key: [3u8; 32],
            admin_token: "test-admin-token-0123456789".to_string(),
            connect_timeout_secs: 5,
            read_timeout_secs: 60,
        };
        AppState::new(pool, config).unwrap()
    }

    fn key(limits: &[(&str, i64)]) -> ClientKey {
        let mut client_key = ClientKey {
            id: 1,
            name: "test".to_string(),
            rpm: None,
            rpd: None,
            monthly_quota: None,
            token_quota: None,
            budget: None,
            allowed_routes: None,
        };
        for (field, value) in limits {
            match *field {
                "rpm" => client_key.rpm = Some(*value),
                "rpd" => client_key.rpd = Some(*value),
                "monthly_quota" => client_key.monthly_quota = Some(*value),
                "token_quota" => client_key.token_quota = Some(*value),
                "budget" => client_key.budget = Some(*value as f64),
                _ => {}
            }
        }
        client_key
    }

    #[test]
    fn rpm_window_blocks_excess_and_resets() {
        let limiter = RateLimiter::new();
        assert_eq!(limiter.hit(1, 2, 960).unwrap(), 1);
        assert_eq!(limiter.hit(1, 2, 999).unwrap(), 0);
        let retry = limiter.hit(1, 2, 1005).unwrap_err();
        assert_eq!(retry, 15);
        assert_eq!(limiter.hit(1, 2, 1020).unwrap(), 1);
    }

    #[test]
    fn rpm_windows_are_per_key() {
        let limiter = RateLimiter::new();
        assert!(limiter.hit(1, 1, 1000).is_ok());
        assert!(limiter.hit(2, 1, 1000).is_ok());
        assert!(limiter.hit(1, 1, 1000).is_err());
    }

    #[tokio::test]
    async fn unlimited_key_gets_no_remaining_headers() {
        let state = app_state().await;
        let remaining = enforce_limits(&state, &key(&[]), Some("r")).await.unwrap();
        assert!(remaining.headers().is_empty());
    }

    #[tokio::test]
    async fn allowed_routes_blocks_other_routes_with_403() {
        let state = app_state().await;
        let mut client_key = key(&[]);
        client_key.allowed_routes = Some("fast, cheap".to_string());

        enforce_limits(&state, &client_key, Some("fast"))
            .await
            .unwrap();
        enforce_limits(&state, &client_key, Some("cheap"))
            .await
            .unwrap();
        let blocked = enforce_limits(&state, &client_key, Some("secret"))
            .await
            .unwrap_err();
        assert_eq!(blocked.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn allowed_routes_all_is_a_wildcard() {
        let state = app_state().await;
        let mut client_key = key(&[]);
        client_key.allowed_routes = Some("all".to_string());

        enforce_limits(&state, &client_key, Some("any-route"))
            .await
            .unwrap();
        enforce_limits(&state, &client_key, Some("another"))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn rpm_limit_returns_429_with_retry_after() {
        let state = app_state().await;
        let client_key = key(&[("rpm", 1)]);

        let first = enforce_limits(&state, &client_key, None).await.unwrap();
        assert_eq!(first.rpm, Some(0));

        let second = enforce_limits(&state, &client_key, None).await.unwrap_err();
        assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(second.headers().get(header::RETRY_AFTER).is_some());
        assert_eq!(
            second.headers().get("x-ratelimit-remaining-rpm"),
            Some(&HeaderValue::from_static("0"))
        );
    }

    async fn seed_client_key(state: &AppState, id: i64) {
        sqlx::query("INSERT INTO client_keys (id, name, key_hash) VALUES ($1, 'test', 'hash')")
            .bind(id)
            .execute(&state.db)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn rpd_limit_counts_today_usage() {
        let state = app_state().await;
        seed_client_key(&state, 1).await;
        sqlx::query(
            "INSERT INTO client_key_usage (key_id, period, requests, tokens, cost) \
             VALUES (1, $1, 5, 0, 0)",
        )
        .bind(crate::time::today())
        .execute(&state.db)
        .await
        .unwrap();
        let client_key = key(&[("rpd", 5)]);

        let blocked = enforce_limits(&state, &client_key, None).await.unwrap_err();
        assert_eq!(blocked.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn monthly_quota_token_quota_and_budget_enforced() {
        let state = app_state().await;
        seed_client_key(&state, 1).await;
        sqlx::query(
            "INSERT INTO client_key_usage (key_id, period, requests, tokens, cost) \
             VALUES (1, $1, 99, 1000, 9.5)",
        )
        .bind(crate::time::month())
        .execute(&state.db)
        .await
        .unwrap();

        let blocked_quota = enforce_limits(&state, &key(&[("monthly_quota", 99)]), None)
            .await
            .unwrap_err();
        assert_eq!(blocked_quota.status(), StatusCode::TOO_MANY_REQUESTS);

        let blocked_tokens = enforce_limits(&state, &key(&[("token_quota", 1000)]), None)
            .await
            .unwrap_err();
        assert_eq!(blocked_tokens.status(), StatusCode::TOO_MANY_REQUESTS);

        let blocked_budget = enforce_limits(&state, &key(&[("budget", 9)]), None)
            .await
            .unwrap_err();
        assert_eq!(blocked_budget.status(), StatusCode::TOO_MANY_REQUESTS);

        let within = enforce_limits(
            &state,
            &key(&[
                ("monthly_quota", 101),
                ("token_quota", 2000),
                ("budget", 10),
            ]),
            None,
        )
        .await
        .unwrap();
        assert_eq!(within.monthly_quota, Some(1));
        assert_eq!(within.token_quota, Some(1000));
        assert!((within.budget.unwrap() - 0.5).abs() < 1e-9);
    }
}
