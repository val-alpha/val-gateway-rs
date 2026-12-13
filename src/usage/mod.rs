use serde::Serialize;
use sqlx::SqlitePool;

/// A completed client request to record in `request_logs`.
#[derive(Debug, Clone, Default)]
pub struct LogEntry {
    pub route: String,
    pub model: String,
    pub provider: Option<String>,
    pub key_id: Option<i64>,
    pub client_key_id: Option<i64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cache_read_tokens: u64,
    pub latency_ms: i64,
    pub status: i64,
    /// True when the response came from the gateway's exact-match response
    /// cache: no upstream call was made, so token counts stay zero.
    pub cache_hit: bool,
}

/// Upstream model pricing, per million tokens.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct ModelPrice {
    pub input_per_million: f64,
    pub output_per_million: f64,
    pub cached_input_per_million: Option<f64>,
}

/// One aggregate row of the usage summary, grouped by model, provider, route,
/// or client key.
#[derive(Debug, Clone, Serialize, sqlx::FromRow)]
pub struct UsageSummaryRow {
    pub group_name: String,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cache_read_tokens: i64,
    pub cost: f64,
    /// Largest single-request prompt size in the group. Context headroom is
    /// per request, so this is what a context limit must be compared against;
    /// the summed prompt_tokens above spans many requests and sessions.
    #[sqlx(default)]
    pub max_prompt_tokens: i64,
}

pub async fn price_of(db: &SqlitePool, model: &str) -> Result<Option<ModelPrice>, sqlx::Error> {
    sqlx::query_as(
        "SELECT input_per_million, output_per_million, cached_input_per_million \
         FROM model_prices WHERE model = ?",
    )
    .bind(model)
    .fetch_optional(db)
    .await
}

/// Estimates the cost of one request from its usage and the model's prices.
///
/// `prompt_tokens` follows the gateway's canonical semantics: it includes
/// cached tokens, so the cached portion is billed at the cached rate and the
/// rest at the plain input rate. Cached reads fall back to the input rate when
/// no cached price is configured. Unknown models cost nothing.
pub fn estimate_cost(
    price: Option<&ModelPrice>,
    prompt_tokens: u64,
    completion_tokens: u64,
    cache_read_tokens: u64,
) -> f64 {
    let Some(price) = price else {
        return 0.0;
    };
    let cached_rate = price
        .cached_input_per_million
        .unwrap_or(price.input_per_million);
    let billed_input = prompt_tokens.saturating_sub(cache_read_tokens);
    let million = 1_000_000.0;
    billed_input as f64 / million * price.input_per_million
        + cache_read_tokens as f64 / million * cached_rate
        + completion_tokens as f64 / million * price.output_per_million
}

/// Inserts a request log row with its estimated cost. Returns the cost.
pub async fn log_request(db: &SqlitePool, entry: &LogEntry) -> Result<f64, sqlx::Error> {
    let price = price_of(db, &entry.model).await?;
    let cost = estimate_cost(
        price.as_ref(),
        entry.prompt_tokens,
        entry.completion_tokens,
        entry.cache_read_tokens,
    );
    sqlx::query(
        "INSERT INTO request_logs \
         (route, model, provider, key_id, client_key_id, prompt_tokens, completion_tokens, \
          cache_read_tokens, cost, latency_ms, status, cache_hit) \
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    )
    .bind(&entry.route)
    .bind(&entry.model)
    .bind(&entry.provider)
    .bind(entry.key_id)
    .bind(entry.client_key_id)
    .bind(entry.prompt_tokens as i64)
    .bind(entry.completion_tokens as i64)
    .bind(entry.cache_read_tokens as i64)
    .bind(cost)
    .bind(entry.latency_ms)
    .bind(entry.status)
    .bind(entry.cache_hit)
    .execute(db)
    .await?;
    Ok(cost)
}

/// Accumulates one successful request into the daily and monthly usage
/// counters of a client key (D8): periods are UTC day and month strings.
pub async fn record_client_usage(
    db: &SqlitePool,
    client_key_id: i64,
    prompt_tokens: u64,
    completion_tokens: u64,
    cost: f64,
) -> Result<(), sqlx::Error> {
    let tokens = (prompt_tokens + completion_tokens) as i64;
    for format in ["%Y-%m-%d", "%Y-%m"] {
        sqlx::query(
            "INSERT INTO client_key_usage (key_id, period, requests, tokens, cost) \
             VALUES (?, strftime(?, 'now'), 1, ?, ?) \
             ON CONFLICT(key_id, period) DO UPDATE SET \
                 requests = requests + 1, \
                 tokens = tokens + excluded.tokens, \
                 cost = cost + excluded.cost",
        )
        .bind(client_key_id)
        .bind(format)
        .bind(tokens)
        .bind(cost)
        .execute(db)
        .await?;
    }
    Ok(())
}

/// Aggregated usage grouped by one dimension, restricted to a UTC date range
/// (inclusive, `YYYY-MM-DD`). Only `from`/`to` values are interpolated by the
/// caller; the grouped column comes from this fixed whitelist.
pub async fn summary(
    db: &SqlitePool,
    group_by: &str,
    from: &str,
    to: &str,
) -> Result<Vec<UsageSummaryRow>, sqlx::Error> {
    let expression = match group_by {
        "model" => "model",
        "provider" => "COALESCE(provider, 'unknown')",
        "route" => "COALESCE(route, 'unknown')",
        "client_key" => "COALESCE(CAST(client_key_id AS TEXT), 'unknown')",
        other => return Err(sqlx::Error::ColumnNotFound(other.to_string())),
    };
    let sql = format!(
        "SELECT {expression} AS group_name, COUNT(*) AS requests, \
                SUM(prompt_tokens) AS prompt_tokens, \
                SUM(completion_tokens) AS completion_tokens, \
                SUM(cache_read_tokens) AS cache_read_tokens, \
                SUM(cost) AS cost, \
                MAX(prompt_tokens) AS max_prompt_tokens \
         FROM request_logs \
         WHERE date(created_at) BETWEEN ? AND ? \
         GROUP BY {expression} \
         ORDER BY requests DESC, group_name ASC"
    );
    sqlx::query_as::<_, UsageSummaryRow>(&sql)
        .bind(from)
        .bind(to)
        .fetch_all(db)
        .await
}

/// The most-used models over a UTC date range, most requests first.
pub async fn top_models(
    db: &SqlitePool,
    from: &str,
    to: &str,
    limit: i64,
) -> Result<Vec<UsageSummaryRow>, sqlx::Error> {
    let mut rows = summary(db, "model", from, to).await?;
    rows.retain(|row| !row.group_name.is_empty());
    rows.truncate(limit.max(0) as usize);
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::Row;

    async fn db() -> SqlitePool {
        let pool = SqlitePool::connect("sqlite::memory:").await.unwrap();
        sqlx::migrate!("./migrations").run(&pool).await.unwrap();
        pool
    }

    fn price(input: f64, output: f64, cached: Option<f64>) -> ModelPrice {
        ModelPrice {
            input_per_million: input,
            output_per_million: output,
            cached_input_per_million: cached,
        }
    }

    #[test]
    fn unknown_model_costs_nothing() {
        assert_eq!(estimate_cost(None, 1000, 1000, 0), 0.0);
    }

    #[test]
    fn cost_splits_input_and_output_rates() {
        let p = price(3.0, 15.0, None);
        let cost = estimate_cost(Some(&p), 1_000_000, 1_000_000, 0);
        assert!((cost - 18.0).abs() < 1e-9);
    }

    #[test]
    fn cached_tokens_billed_at_cached_rate() {
        let p = price(3.0, 15.0, Some(0.3));
        let cost = estimate_cost(Some(&p), 1_000_000, 0, 400_000);
        let expected = 0.6 * 3.0 + 0.4 * 0.3;
        assert!((cost - expected).abs() < 1e-9);
    }

    #[test]
    fn cached_tokens_fall_back_to_input_rate_without_cached_price() {
        let p = price(3.0, 15.0, None);
        let cost = estimate_cost(Some(&p), 1_000_000, 0, 400_000);
        assert!((cost - 3.0).abs() < 1e-9);
    }

    #[test]
    fn cache_larger_than_prompt_is_clamped() {
        let p = price(3.0, 15.0, Some(0.3));
        let cost = estimate_cost(Some(&p), 100, 0, 500);
        let expected = 500.0 / 1_000_000.0 * 0.3;
        assert!((cost - expected).abs() < 1e-9);
    }

    #[tokio::test]
    async fn log_request_stores_cost_and_row() {
        let pool = db().await;
        sqlx::query(
            "INSERT INTO model_prices (model, input_per_million, output_per_million) \
             VALUES ('m', 3.0, 15.0)",
        )
        .execute(&pool)
        .await
        .unwrap();

        let entry = LogEntry {
            route: "gpt".into(),
            model: "m".into(),
            provider: Some("prov".into()),
            key_id: Some(1),
            client_key_id: Some(2),
            prompt_tokens: 1_000_000,
            completion_tokens: 500_000,
            cache_read_tokens: 0,
            latency_ms: 42,
            status: 200,
            cache_hit: false,
        };
        let cost = log_request(&pool, &entry).await.unwrap();
        assert!((cost - 10.5).abs() < 1e-9);

        let row = sqlx::query(
            "SELECT route, model, provider, key_id, client_key_id, \
                               prompt_tokens, completion_tokens, cache_read_tokens, cost, \
                               latency_ms, status FROM request_logs",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(row.get::<String, _>("model"), "m");
        assert_eq!(row.get::<f64, _>("cost"), 10.5);
        assert_eq!(row.get::<i64, _>("status"), 200);
        assert_eq!(row.get::<i64, _>("cache_read_tokens"), 0);
    }

    #[tokio::test]
    async fn client_usage_accumulates_per_period() {
        let pool = db().await;
        sqlx::query("INSERT INTO client_keys (id, name, key_hash) VALUES (7, 'app', 'h')")
            .execute(&pool)
            .await
            .unwrap();

        for _ in 0..3 {
            record_client_usage(&pool, 7, 100, 50, 0.25).await.unwrap();
        }

        let rows: Vec<(String, i64, i64, f64)> =
            sqlx::query_as("SELECT period, requests, tokens, cost FROM client_key_usage WHERE key_id = 7 ORDER BY period")
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(rows.len(), 2);
        for (_, requests, tokens, cost) in rows {
            assert_eq!(requests, 3);
            assert_eq!(tokens, 450);
            assert!((cost - 0.75).abs() < 1e-9);
        }
    }

    async fn seed_log(
        pool: &SqlitePool,
        model: &str,
        provider: &str,
        prompt: i64,
        cached: i64,
        completion: i64,
        cost: f64,
    ) {
        sqlx::query(
            "INSERT INTO request_logs (route, model, provider, prompt_tokens, completion_tokens, \
             cache_read_tokens, cost, latency_ms, status, created_at) \
             VALUES ('r', ?, ?, ?, ?, ?, ?, 10, 200, datetime('now'))",
        )
        .bind(model)
        .bind(provider)
        .bind(prompt)
        .bind(completion)
        .bind(cached)
        .bind(cost)
        .execute(pool)
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn summary_groups_by_model_with_totals() {
        let pool = db().await;
        seed_log(&pool, "m1", "p", 100, 40, 10, 0.5).await;
        seed_log(&pool, "m1", "p", 200, 0, 20, 0.25).await;
        seed_log(&pool, "m2", "q", 50, 0, 5, 0.1).await;

        let rows = summary(&pool, "model", "2000-01-01", "2999-01-01")
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].group_name, "m1");
        assert_eq!(rows[0].requests, 2);
        assert_eq!(rows[0].prompt_tokens, 300);
        assert_eq!(rows[0].cache_read_tokens, 40);
        assert_eq!(rows[0].completion_tokens, 30);
        assert!((rows[0].cost - 0.75).abs() < 1e-9);
    }

    #[tokio::test]
    async fn summary_filters_by_date_range() {
        let pool = db().await;
        seed_log(&pool, "m1", "p", 1, 0, 1, 0.0).await;

        assert!(summary(&pool, "model", "2000-01-01", "2000-01-02")
            .await
            .unwrap()
            .is_empty());
        let today: String = sqlx::query_scalar("SELECT date('now')")
            .fetch_one(&pool)
            .await
            .unwrap();
        let rows = summary(&pool, "model", &today, &today).await.unwrap();
        assert_eq!(rows.len(), 1);
    }

    #[tokio::test]
    async fn summary_rejects_unknown_group_by() {
        let pool = db().await;
        assert!(summary(&pool, "nonsense", "2000-01-01", "2999-01-01")
            .await
            .is_err());
    }

    #[tokio::test]
    async fn top_models_orders_and_limits() {
        let pool = db().await;
        for _ in 0..3 {
            seed_log(&pool, "busy", "p", 10, 0, 0, 0.0).await;
        }
        seed_log(&pool, "quiet", "p", 10, 0, 0, 0.0).await;

        let rows = top_models(&pool, "2000-01-01", "2999-01-01", 1)
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].group_name, "busy");
        assert_eq!(rows[0].requests, 3);
    }

    #[tokio::test]
    async fn summary_groups_by_client_key() {
        let pool = db().await;
        sqlx::query(
            "INSERT INTO request_logs (route, model, provider, client_key_id, prompt_tokens, \
             completion_tokens, cache_read_tokens, cost, latency_ms, status) \
             VALUES ('r', 'm', 'p', 9, 10, 0, 0, 0.0, 5, 200)",
        )
        .execute(&pool)
        .await
        .unwrap();

        let rows = summary(&pool, "client_key", "2000-01-01", "2999-01-01")
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].group_name, "9");
    }

    #[tokio::test]
    async fn log_request_with_unknown_model_stores_zero_cost() {
        let pool = db().await;
        let entry = LogEntry {
            route: "r".into(),
            model: "unpriced".into(),
            ..Default::default()
        };
        let cost = log_request(&pool, &entry).await.unwrap();
        assert_eq!(cost, 0.0);
    }
}
