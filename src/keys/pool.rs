use rand::Rng;
use sqlx::{Row, SqlitePool};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::auth::unix_now;

/// A candidate upstream API key as seen by the pool.
#[derive(Debug, Clone, sqlx::FromRow)]
#[allow(dead_code)] // recent_errors feeds backoff decisions in a later phase
pub struct PoolKey {
    pub id: i64,
    pub weight: i64,
    pub recent_errors: i64,
    pub cooldown_until: Option<i64>,
    pub total_requests: i64,
}

/// Cooldown duration (seconds) applied after the Nth consecutive error.
/// Escalating backoff: 1 min, 5 min, 15 min, then 30 min.
pub fn cooldown_seconds(recent_errors: i64) -> i64 {
    match recent_errors {
        0 => 60,
        1 => 300,
        2 => 900,
        _ => 1800,
    }
}

/// In-process upstream key pool. Selection strategies are driven by the
/// provider's `rotation` column; cooldown state is persisted so it survives
/// restarts.
pub struct KeyPool {
    db: SqlitePool,
    round_robin_counters: Mutex<HashMap<i64, u64>>,
}

impl KeyPool {
    pub fn new(db: SqlitePool) -> Self {
        Self {
            db,
            round_robin_counters: Mutex::new(HashMap::new()),
        }
    }

    /// Picks the next usable key for a provider, skipping keys in cooldown.
    /// Returns `None` when every key is cooling down, disabled, or absent.
    pub async fn select(
        &self,
        provider_id: i64,
        rotation: &str,
    ) -> Result<Option<PoolKey>, sqlx::Error> {
        let now = unix_now();
        let mut keys: Vec<PoolKey> = sqlx::query_as(
            "SELECT id, weight, recent_errors, cooldown_until, total_requests \
             FROM api_keys \
             WHERE provider_id = ? AND status IN ('active', 'cooldown')",
        )
        .bind(provider_id)
        .fetch_all(&self.db)
        .await?;

        keys.retain(|key| key.cooldown_until.is_none_or(|until| until <= now));
        if keys.is_empty() {
            return Ok(None);
        }

        let chosen = match rotation {
            "weighted" => pick_weighted(&keys),
            "least_used" => keys
                .iter()
                .min_by_key(|key| (key.total_requests, key.id))
                .expect("keys is non-empty")
                .clone(),
            _ => self.pick_round_robin(provider_id, &keys),
        };
        Ok(Some(chosen))
    }

    /// Reports a successful call: resets error state and bumps usage.
    pub async fn report_success(&self, key_id: i64) -> Result<(), sqlx::Error> {
        sqlx::query(
            "UPDATE api_keys \
             SET status = 'active', recent_errors = 0, cooldown_until = NULL, \
                 total_requests = total_requests + 1 \
             WHERE id = ?",
        )
        .bind(key_id)
        .execute(&self.db)
        .await?;
        Ok(())
    }

    /// Reports a failed call: applies escalating cooldown backoff.
    pub async fn report_failure(&self, key_id: i64) -> Result<(), sqlx::Error> {
        let row = sqlx::query("SELECT recent_errors FROM api_keys WHERE id = ?")
            .bind(key_id)
            .fetch_one(&self.db)
            .await?;
        let recent_errors: i64 = row.get("recent_errors");

        let until = unix_now() + cooldown_seconds(recent_errors);
        sqlx::query(
            "UPDATE api_keys \
             SET recent_errors = recent_errors + 1, cooldown_until = ?, \
                 status = 'cooldown', total_errors = total_errors + 1 \
             WHERE id = ?",
        )
        .bind(until)
        .bind(key_id)
        .execute(&self.db)
        .await?;
        Ok(())
    }

    fn pick_round_robin(&self, provider_id: i64, keys: &[PoolKey]) -> PoolKey {
        let mut counters = self
            .round_robin_counters
            .lock()
            .expect("round-robin counters mutex poisoned");
        let counter = counters.entry(provider_id).or_insert(0);
        let index = (*counter as usize) % keys.len();
        *counter = counter.wrapping_add(1);
        keys[index].clone()
    }
}

fn pick_weighted(keys: &[PoolKey]) -> PoolKey {
    let total: i64 = keys.iter().map(|key| key.weight.max(1)).sum();
    let mut pick = rand::thread_rng().gen_range(0..total.max(1));
    for key in keys {
        pick -= key.weight.max(1);
        if pick < 0 {
            return key.clone();
        }
    }
    keys.last().expect("keys is non-empty").clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: i64, weight: i64, total_requests: i64, cooldown_until: Option<i64>) -> PoolKey {
        PoolKey {
            id,
            weight,
            recent_errors: 0,
            cooldown_until,
            total_requests,
        }
    }

    #[test]
    fn backoff_escalates_and_caps() {
        assert_eq!(cooldown_seconds(0), 60);
        assert_eq!(cooldown_seconds(1), 300);
        assert_eq!(cooldown_seconds(2), 900);
        assert_eq!(cooldown_seconds(3), 1800);
        assert_eq!(cooldown_seconds(10), 1800);
    }

    #[test]
    fn weighted_single_key_always_wins() {
        let keys = vec![key(1, 1, 0, None)];
        for _ in 0..20 {
            assert_eq!(pick_weighted(&keys).id, 1);
        }
    }

    #[test]
    fn least_used_picks_minimum_and_breaks_ties_by_id() {
        let keys = [key(2, 1, 5, None), key(1, 1, 5, None), key(3, 1, 2, None)];
        let chosen = keys
            .iter()
            .min_by_key(|key| (key.total_requests, key.id))
            .unwrap();
        assert_eq!(chosen.id, 3);
    }

    #[test]
    fn cooldown_filter_is_tested_via_select() {
        // Covered by the sqlx-backed tests below (future cooldown, expired cooldown).
    }

    async fn test_pool() -> KeyPool {
        let db = SqlitePool::connect("sqlite::memory:").await.unwrap();
        sqlx::migrate!("./migrations").run(&db).await.unwrap();
        KeyPool::new(db)
    }

    async fn seed_provider(pool: &KeyPool, rotation: &str, keys: &[(&str, i64)]) -> i64 {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let result = sqlx::query(
            "INSERT INTO providers (name, adapter_type, base_url, rotation) \
             VALUES (?, 'openai_compat', 'https://example.test/v1', ?)",
        )
        .bind(format!("prov-{rotation}-{unique}"))
        .bind(rotation)
        .execute(&pool.db)
        .await
        .unwrap();
        let provider_id = result.last_insert_rowid();
        for (label, weight) in keys {
            let _ = label;
            let encrypted = crate::crypto::encrypt(&[0u8; 32], b"sk-test").unwrap();
            sqlx::query(
                "INSERT INTO api_keys (provider_id, encrypted_key, weight) VALUES (?, ?, ?)",
            )
            .bind(provider_id)
            .bind(&encrypted)
            .bind(weight)
            .execute(&pool.db)
            .await
            .unwrap();
        }
        provider_id
    }

    #[tokio::test]
    async fn round_robin_cycles_through_keys() {
        let pool = test_pool().await;
        let provider_id = seed_provider(&pool, "round_robin", &[("a", 1), ("b", 1)]).await;

        let first = pool
            .select(provider_id, "round_robin")
            .await
            .unwrap()
            .unwrap();
        let second = pool
            .select(provider_id, "round_robin")
            .await
            .unwrap()
            .unwrap();
        let third = pool
            .select(provider_id, "round_robin")
            .await
            .unwrap()
            .unwrap();
        assert_ne!(first.id, second.id);
        assert_eq!(first.id, third.id);
    }

    #[tokio::test]
    async fn keys_in_cooldown_are_skipped() {
        let pool = test_pool().await;
        let provider_id = seed_provider(&pool, "round_robin", &[("a", 1), ("b", 1)]).await;

        // Put key with the lowest id into a future cooldown.
        sqlx::query("UPDATE api_keys SET status = 'cooldown', cooldown_until = ? WHERE id = (SELECT MIN(id) FROM api_keys WHERE provider_id = ?)")
            .bind(unix_now() + 3600)
            .bind(provider_id)
            .execute(&pool.db)
            .await
            .unwrap();

        for _ in 0..3 {
            let chosen = pool
                .select(provider_id, "round_robin")
                .await
                .unwrap()
                .unwrap();
            assert_ne!(chosen.id, 1);
        }
    }

    #[tokio::test]
    async fn expired_cooldown_becomes_eligible_again() {
        let pool = test_pool().await;
        let provider_id = seed_provider(&pool, "round_robin", &[("a", 1)]).await;

        sqlx::query(
            "UPDATE api_keys SET status = 'cooldown', cooldown_until = ? WHERE provider_id = ?",
        )
        .bind(unix_now() - 1)
        .bind(provider_id)
        .execute(&pool.db)
        .await
        .unwrap();

        assert!(pool
            .select(provider_id, "round_robin")
            .await
            .unwrap()
            .is_some());
    }

    #[tokio::test]
    async fn all_cooling_down_returns_none() {
        let pool = test_pool().await;
        let provider_id = seed_provider(&pool, "round_robin", &[("a", 1)]).await;

        sqlx::query(
            "UPDATE api_keys SET status = 'cooldown', cooldown_until = ? WHERE provider_id = ?",
        )
        .bind(unix_now() + 3600)
        .bind(provider_id)
        .execute(&pool.db)
        .await
        .unwrap();

        assert!(pool
            .select(provider_id, "round_robin")
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn failure_applies_backoff_and_success_resets() {
        let pool = test_pool().await;
        let provider_id = seed_provider(&pool, "round_robin", &[("a", 1)]).await;
        let key_id: i64 = sqlx::query_scalar("SELECT MIN(id) FROM api_keys WHERE provider_id = ?")
            .bind(provider_id)
            .fetch_one(&pool.db)
            .await
            .unwrap();

        pool.report_failure(key_id).await.unwrap();
        let status: String = sqlx::query_scalar("SELECT status FROM api_keys WHERE id = ?")
            .bind(key_id)
            .fetch_one(&pool.db)
            .await
            .unwrap();
        let cooldown_until: Option<i64> =
            sqlx::query_scalar("SELECT cooldown_until FROM api_keys WHERE id = ?")
                .bind(key_id)
                .fetch_one(&pool.db)
                .await
                .unwrap();
        assert_eq!(status, "cooldown");
        assert!(cooldown_until.unwrap() > unix_now());

        pool.report_success(key_id).await.unwrap();
        let (status, recent): (String, i64) =
            sqlx::query_as("SELECT status, recent_errors FROM api_keys WHERE id = ?")
                .bind(key_id)
                .fetch_one(&pool.db)
                .await
                .unwrap();
        assert_eq!(status, "active");
        assert_eq!(recent, 0);
    }

    #[tokio::test]
    async fn least_used_prefers_untouched_key() {
        let pool = test_pool().await;
        let provider_id = seed_provider(&pool, "least_used", &[("a", 1), ("b", 1)]).await;
        let min_id: i64 = sqlx::query_scalar("SELECT MIN(id) FROM api_keys WHERE provider_id = ?")
            .bind(provider_id)
            .fetch_one(&pool.db)
            .await
            .unwrap();
        sqlx::query("UPDATE api_keys SET total_requests = 10 WHERE id = ?")
            .bind(min_id)
            .execute(&pool.db)
            .await
            .unwrap();

        let chosen = pool
            .select(provider_id, "least_used")
            .await
            .unwrap()
            .unwrap();
        assert_ne!(chosen.id, min_id);
    }
}
