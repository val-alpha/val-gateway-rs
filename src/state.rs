use std::sync::Arc;
use std::time::Duration;

use sqlx::SqlitePool;

use crate::config::Config;
use crate::keys::pool::KeyPool;

/// Shared application state handed to every handler.
pub struct AppState {
    pub db: SqlitePool,
    pub config: Config,
    pub http: reqwest::Client,
    pub pool: KeyPool,
}

impl AppState {
    pub fn new(db: SqlitePool, config: Config) -> anyhow::Result<Arc<Self>> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(config.connect_timeout_secs))
            .timeout(Duration::from_secs(config.read_timeout_secs))
            .build()?;
        let pool = KeyPool::new(db.clone());
        Ok(Arc::new(Self {
            db,
            config,
            http,
            pool,
        }))
    }
}
