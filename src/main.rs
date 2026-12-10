mod api;
mod auth;
mod config;
mod crypto;
mod db;
mod error;
mod keys;
mod providers;
mod router;
mod state;

use axum::routing::{get, post};
use axum::Router;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let config = config::Config::load()?;
    let addr = format!("{}:{}", config.host, config.port);
    let pool = db::init(&config.database_url).await?;
    let state = state::AppState::new(pool, config)?;

    let app = Router::new()
        .route("/healthz", get(api::health))
        .route("/v1/chat/completions", post(api::v1::chat_completions))
        .route("/v1/messages", post(api::v1::messages))
        .route("/v1/models", get(api::v1::list_models))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("val-gateway-rs listening on http://{addr}");

    axum::serve(listener, app).await?;
    Ok(())
}
