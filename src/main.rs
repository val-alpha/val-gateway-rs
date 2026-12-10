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
mod usage;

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

    // Graceful shutdown (D14b): stop accepting connections, then let
    // in-flight requests finish so their usage logs are written before exit.
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to listen for Ctrl-C");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received; draining in-flight requests");
}
