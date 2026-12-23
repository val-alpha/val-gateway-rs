mod api;
mod auth;
mod cache;
mod clawd;
mod config;
mod crypto;
mod db;
mod error;
mod jev;
mod keys;
mod limits;
mod providers;
mod router;
mod state;
mod time;
mod usage;

use axum::routing::{delete, get, patch, post};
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

    // `clawd --install|--uninstall`: manage the preconfigured Claude Code
    // launcher, then exit without starting the server.
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("clawd") {
        match clawd::parse_action(&args[1..]) {
            Some(clawd::Action::Install) => {
                clawd::install(&state.db, &state.config.host, state.config.port).await?;
            }
            Some(clawd::Action::Uninstall) => clawd::uninstall()?,
            Some(clawd::Action::Update) => {
                clawd::update(&state.db, &state.config.host, state.config.port).await?;
            }
            None => {
                anyhow::bail!("usage: val-gateway-rs clawd --install|--uninstall|--update");
            }
        }
        return Ok(());
    }

    let app = Router::new()
        .route("/healthz", get(api::health))
        .route("/v1/chat/completions", post(api::v1::chat_completions))
        .route("/v1/messages", post(api::v1::messages))
        .route("/v1/models", get(api::v1::list_models))
        .route(
            "/admin/providers",
            get(api::admin::list_providers).post(api::admin::create_provider),
        )
        .route(
            "/admin/providers/{id}",
            patch(api::admin::update_provider).delete(api::admin::delete_provider),
        )
        .route(
            "/admin/providers/{id}/keys",
            get(api::admin::list_keys).post(api::admin::create_key),
        )
        .route(
            "/admin/keys/{id}",
            patch(api::admin::update_key).delete(api::admin::delete_key),
        )
        .route(
            "/admin/routes",
            get(api::admin::list_routes).post(api::admin::create_route),
        )
        .route(
            "/admin/routes/{id}",
            patch(api::admin::update_route).delete(api::admin::delete_route),
        )
        .route(
            "/admin/routes/{id}/targets",
            get(api::admin::list_targets).post(api::admin::create_target),
        )
        .route(
            "/admin/targets/{id}",
            patch(api::admin::update_target).delete(api::admin::delete_target),
        )
        .route(
            "/admin/client-keys",
            get(api::admin::list_client_keys).post(api::admin::create_client_key),
        )
        .route(
            "/admin/client-keys/{id}",
            patch(api::admin::update_client_key).delete(api::admin::delete_client_key),
        )
        .route("/admin/usage/summary", get(api::admin::usage_summary))
        .route("/admin/usage/top-models", get(api::admin::usage_top_models))
        .route("/admin/usage/logs", get(api::admin::usage_logs))
        .route(
            "/admin/model-prices",
            get(api::admin::list_model_prices).post(api::admin::set_model_price),
        )
        .route("/admin/cache", delete(api::admin::purge_cache))
        .route("/admin/ui", get(api::web::dashboard))
        .route(
            "/admin/ui/login",
            get(api::web::login_form).post(api::web::login),
        )
        .route("/admin/ui/logout", post(api::web::logout))
        .route(
            "/admin/ui/providers/create",
            post(api::web::create_provider),
        )
        .route(
            "/admin/ui/providers/{id}/toggle",
            post(api::web::toggle_provider),
        )
        .route(
            "/admin/ui/providers/{id}/delete",
            post(api::web::delete_provider),
        )
        .route(
            "/admin/ui/providers/{id}/edit",
            post(api::web::edit_provider),
        )
        .route("/admin/ui/keys/create", post(api::web::create_key))
        .route("/admin/ui/keys/{id}/edit", post(api::web::edit_key))
        .route("/admin/ui/keys/{id}/delete", post(api::web::delete_key))
        .route("/admin/ui/routes/create", post(api::web::create_route))
        .route("/admin/ui/routes/{id}/toggle", post(api::web::toggle_route))
        .route("/admin/ui/routes/{id}/edit", post(api::web::edit_route))
        .route("/admin/ui/routes/{id}/delete", post(api::web::delete_route))
        .route("/admin/ui/targets/create", post(api::web::create_target))
        .route("/admin/ui/targets/{id}/edit", post(api::web::edit_target))
        .route(
            "/admin/ui/targets/{id}/delete",
            post(api::web::delete_target),
        )
        .route(
            "/admin/ui/client-keys/create",
            post(api::web::create_client_key),
        )
        .route(
            "/admin/ui/client-keys/{id}/toggle",
            post(api::web::toggle_client_key),
        )
        .route(
            "/admin/ui/client-keys/{id}/edit",
            post(api::web::edit_client_key),
        )
        .route(
            "/admin/ui/client-keys/{id}/delete",
            post(api::web::delete_client_key),
        )
        .route("/admin/ui/prices/set", post(api::web::set_price))
        .route("/admin/ui/cache/purge", post(api::web::purge_cache))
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
