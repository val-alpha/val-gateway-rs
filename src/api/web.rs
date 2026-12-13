use std::collections::HashMap;
use std::sync::Arc;

use askama::Template;
use axum::extract::{Form, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::Json;
use serde_json::{json, Value};
use sqlx::Row;

use crate::api::admin;
use crate::error::ApiError;
use crate::state::AppState;
use crate::usage;

const COOKIE_NAME: &str = "gw_admin";

/// Renders an Askama template to an HTML response.
fn render<T: Template>(template: T) -> Response {
    match template.render() {
        Ok(body) => Html(body).into_response(),
        Err(error) => error_page(&format!("template error: {error}")),
    }
}

fn db_error(e: sqlx::Error) -> ApiError {
    ApiError::internal(format!("database error: {e}"))
}

fn admin_headers(state: &AppState) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(&format!("Bearer {}", state.config.admin_token)) {
        headers.insert(header::AUTHORIZATION, value);
    }
    headers
}

/// Admin UI sessions use an HttpOnly cookie holding the admin token; the
/// gateway is a localhost tool, so this keeps browser forms simple.
fn cookie_token(headers: &HeaderMap) -> Option<String> {
    let cookies = headers.get(header::COOKIE)?.to_str().ok()?;
    for pair in cookies.split(';') {
        let pair = pair.trim();
        if let Some(value) = pair.strip_prefix(COOKIE_NAME)?.strip_prefix('=') {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn is_admin(state: &AppState, headers: &HeaderMap) -> bool {
    cookie_token(headers)
        .map(|token| token == state.config.admin_token)
        .unwrap_or(false)
}

fn login_redirect() -> Response {
    Redirect::to("/admin/ui/login").into_response()
}

fn dashboard_redirect() -> Response {
    Redirect::to("/admin/ui").into_response()
}

fn with_session_cookie(mut response: Response, token: &str, max_age: i64) -> Response {
    if let Ok(value) = HeaderValue::from_str(&format!(
        "{COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={max_age}"
    )) {
        response.headers_mut().append(header::SET_COOKIE, value);
    }
    response
}

fn error_page(message: &str) -> Response {
    (
        axum::http::StatusCode::BAD_REQUEST,
        render(ErrorTemplate {
            message: message.to_string(),
        }),
    )
        .into_response()
}

/// Maps an admin API error onto the error page for form submissions.
fn or_error_page<T>(result: Result<T, ApiError>) -> Result<T, Response> {
    result.map_err(|error| error_page(&error.to_string()))
}

/// Builds a JSON body from form fields. Values listed as numeric become JSON
/// numbers; everything else stays a trimmed string. Empty fields are omitted.
fn form_body(
    form: &HashMap<String, String>,
    text: &[&str],
    numeric: &[&str],
) -> Result<Value, ApiError> {
    let mut body = json!({});
    for field in text {
        if let Some(raw) = form.get(*field) {
            let raw = raw.trim();
            if !raw.is_empty() {
                body[*field] = json!(raw);
            }
        }
    }
    for field in numeric {
        if let Some(raw) = form.get(*field) {
            let raw = raw.trim();
            if !raw.is_empty() {
                if let Ok(value) = raw.parse::<i64>() {
                    body[*field] = json!(value);
                } else if let Ok(value) = raw.parse::<f64>() {
                    body[*field] = json!(value);
                } else {
                    return Err(ApiError::bad_request(format!("{field} must be a number")));
                }
            }
        }
    }
    Ok(body)
}

// ------------------------------------------------------------- templates

#[derive(Template)]
#[template(path = "login.html")]
struct LoginTemplate {}

#[derive(Template)]
#[template(path = "error.html")]
struct ErrorTemplate {
    message: String,
}

#[derive(Template)]
#[template(path = "key_created.html")]
struct KeyCreatedTemplate {
    name: String,
    key: String,
}

struct UsageRow {
    model: String,
    requests: i64,
    prompt_tokens: i64,
    completion_tokens: i64,
    cache_read_tokens: i64,
    cache_hit_rate: String,
    cost: String,
    /// Human-readable context headroom note, empty when the model has no
    /// configured context length.
    context_note: String,
    /// "warn" at 80% of the context limit, "danger" at 100%, otherwise empty.
    context_level: String,
}

struct Totals {
    requests: i64,
    prompt_tokens: i64,
    completion_tokens: i64,
    cache_read_tokens: i64,
    cache_hit_rate: String,
    cost: String,
}

struct ProviderRow {
    id: i64,
    name: String,
    adapter_type: String,
    base_url: String,
    rotation: String,
    enabled: bool,
    key_count: i64,
    key_active: i64,
    key_cooldown: i64,
}

struct KeyRow {
    id: i64,
    provider_name: String,
    weight: i64,
    status: String,
    cooling_down: bool,
    total_requests: i64,
    total_errors: i64,
}

struct TargetRow {
    id: i64,
    provider_id: i64,
    provider_name: String,
    upstream_model: String,
    priority: i64,
    weight: i64,
    /// "1M" / "262144", empty when unset.
    context_label: String,
    /// Raw digits for form prefill, empty when unset.
    context_input: String,
    supports_vision: bool,
}

struct RouteRow {
    id: i64,
    name: String,
    system_prompt_mode: String,
    system_prompt: String,
    enabled: bool,
    context_label: String,
    context_input: String,
    cache_label: String,
    cache_input: String,
    targets: Vec<TargetRow>,
}

struct ClientKeyRow {
    id: i64,
    name: String,
    enabled: bool,
    rpm: String,
    rpd: String,
    monthly_quota: String,
    token_quota: String,
    budget: String,
    allowed_routes: String,
    month_requests: i64,
    month_tokens: i64,
    month_cost: String,
}

struct PriceRow {
    model: String,
    input_per_million: String,
    output_per_million: String,
    cached_per_million: String,
    cached_input_per_million: String,
}

struct OptionRow {
    id: i64,
    label: String,
}

/// One day of the request trend (last 14 days), for the SVG bar chart and
/// its accessible data table.
struct TrendPoint {
    day: String,
    day_short: String,
    requests: i64,
    total_tokens: i64,
    cost: String,
    bar_height: u32,
}

/// One row of the recent request log viewer.
struct LogRow {
    created_at: String,
    route: String,
    provider: String,
    model: String,
    status: i64,
    status_class: String,
    prompt_tokens: i64,
    completion_tokens: i64,
    cache_read_tokens: i64,
    cost: String,
    latency_ms: i64,
    cache_hit: bool,
}

#[derive(Template)]
#[template(path = "admin.html")]
struct AdminTemplate {
    today: String,
    usage: Vec<UsageRow>,
    totals: Totals,
    history_from: String,
    history_to: String,
    history_group_by: String,
    history_usage: Vec<UsageRow>,
    history_totals: Totals,
    trend: Vec<TrendPoint>,
    logs: Vec<LogRow>,
    providers: Vec<ProviderRow>,
    keys: Vec<KeyRow>,
    routes: Vec<RouteRow>,
    client_keys: Vec<ClientKeyRow>,
    prices: Vec<PriceRow>,
    provider_options: Vec<OptionRow>,
    route_options: Vec<OptionRow>,
    cache_entries: i64,
}

fn optional_i64_label(value: Option<i64>) -> String {
    value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string())
}

fn optional_f64_label(value: Option<f64>) -> String {
    value
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "-".to_string())
}

/// Compact token-count label: 1048576 stays exact, 256000 becomes "256K".
fn format_tokens(tokens: i64) -> String {
    if tokens >= 1_000_000 && tokens % 1_000_000 == 0 {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1_000 && tokens % 1_000 == 0 {
        format!("{}K", tokens / 1_000)
    } else {
        tokens.to_string()
    }
}

/// Effective context limit per upstream model: the route alias override when
/// set, otherwise the smallest configured target limit on any route serving
/// the model.
async fn context_limits(db: &sqlx::SqlitePool) -> Result<HashMap<String, i64>, sqlx::Error> {
    let rows = sqlx::query(
        "SELECT t.upstream_model AS model, MIN(COALESCE(r.context_length, t.context_length)) AS eff \
         FROM route_targets t JOIN routes r ON r.id = t.route_id \
         WHERE COALESCE(r.context_length, t.context_length) IS NOT NULL \
         GROUP BY t.upstream_model",
    )
    .fetch_all(db)
    .await?;
    Ok(rows
        .into_iter()
        .map(|row| (row.get::<String, _>("model"), row.get::<i64, _>("eff")))
        .collect())
}

/// Builds usage rows and totals for one period, including the per-model
/// context headroom notes (empty for groups that are not a model name).
async fn usage_section(
    db: &sqlx::SqlitePool,
    group_by: &str,
    from: &str,
    to: &str,
    limits: &HashMap<String, i64>,
) -> Result<(Vec<UsageRow>, Totals), ApiError> {
    let summary = usage::summary(db, group_by, from, to)
        .await
        .map_err(db_error)?;
    let mut usage_rows = Vec::new();
    let mut totals = Totals {
        requests: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        cache_read_tokens: 0,
        cache_hit_rate: "0.0%".to_string(),
        cost: "0.0000".to_string(),
    };
    for row in &summary {
        let rate = if row.prompt_tokens > 0 {
            row.cache_read_tokens as f64 / row.prompt_tokens as f64 * 100.0
        } else {
            0.0
        };
        let (context_note, context_level) = match limits.get(&row.group_name) {
            Some(&limit) if row.max_prompt_tokens > 0 => {
                let pct = row.max_prompt_tokens as f64 / limit as f64 * 100.0;
                let level = if pct >= 100.0 {
                    "danger"
                } else if pct >= 80.0 {
                    "warn"
                } else {
                    ""
                };
                if level.is_empty() {
                    (String::new(), String::new())
                } else {
                    (
                        format!("peak {:.0}% of {} ctx", pct, format_tokens(limit)),
                        level.to_string(),
                    )
                }
            }
            _ => (String::new(), String::new()),
        };
        usage_rows.push(UsageRow {
            model: row.group_name.clone(),
            requests: row.requests,
            prompt_tokens: row.prompt_tokens,
            completion_tokens: row.completion_tokens,
            cache_read_tokens: row.cache_read_tokens,
            cache_hit_rate: format!("{rate:.1}%"),
            cost: format!("{:.4}", row.cost),
            context_note,
            context_level,
        });
        totals.requests += row.requests;
        totals.prompt_tokens += row.prompt_tokens;
        totals.completion_tokens += row.completion_tokens;
        totals.cache_read_tokens += row.cache_read_tokens;
        totals.cost = format!(
            "{:.4}",
            totals.cost.parse::<f64>().unwrap_or(0.0) + row.cost
        );
    }
    if totals.prompt_tokens > 0 {
        totals.cache_hit_rate = format!(
            "{:.1}%",
            totals.cache_read_tokens as f64 / totals.prompt_tokens as f64 * 100.0
        );
    }
    Ok((usage_rows, totals))
}

/// Validates a date filter value through SQLite's date() (NULL when invalid),
/// falling back to the default. Keeps arbitrary query strings out of SQL.
async fn sanitize_date(db: &sqlx::SqlitePool, raw: Option<&String>, fallback: &str) -> String {
    let value = match raw {
        Some(value) => value.trim(),
        None => return fallback.to_string(),
    };
    if value.is_empty() {
        return fallback.to_string();
    }
    let parsed: Option<Option<String>> = sqlx::query_scalar("SELECT CAST(date(?) AS TEXT)")
        .bind(value)
        .fetch_optional(db)
        .await
        .ok()
        .and_then(|row| row.into_iter().next());
    match parsed {
        Some(Some(date)) if !date.is_empty() => date,
        _ => fallback.to_string(),
    }
}

/// The group_by dimension for the history table; unknown values fall back.
fn sanitize_group_by(raw: Option<&String>) -> String {
    match raw.map(|value| value.trim()) {
        Some("provider") => "provider".to_string(),
        Some("route") => "route".to_string(),
        Some("client_key") => "client_key".to_string(),
        _ => "model".to_string(),
    }
}

async fn build_dashboard(
    state: &AppState,
    raw_from: Option<&String>,
    raw_to: Option<&String>,
    raw_group_by: Option<&String>,
) -> Result<AdminTemplate, ApiError> {
    let today: String = sqlx::query_scalar("SELECT date('now')")
        .fetch_one(&state.db)
        .await
        .map_err(db_error)?;
    let history_to = sanitize_date(&state.db, raw_to, &today).await;
    let default_from: String = sqlx::query_scalar("SELECT date('now', '-6 days')")
        .fetch_one(&state.db)
        .await
        .map_err(db_error)?;
    let history_from = sanitize_date(&state.db, raw_from, &default_from).await;
    let history_group_by = sanitize_group_by(raw_group_by);

    let limits = context_limits(&state.db).await.map_err(db_error)?;
    let (usage_rows, totals) = usage_section(&state.db, "model", &today, &today, &limits).await?;
    let (history_usage, history_totals) = usage_section(
        &state.db,
        &history_group_by,
        &history_from,
        &history_to,
        &limits,
    )
    .await?;

    let trend_rows = sqlx::query(
        "SELECT date(created_at) AS day, COUNT(*) AS requests, \
                COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens, \
                COALESCE(SUM(cost), 0.0) AS cost \
         FROM request_logs \
         WHERE date(created_at) >= date('now', '-13 days') \
         GROUP BY day ORDER BY day",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let max_requests = trend_rows
        .iter()
        .map(|row| row.get::<i64, _>("requests"))
        .max()
        .unwrap_or(0)
        .max(1);
    let trend = trend_rows
        .iter()
        .map(|row| {
            let day = row.get::<String, _>("day");
            let requests = row.get::<i64, _>("requests");
            let height = (requests as f64 / max_requests as f64 * 96.0).round() as u32;
            TrendPoint {
                day_short: day.get(5..).unwrap_or(&day).to_string(),
                day,
                requests,
                total_tokens: row.get("total_tokens"),
                cost: format!("{:.4}", row.get::<f64, _>("cost")),
                bar_height: height.max(if requests > 0 { 4 } else { 0 }),
            }
        })
        .collect();

    let log_rows = sqlx::query(
        "SELECT route, model, provider, client_key_id, prompt_tokens, \
                completion_tokens, cache_read_tokens, cost, latency_ms, status, cache_hit, created_at \
         FROM request_logs ORDER BY id DESC LIMIT 50",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let logs = log_rows
        .iter()
        .map(|row| {
            let status = row.get::<i64, _>("status");
            let status_class = if status < 400 {
                "ok"
            } else if status < 500 {
                "warn"
            } else {
                "danger"
            };
            LogRow {
                created_at: row
                    .get::<String, _>("created_at")
                    .get(..19)
                    .unwrap_or("")
                    .to_string(),
                route: row.get("route"),
                provider: row
                    .get::<Option<String>, _>("provider")
                    .unwrap_or_else(|| "-".to_string()),
                model: row.get("model"),
                status,
                status_class: status_class.to_string(),
                prompt_tokens: row.get("prompt_tokens"),
                completion_tokens: row.get("completion_tokens"),
                cache_read_tokens: row.get("cache_read_tokens"),
                cost: format!("{:.4}", row.get::<f64, _>("cost")),
                latency_ms: row.get("latency_ms"),
                cache_hit: row.get::<i64, _>("cache_hit") == 1,
            }
        })
        .collect();

    let provider_rows = sqlx::query(
        "SELECT p.id, p.name, p.adapter_type, p.base_url, p.rotation, p.enabled, \
                (SELECT COUNT(*) FROM api_keys k WHERE k.provider_id = p.id) AS key_count, \
                (SELECT COUNT(*) FROM api_keys k WHERE k.provider_id = p.id AND k.status = 'active') AS key_active, \
                (SELECT COUNT(*) FROM api_keys k WHERE k.provider_id = p.id AND k.status = 'cooldown') AS key_cooldown \
         FROM providers p ORDER BY p.id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let mut providers = Vec::new();
    let mut provider_options = Vec::new();
    for row in &provider_rows {
        let id: i64 = row.get("id");
        let name: String = row.get("name");
        providers.push(ProviderRow {
            id,
            name: name.clone(),
            adapter_type: row.get("adapter_type"),
            base_url: row.get("base_url"),
            rotation: row.get("rotation"),
            enabled: row.get::<i64, _>("enabled") == 1,
            key_count: row.get("key_count"),
            key_active: row.get("key_active"),
            key_cooldown: row.get("key_cooldown"),
        });
        provider_options.push(OptionRow { id, label: name });
    }

    let key_rows = sqlx::query(
        "SELECT k.id, p.name AS provider_name, k.weight, k.status, k.cooldown_until, \
                k.total_requests, k.total_errors \
         FROM api_keys k JOIN providers p ON p.id = k.provider_id ORDER BY p.name, k.id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let keys = key_rows
        .iter()
        .map(|row| {
            let status: String = row.get("status");
            KeyRow {
                id: row.get("id"),
                provider_name: row.get("provider_name"),
                weight: row.get("weight"),
                cooling_down: status == "cooldown",
                status,
                total_requests: row.get("total_requests"),
                total_errors: row.get("total_errors"),
            }
        })
        .collect();

    let route_rows = sqlx::query(
        "SELECT id, name, system_prompt, system_prompt_mode, enabled, context_length, cache_ttl_seconds FROM routes ORDER BY id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let target_rows = sqlx::query(
        "SELECT t.id, t.route_id, t.provider_id, p.name AS provider_name, t.upstream_model, t.priority, t.weight, t.context_length, t.supports_vision \
         FROM route_targets t JOIN providers p ON p.id = t.provider_id \
         ORDER BY t.route_id, t.priority, t.id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let mut routes = Vec::new();
    let mut route_options = Vec::new();
    for row in &route_rows {
        let id: i64 = row.get("id");
        let name: String = row.get("name");
        let targets = target_rows
            .iter()
            .filter(|t| t.get::<i64, _>("route_id") == id)
            .map(|t| {
                let ctx: Option<i64> = t.get("context_length");
                TargetRow {
                    id: t.get("id"),
                    provider_id: t.get("provider_id"),
                    provider_name: t.get("provider_name"),
                    upstream_model: t.get("upstream_model"),
                    priority: t.get("priority"),
                    weight: t.get("weight"),
                    context_label: ctx.map(format_tokens).unwrap_or_default(),
                    context_input: ctx.map(|v| v.to_string()).unwrap_or_default(),
                    supports_vision: t.get::<bool, _>("supports_vision"),
                }
            })
            .collect();
        let route_ctx: Option<i64> = row.get("context_length");
        let route_cache: Option<i64> = row.get("cache_ttl_seconds");
        routes.push(RouteRow {
            id,
            name: name.clone(),
            system_prompt_mode: row.get("system_prompt_mode"),
            system_prompt: row.get("system_prompt"),
            enabled: row.get::<i64, _>("enabled") == 1,
            context_label: route_ctx.map(format_tokens).unwrap_or_default(),
            context_input: route_ctx.map(|v| v.to_string()).unwrap_or_default(),
            cache_label: route_cache.map(|v| format!("{v}s")).unwrap_or_default(),
            cache_input: route_cache.map(|v| v.to_string()).unwrap_or_default(),
            targets,
        });
        route_options.push(OptionRow { id, label: name });
    }

    let client_key_rows = sqlx::query(
        "SELECT c.id, c.name, c.enabled, c.rpm, c.rpd, c.monthly_quota, c.token_quota, c.budget, \
                c.allowed_routes, COALESCE(u.requests, 0) AS month_requests, \
                COALESCE(u.tokens, 0) AS month_tokens, COALESCE(u.cost, 0.0) AS month_cost \
         FROM client_keys c \
         LEFT JOIN client_key_usage u ON u.key_id = c.id AND u.period = strftime('%Y-%m', 'now') \
         ORDER BY c.id",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let client_keys = client_key_rows
        .iter()
        .map(|row| {
            let rpm: Option<i64> = row.get("rpm");
            let rpd: Option<i64> = row.get("rpd");
            let monthly_quota: Option<i64> = row.get("monthly_quota");
            let token_quota: Option<i64> = row.get("token_quota");
            let budget: Option<f64> = row.get("budget");
            ClientKeyRow {
                id: row.get("id"),
                name: row.get("name"),
                enabled: row.get::<i64, _>("enabled") == 1,
                rpm: optional_i64_label(rpm),
                rpd: optional_i64_label(rpd),
                monthly_quota: optional_i64_label(monthly_quota),
                token_quota: optional_i64_label(token_quota),
                budget: optional_f64_label(budget),
                allowed_routes: row
                    .get::<Option<String>, _>("allowed_routes")
                    .unwrap_or_else(|| "all".to_string()),
                month_requests: row.get("month_requests"),
                month_tokens: row.get("month_tokens"),
                month_cost: format!("{:.4}", row.get::<f64, _>("month_cost")),
            }
        })
        .collect();

    let price_rows = sqlx::query(
        "SELECT model, input_per_million, output_per_million, cached_input_per_million \
         FROM model_prices ORDER BY model",
    )
    .fetch_all(&state.db)
    .await
    .map_err(db_error)?;
    let prices = price_rows
        .iter()
        .map(|row| {
            let cached: Option<f64> = row.get("cached_input_per_million");
            PriceRow {
                model: row.get("model"),
                input_per_million: format!("{:.4}", row.get::<f64, _>("input_per_million")),
                output_per_million: format!("{:.4}", row.get::<f64, _>("output_per_million")),
                cached_per_million: optional_f64_label(cached),
                cached_input_per_million: cached.map(|v| v.to_string()).unwrap_or_default(),
            }
        })
        .collect();

    let cache_entries = crate::cache::entry_count(&state.db).await.unwrap_or(0);

    Ok(AdminTemplate {
        today,
        usage: usage_rows,
        totals,
        history_from,
        history_to,
        history_group_by,
        history_usage,
        history_totals,
        trend,
        logs,
        providers,
        keys,
        routes,
        client_keys,
        prices,
        provider_options,
        route_options,
        cache_entries,
    })
}

// -------------------------------------------------------------- handlers

pub async fn login_form() -> Response {
    render(LoginTemplate {})
}

pub async fn login(
    State(state): State<Arc<AppState>>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    let token = form
        .get("token")
        .map(|value| value.trim())
        .unwrap_or_default();
    if token != state.config.admin_token {
        return error_page("Invalid admin token.");
    }
    with_session_cookie(dashboard_redirect(), token, 7 * 24 * 3600)
}

pub async fn logout() -> Response {
    with_session_cookie(login_redirect(), "", 0)
}

/// GET /admin/ui: the whole admin dashboard on one page.
pub async fn dashboard(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    if !is_admin(&state, &headers) {
        return login_redirect();
    }
    match build_dashboard(
        &state,
        params.get("from"),
        params.get("to"),
        params.get("group_by"),
    )
    .await
    {
        Ok(template) => render(template),
        Err(error) => error_page(&error.to_string()),
    }
}

macro_rules! guarded {
    ($state:expr, $headers:expr) => {
        if !is_admin(&$state, &$headers) {
            return login_redirect();
        }
    };
}

pub async fn create_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let body = match form_body(
        &form,
        &["name", "adapter_type", "base_url", "rotation"],
        &[],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    match admin::create_provider(State(state.clone()), admin_headers(&state), Json(body)).await {
        Ok(_) => dashboard_redirect(),
        Err(error) => error_page(&error.to_string()),
    }
}

pub async fn toggle_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let enabled: Option<i64> = sqlx::query_scalar("SELECT enabled FROM providers WHERE id = ?")
        .bind(id)
        .fetch_optional(&state.db)
        .await
        .ok()
        .flatten();
    let Some(enabled) = enabled else {
        return error_page("provider not found");
    };
    let _ = admin::update_provider(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(json!({ "enabled": enabled == 0 })),
    )
    .await;
    dashboard_redirect()
}

pub async fn delete_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    or_error_page(
        admin::delete_provider(State(state.clone()), admin_headers(&state), Path(id)).await,
    )
    .map(|_| dashboard_redirect())
    .unwrap_or_else(|response| response)
}

pub async fn create_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let provider_id = form
        .get("provider_id")
        .and_then(|value| value.trim().parse::<i64>().ok());
    let Some(provider_id) = provider_id else {
        return error_page("provider_id is required");
    };
    let body = match form_body(&form, &["api_key"], &["weight"]) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    or_error_page(
        admin::create_key(
            State(state.clone()),
            admin_headers(&state),
            Path(provider_id),
            Json(body),
        )
        .await,
    )
    .map(|_| dashboard_redirect())
    .unwrap_or_else(|response| response)
}

pub async fn delete_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let _ = admin::delete_key(State(state.clone()), admin_headers(&state), Path(id)).await;
    dashboard_redirect()
}

pub async fn create_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let body = match form_body(
        &form,
        &["name", "system_prompt", "system_prompt_mode"],
        &["context_length", "cache_ttl_seconds"],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    or_error_page(
        admin::create_route(State(state.clone()), admin_headers(&state), Json(body)).await,
    )
    .map(|_| dashboard_redirect())
    .unwrap_or_else(|response| response)
}

pub async fn toggle_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let enabled: Option<i64> = sqlx::query_scalar("SELECT enabled FROM routes WHERE id = ?")
        .bind(id)
        .fetch_optional(&state.db)
        .await
        .ok()
        .flatten();
    let Some(enabled) = enabled else {
        return error_page("route not found");
    };
    let _ = admin::update_route(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(json!({ "enabled": enabled == 0 })),
    )
    .await;
    dashboard_redirect()
}

pub async fn delete_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let _ = admin::delete_route(State(state.clone()), admin_headers(&state), Path(id)).await;
    dashboard_redirect()
}

/// POST /admin/ui/cache/purge: drops every cached response, then the
/// dashboard shows the updated entry count.
pub async fn purge_cache(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    guarded!(state, headers);
    let _ = admin::purge_cache(State(state.clone()), admin_headers(&state)).await;
    dashboard_redirect()
}

pub async fn create_target(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let route_id = form
        .get("route_id")
        .and_then(|value| value.trim().parse::<i64>().ok());
    let Some(route_id) = route_id else {
        return error_page("route_id is required");
    };
    let body = match form_body(
        &form,
        &["upstream_model"],
        &["provider_id", "priority", "weight", "context_length"],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    let mut body = body;
    body["supports_vision"] = json!(form.contains_key("supports_vision"));
    or_error_page(
        admin::create_target(
            State(state.clone()),
            admin_headers(&state),
            Path(route_id),
            Json(body),
        )
        .await,
    )
    .map(|_| dashboard_redirect())
    .unwrap_or_else(|response| response)
}

pub async fn delete_target(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let _ = admin::delete_target(State(state.clone()), admin_headers(&state), Path(id)).await;
    dashboard_redirect()
}

pub async fn create_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let body = match form_body(
        &form,
        &["name", "allowed_routes"],
        &["rpm", "rpd", "monthly_quota", "token_quota", "budget"],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    let created = or_error_page(
        admin::create_client_key(State(state.clone()), admin_headers(&state), Json(body)).await,
    );
    let created = match created {
        Ok(created) => created,
        Err(response) => return response,
    };
    let name = form.get("name").cloned().unwrap_or_default();
    let key = created.0["key"].as_str().unwrap_or_default().to_string();
    render(KeyCreatedTemplate { name, key })
}

pub async fn toggle_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let enabled: Option<i64> = sqlx::query_scalar("SELECT enabled FROM client_keys WHERE id = ?")
        .bind(id)
        .fetch_optional(&state.db)
        .await
        .ok()
        .flatten();
    let Some(enabled) = enabled else {
        return error_page("client key not found");
    };
    let _ = admin::update_client_key(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(json!({ "enabled": enabled == 0 })),
    )
    .await;
    dashboard_redirect()
}

pub async fn delete_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Response {
    guarded!(state, headers);
    let _ = admin::delete_client_key(State(state.clone()), admin_headers(&state), Path(id)).await;
    dashboard_redirect()
}

// ---------------------------------------------------------- edit handlers

/// Builds an edit body where an empty numeric form field becomes an explicit
/// JSON null, which clears the nullable column (see admin::explicit_null).
fn nullable_numeric(
    form: &HashMap<String, String>,
    body: &mut Value,
    field: &str,
) -> Result<(), ApiError> {
    if let Some(raw) = form.get(field) {
        let raw = raw.trim();
        if raw.is_empty() {
            body[field] = Value::Null;
        } else if let Ok(value) = raw.parse::<i64>() {
            body[field] = json!(value);
        } else if let Ok(value) = raw.parse::<f64>() {
            body[field] = json!(value);
        } else {
            return Err(ApiError::bad_request(format!("{field} must be a number")));
        }
    }
    Ok(())
}

pub async fn edit_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let body = match form_body(
        &form,
        &["name", "adapter_type", "base_url", "rotation"],
        &[],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    match admin::update_provider(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(body),
    )
    .await
    {
        Ok(_) => dashboard_redirect(),
        Err(error) => error_page(&error.to_string()),
    }
}

pub async fn edit_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let body = match form_body(&form, &["status"], &["weight"]) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    match admin::update_key(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(body),
    )
    .await
    {
        Ok(_) => dashboard_redirect(),
        Err(error) => error_page(&error.to_string()),
    }
}

pub async fn edit_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let mut body = json!({});
    if let Some(name) = form.get("name") {
        body["name"] = json!(name.trim());
    }
    // Always present: an emptied textarea clears the stored prompt.
    body["system_prompt"] = json!(form.get("system_prompt").map(|v| v.trim()).unwrap_or(""));
    if let Some(mode) = form.get("system_prompt_mode") {
        body["system_prompt_mode"] = json!(mode.trim());
    }
    if let Err(error) = nullable_numeric(&form, &mut body, "context_length") {
        return error_page(&error.to_string());
    }
    if let Err(error) = nullable_numeric(&form, &mut body, "cache_ttl_seconds") {
        return error_page(&error.to_string());
    }
    match admin::update_route(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(body),
    )
    .await
    {
        Ok(_) => dashboard_redirect(),
        Err(error) => error_page(&error.to_string()),
    }
}

pub async fn edit_target(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let mut body = match form_body(
        &form,
        &["upstream_model"],
        &["provider_id", "priority", "weight"],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    if let Err(error) = nullable_numeric(&form, &mut body, "context_length") {
        return error_page(&error.to_string());
    }
    body["supports_vision"] = json!(form.contains_key("supports_vision"));
    match admin::update_target(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(body),
    )
    .await
    {
        Ok(_) => dashboard_redirect(),
        Err(error) => error_page(&error.to_string()),
    }
}

pub async fn edit_client_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let mut body = json!({});
    if let Some(name) = form.get("name") {
        body["name"] = json!(name.trim());
    }
    // Empty means "all routes" (see limits::check), so send it verbatim.
    if let Some(routes) = form.get("allowed_routes") {
        body["allowed_routes"] = json!(routes.trim());
    }
    for field in ["rpm", "rpd", "monthly_quota", "token_quota", "budget"] {
        if let Err(error) = nullable_numeric(&form, &mut body, field) {
            return error_page(&error.to_string());
        }
    }
    match admin::update_client_key(
        State(state.clone()),
        admin_headers(&state),
        Path(id),
        Json(body),
    )
    .await
    {
        Ok(_) => dashboard_redirect(),
        Err(error) => error_page(&error.to_string()),
    }
}

pub async fn set_price(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    guarded!(state, headers);
    let body = match form_body(
        &form,
        &["model"],
        &[
            "input_per_million",
            "output_per_million",
            "cached_input_per_million",
        ],
    ) {
        Ok(body) => body,
        Err(error) => return error_page(&error.to_string()),
    };
    or_error_page(
        admin::set_model_price(State(state.clone()), admin_headers(&state), Json(body)).await,
    )
    .map(|_| dashboard_redirect())
    .unwrap_or_else(|response| response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use axum::http::StatusCode;

    async fn app_state() -> Arc<AppState> {
        let pool = sqlx::SqlitePool::connect("sqlite::memory:").await.unwrap();
        sqlx::migrate!("./migrations").run(&pool).await.unwrap();
        let config = Config {
            host: "127.0.0.1".to_string(),
            port: 0,
            database_url: "sqlite::memory:".to_string(),
            encryption_key: [9u8; 32],
            admin_token: "ui-test-admin-token-123456".to_string(),
            connect_timeout_secs: 5,
            read_timeout_secs: 60,
        };
        AppState::new(pool, config).unwrap()
    }

    fn cookie_headers(state: &AppState) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            HeaderValue::from_str(&format!("{COOKIE_NAME}={}", state.config.admin_token)).unwrap(),
        );
        headers
    }

    fn form(pairs: &[(&str, &str)]) -> Form<HashMap<String, String>> {
        Form(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        )
    }

    #[tokio::test]
    async fn dashboard_requires_cookie() {
        let state = app_state().await;
        let response = dashboard(
            State(state.clone()),
            HeaderMap::new(),
            Query(HashMap::new()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SEE_OTHER);
    }

    #[tokio::test]
    async fn login_sets_cookie_and_wrong_token_is_rejected() {
        let state = app_state().await;

        let ok = login(
            State(state.clone()),
            form(&[("token", "ui-test-admin-token-123456")]),
        )
        .await;
        assert_eq!(ok.status(), StatusCode::SEE_OTHER);
        assert!(ok
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with(&format!("{COOKIE_NAME}=ui-test-admin-token-123456")));

        let bad = login(State(state.clone()), form(&[("token", "wrong")])).await;
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn dashboard_renders_sections_after_login() {
        let state = app_state().await;
        let headers = cookie_headers(&state);

        let _ = admin::create_provider(
            State(state.clone()),
            admin_headers(&state),
            Json(json!({"name": "prov", "adapter_type": "openai_compat", "base_url": "https://x.test/v1"})),
        )
        .await
        .unwrap();
        let route_id = admin::create_route(
            State(state.clone()),
            admin_headers(&state),
            Json(json!({"name": "alias", "system_prompt": "be brief", "system_prompt_mode": "prepend"})),
        )
        .await
        .unwrap()
        .0["id"]
            .as_i64()
            .unwrap();
        let _ = admin::create_target(
            State(state.clone()),
            admin_headers(&state),
            Path(route_id),
            Json(json!({"provider_id": 1, "upstream_model": "gpt"})),
        )
        .await
        .unwrap();

        let response = dashboard(State(state.clone()), headers, Query(HashMap::new())).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = String::from_utf8(body.to_vec()).unwrap();
        assert!(html.contains("prov"));
        assert!(html.contains("alias"));
        assert!(html.contains("be brief"));
        assert!(html.contains("Usage today"));
    }

    #[tokio::test]
    async fn provider_form_creates_via_admin_handler() {
        let state = app_state().await;
        let headers = cookie_headers(&state);

        let response = create_provider(
            State(state.clone()),
            headers,
            form(&[
                ("name", "openrouter"),
                ("adapter_type", "openai_compat"),
                ("base_url", "https://openrouter.test/v1"),
                ("rotation", "weighted"),
            ]),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SEE_OTHER);

        let count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM providers WHERE name = 'openrouter'")
                .fetch_one(&state.db)
                .await
                .unwrap();
        assert_eq!(count, 1);
    }

    #[tokio::test]
    async fn client_key_form_creates_and_shows_raw_key_once() {
        let state = app_state().await;
        let headers = cookie_headers(&state);

        let response = create_client_key(
            State(state.clone()),
            headers,
            form(&[("name", "cli"), ("rpm", "60"), ("budget", "5")]),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = String::from_utf8(body.to_vec()).unwrap();
        assert!(html.contains("sk-gw-"));

        let stored: String =
            sqlx::query_scalar("SELECT key_hash FROM client_keys WHERE name = 'cli'")
                .fetch_one(&state.db)
                .await
                .unwrap();
        assert!(!html.contains(&stored));
    }

    #[tokio::test]
    async fn price_form_upserts() {
        let state = app_state().await;
        let headers = cookie_headers(&state);

        let response = set_price(
            State(state.clone()),
            headers,
            form(&[
                ("model", "gpt"),
                ("input_per_million", "3"),
                ("output_per_million", "15"),
                ("cached_input_per_million", "0.3"),
            ]),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SEE_OTHER);

        let count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM model_prices WHERE model = 'gpt'")
                .fetch_one(&state.db)
                .await
                .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn form_body_maps_numeric_fields_to_numbers() {
        let mut map = HashMap::new();
        map.insert("name".to_string(), "prov".to_string());
        map.insert("weight".to_string(), "3".to_string());
        map.insert("budget".to_string(), String::new());
        let body = form_body(&map, &["name"], &["weight", "budget"]).unwrap();
        assert_eq!(body["name"], "prov");
        assert_eq!(body["weight"], 3);
        assert!(body.get("budget").is_none());
    }
}
