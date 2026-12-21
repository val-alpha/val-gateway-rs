//! Jev (TypeSafe System One) pre-generation routing.
//!
//! Before generation, the gateway asks Jev which of the route's upstream
//! models best fits the request and orders the failover list accordingly.
//! Jev is reached through the OpenCode Zen free lane, which needs no API
//! key. Three modes per route (mirroring 9router's smart combo policies):
//! - `strict`:   reuse the sticky session model without calling Jev at all
//! - `smart`:    adaptive; switch only when Jev picks a different model with
//!   confidence >= the route threshold, otherwise keep the sticky model so
//!   the upstream prompt cache stays warm
//! - `per-turn`: call Jev on every request, without a sticky session
//!
//! Every Jev call fails open: any error, timeout, or empty state keeps the
//! static priority/weight order.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::providers::ChatRequest;
use crate::router::{ResolvedRoute, Target};
use crate::state::AppState;

const SYSTEMONE_URL: &str = "https://opencode.ai/zen/v1/systemone";
const ROUTER_MODEL: &str = "jev-1.13-free";
const ROUTER_INSTRUCTIONS: &str =
    "Which of these configured models is the most appropriate for this request?";
const TIMEOUT: Duration = Duration::from_secs(8);
const MAX_STATE_CHARS: usize = 2000;
const STICKY_TTL: Duration = Duration::from_secs(2 * 60 * 60);
const MAX_STICKY_SESSIONS: usize = 5000;
pub const DEFAULT_CONFIDENCE: f64 = 0.8;

/// Per-route Jev policy. `None` on the route disables Jev entirely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JevMode {
    Strict,
    Smart,
    PerTurn,
}

impl JevMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "strict" => Some(Self::Strict),
            "smart" => Some(Self::Smart),
            "per-turn" => Some(Self::PerTurn),
            _ => None,
        }
    }
}

/// A routing decision parsed from Jev's `answers.route` object.
#[derive(Debug, Clone, PartialEq)]
pub struct JevDecision {
    pub choice: String,
    pub confidence: Option<f64>,
    pub probabilities: Option<HashMap<String, f64>>,
}

/// In-memory sticky session store for `strict` and `smart` modes.
/// Key: `{route_id}:{session}` -> (model, last_used). Entries expire after
/// two hours and the store is capped so it cannot grow without bound.
pub struct StickyStore {
    entries: Mutex<HashMap<String, (String, Instant)>>,
}

impl StickyStore {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    fn key(route_id: i64, session: &str) -> String {
        format!("{route_id}:{session}")
    }

    /// Sticky model for this route and session, if it is still valid: not
    /// expired, and still one of the route's current upstream models.
    pub fn get(&self, route_id: i64, session: &str, models: &[String]) -> Option<String> {
        let key = Self::key(route_id, session);
        let mut entries = self.entries.lock().ok()?;
        let (model, last_used) = entries.get(&key)?.clone();
        if last_used.elapsed() > STICKY_TTL || !models.contains(&model) {
            entries.remove(&key);
            return None;
        }
        entries.insert(key, (model.clone(), Instant::now()));
        Some(model)
    }

    pub fn set(&self, route_id: i64, session: &str, model: &str) {
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        self.prune(&mut entries);
        entries.insert(
            Self::key(route_id, session),
            (model.to_string(), Instant::now()),
        );
    }

    fn prune(&self, entries: &mut HashMap<String, (String, Instant)>) {
        if entries.len() < MAX_STICKY_SESSIONS {
            return;
        }
        entries.retain(|_, (_, last_used)| last_used.elapsed() <= STICKY_TTL);
        if entries.len() >= MAX_STICKY_SESSIONS {
            // Drop the oldest quarter of the entries.
            let mut by_age: Vec<(String, Instant)> =
                entries.iter().map(|(k, (_, t))| (k.clone(), *t)).collect();
            by_age.sort_by_key(|(_, t)| *t);
            let drop: Vec<String> = by_age
                .into_iter()
                .take(MAX_STICKY_SESSIONS / 4)
                .map(|(k, _)| k)
                .collect();
            for key in drop {
                entries.remove(&key);
            }
        }
    }
}

/// Prompt state for Jev: the latest user message, capped so the classification
/// never dominates the request's token budget.
pub fn extract_state(request: &ChatRequest) -> String {
    request
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
        .map(|m| m.content.chars().take(MAX_STATE_CHARS).collect())
        .unwrap_or_default()
}

/// Choice criteria map: model ids as keys, null values so Jev uses its native
/// knowledge of the models without hand-written descriptions.
pub fn build_criteria(models: &[String]) -> Value {
    let mut criteria = serde_json::Map::new();
    for model in models {
        if !model.trim().is_empty() {
            criteria.insert(model.trim().to_string(), Value::Null);
        }
    }
    Value::Object(criteria)
}

/// Parses Jev's response body into a decision. Any unexpected shape yields
/// None so the caller fails open to the static order.
pub fn parse_answer(body: &Value) -> Option<JevDecision> {
    let route = body.get("answers")?.get("route")?;
    let choice = route.get("choice")?.as_str()?.trim().to_string();
    if choice.is_empty() {
        return None;
    }
    let confidence = route
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|c| c.is_finite());
    let probabilities = route
        .get("probabilities")
        .and_then(Value::as_object)
        .map(|map| {
            map.iter()
                .filter_map(|(k, v)| v.as_f64().map(|n| (k.clone(), n)))
                .collect()
        });
    Some(JevDecision {
        choice,
        confidence,
        probabilities,
    })
}

/// Orders targets with the decided model first and the remaining models by
/// probability descending (stable, so ties keep their failover order).
/// An unknown choice leaves the list untouched.
pub fn order_by_decision(targets: Vec<Target>, decision: &JevDecision) -> Vec<Target> {
    if targets.len() <= 1 || !targets.iter().any(|t| t.upstream_model == decision.choice) {
        return targets;
    }
    let probabilities = decision.probabilities.clone().unwrap_or_default();
    let mut choice_target = None;
    let mut others = Vec::with_capacity(targets.len());
    for target in targets {
        if choice_target.is_none() && target.upstream_model == decision.choice {
            choice_target = Some(target);
        } else {
            others.push(target);
        }
    }
    others.sort_by(|a, b| {
        let pa = probabilities.get(&a.upstream_model).copied().unwrap_or(0.0);
        let pb = probabilities.get(&b.upstream_model).copied().unwrap_or(0.0);
        pb.partial_cmp(&pa).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut ordered = Vec::with_capacity(others.len() + 1);
    ordered.push(choice_target.expect("choice target exists"));
    ordered.extend(others);
    ordered
}

/// Moves the sticky model to the front, keeping the rest of the failover
/// order. Unknown models leave the list untouched.
pub fn sticky_first(targets: Vec<Target>, model: &str) -> Vec<Target> {
    if targets.len() <= 1 || targets[0].upstream_model == model {
        return targets;
    }
    let Some(position) = targets.iter().position(|t| t.upstream_model == model) else {
        return targets;
    };
    let mut targets = targets;
    let sticky = targets.remove(position);
    targets.insert(0, sticky);
    targets
}

/// Asks Jev for a routing decision. Never fails: any transport error,
/// non-success status, timeout, or unparseable body returns None.
async fn decide(
    http: &reqwest::Client,
    request: &ChatRequest,
    models: &[String],
) -> Option<JevDecision> {
    let state = extract_state(request);
    if state.is_empty() {
        return None;
    }
    let criteria = build_criteria(models);
    if criteria.as_object().is_none_or(|c| c.is_empty()) {
        return None;
    }
    let body = json!({
        "model": ROUTER_MODEL,
        "state": state,
        "questions": {
            "route": {
                "type": "choice",
                "instructions": ROUTER_INSTRUCTIONS,
                "criteria": criteria,
            }
        }
    });
    let response = http
        .post(SYSTEMONE_URL)
        .timeout(TIMEOUT)
        .header("x-opencode-client", "desktop")
        .header("User-Agent", "opencode/1.18.31")
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            tracing::warn!("jev: systemone request failed: {e}");
            e
        })
        .ok()?;
    if !response.status().is_success() {
        tracing::warn!("jev: systemone returned {}", response.status());
        return None;
    }
    let text = response
        .text()
        .await
        .map_err(|e| tracing::warn!("jev: systemone body failed: {e}"))
        .ok()?;
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| tracing::warn!("jev: systemone invalid JSON: {e}"))
        .ok()?;
    parse_answer(&body).or_else(|| {
        tracing::warn!("jev: systemone response missing a valid route choice");
        None
    })
}

/// Computes the failover order for one request, applying the route's Jev
/// policy. Without a Jev mode this is exactly `ResolvedRoute::ordered_targets`.
pub async fn order_targets(
    state: &AppState,
    route: &ResolvedRoute,
    request: &ChatRequest,
    session: &str,
) -> Vec<Target> {
    let base = route.ordered_targets();
    let Some(mode) = route.jev_mode else {
        return base;
    };
    if base.len() <= 1 {
        return base;
    }
    let models: Vec<String> = base.iter().map(|t| t.upstream_model.clone()).collect();
    let threshold = if route.jev_confidence > 0.0 {
        route.jev_confidence
    } else {
        DEFAULT_CONFIDENCE
    };

    match mode {
        JevMode::Strict => match state.sticky.get(route.id, session, &models) {
            // Strict lock: no Jev call, zero added latency or tokens.
            Some(sticky) => {
                tracing::info!("jev: strict lock route={} -> {sticky}", route.name);
                sticky_first(base, &sticky)
            }
            None => base,
        },
        JevMode::PerTurn => match decide(&state.http, request, &models).await {
            Some(decision) => {
                tracing::info!(
                    "jev: per-turn route={} choice={} confidence={:?}",
                    route.name,
                    decision.choice,
                    decision.confidence
                );
                order_by_decision(base, &decision)
            }
            None => base,
        },
        JevMode::Smart => {
            let sticky = state.sticky.get(route.id, session, &models);
            let decision = decide(&state.http, request, &models).await;
            match (sticky, decision) {
                (Some(sticky), Some(decision)) => {
                    let switched = decision.choice != sticky
                        && models.contains(&decision.choice)
                        && decision.confidence.is_some_and(|c| c >= threshold);
                    if switched {
                        tracing::info!(
                            "jev: smart switch route={} {} -> {}",
                            route.name,
                            sticky,
                            decision.choice
                        );
                        state.sticky.set(route.id, session, &decision.choice);
                        order_by_decision(base, &decision)
                    } else {
                        // Task unchanged or low confidence: keep the sticky
                        // model so the upstream prompt cache stays warm.
                        tracing::info!("jev: smart retain route={} -> {sticky}", route.name);
                        sticky_first(base, &sticky)
                    }
                }
                (Some(sticky), None) => sticky_first(base, &sticky),
                (None, Some(decision)) => {
                    if !models.contains(&decision.choice) {
                        return base;
                    }
                    // Turn 1: a below-threshold confidence falls back to the
                    // static order; otherwise adopt and remember the choice.
                    if decision.confidence.is_some_and(|c| c < threshold) {
                        return base;
                    }
                    tracing::info!(
                        "jev: smart turn1 route={} choice={} confidence={:?}",
                        route.name,
                        decision.choice,
                        decision.confidence
                    );
                    state.sticky.set(route.id, session, &decision.choice);
                    order_by_decision(base, &decision)
                }
                (None, None) => base,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ChatMessage;

    fn target(model: &str) -> Target {
        Target {
            provider_id: 1,
            provider_name: "test".to_string(),
            adapter_type: "openai_compat".to_string(),
            base_url: "https://api.test/v1".to_string(),
            rotation: "round_robin".to_string(),
            upstream_model: model.to_string(),
            priority: 1,
            weight: 1,
            supports_vision: false,
            relay_pool: None,
        }
    }

    fn request_with_user(content: &str) -> ChatRequest {
        ChatRequest {
            model: "test".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: content.to_string(),
                images: Vec::new(),
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn jev_mode_parses_only_the_three_policies() {
        assert_eq!(JevMode::parse("strict"), Some(JevMode::Strict));
        assert_eq!(JevMode::parse("smart"), Some(JevMode::Smart));
        assert_eq!(JevMode::parse("per-turn"), Some(JevMode::PerTurn));
        assert_eq!(JevMode::parse("smart-switch-70"), None);
        assert_eq!(JevMode::parse(""), None);
    }

    #[test]
    fn extract_state_takes_the_latest_user_message_capped() {
        let mut request = request_with_user("first");
        request.messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: "reply".to_string(),
            images: Vec::new(),
            cache_control: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
        request.messages.push(ChatMessage {
            role: "user".to_string(),
            content: "x".repeat(5000),
            images: Vec::new(),
            cache_control: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
        let state = extract_state(&request);
        assert_eq!(state.chars().count(), MAX_STATE_CHARS);
        assert!(extract_state(&request_with_user("   ")).is_empty());
    }

    #[test]
    fn parse_answer_reads_route_choice_and_probabilities() {
        let body = json!({
            "answers": {
                "route": {
                    "type": "choice",
                    "choice": "model-b",
                    "confidence": 0.9,
                    "probabilities": {"model-a": 0.1, "model-b": 0.9}
                }
            }
        });
        let decision = parse_answer(&body).expect("valid answer");
        assert_eq!(decision.choice, "model-b");
        assert_eq!(decision.confidence, Some(0.9));
        assert_eq!(decision.probabilities.unwrap()["model-a"], 0.1);

        assert!(parse_answer(&json!({"answers": {}})).is_none());
        assert!(parse_answer(&json!({"answers": {"route": {"choice": "  "}}})).is_none());
        assert!(parse_answer(&json!({})).is_none());
    }

    #[test]
    fn order_by_decision_puts_choice_first_then_probability_order() {
        let targets = vec![target("model-a"), target("model-b"), target("model-c")];
        let decision = JevDecision {
            choice: "model-b".to_string(),
            confidence: Some(0.9),
            probabilities: Some(HashMap::from([
                ("model-a".to_string(), 0.05),
                ("model-c".to_string(), 0.05),
            ])),
        };
        let ordered = order_by_decision(targets, &decision);
        let names: Vec<&str> = ordered.iter().map(|t| t.upstream_model.as_str()).collect();
        assert_eq!(names, ["model-b", "model-a", "model-c"]);
    }

    #[test]
    fn order_by_decision_keeps_static_order_for_unknown_choice() {
        let targets = vec![target("model-a"), target("model-b")];
        let decision = JevDecision {
            choice: "other".to_string(),
            confidence: Some(1.0),
            probabilities: None,
        };
        let ordered = order_by_decision(targets, &decision);
        assert_eq!(ordered[0].upstream_model, "model-a");
    }

    #[test]
    fn sticky_first_moves_the_sticky_model_to_the_front() {
        let targets = vec![target("model-a"), target("model-b"), target("model-c")];
        let ordered = sticky_first(targets, "model-c");
        assert_eq!(ordered[0].upstream_model, "model-c");
        assert_eq!(ordered[1].upstream_model, "model-a");

        // Unknown sticky model leaves the order untouched.
        let targets = vec![target("model-a"), target("model-b")];
        let ordered = sticky_first(targets, "gone");
        assert_eq!(ordered[0].upstream_model, "model-a");
    }

    #[test]
    fn sticky_store_returns_only_current_models() {
        let store = StickyStore::new();
        store.set(1, "s:abc", "model-a");
        assert_eq!(
            store.get(1, "s:abc", &["model-a".to_string(), "model-b".to_string()]),
            Some("model-a".to_string())
        );
        // The stored model is no longer part of the route: entry is dropped.
        assert_eq!(store.get(1, "s:abc", &["model-b".to_string()]), None);
        assert_eq!(store.get(1, "s:other", &["model-a".to_string()]), None);
    }
}
