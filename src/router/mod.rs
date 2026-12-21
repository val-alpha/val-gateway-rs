use std::collections::BTreeMap;

use rand::Rng;
use sqlx::{Row, SqlitePool};

use crate::error::ApiError;
use crate::providers::{ChatMessage, ChatRequest};

/// Maximum total attempts across targets and keys for one client request (D11).
pub const MAX_ATTEMPTS: usize = 3;

#[derive(Debug, Clone)]
pub struct Target {
    pub provider_id: i64,
    pub provider_name: String,
    pub adapter_type: String,
    pub base_url: String,
    pub rotation: String,
    pub upstream_model: String,
    pub priority: i64,
    pub weight: i64,
    /// Upstream model accepts image input (vision).
    pub supports_vision: bool,
    /// Optional JSON array of relay base URLs. When set, upstream calls are
    /// forwarded through a relay (`x-relay-target` / `x-relay-path` headers),
    /// rotating across the pool per failover attempt.
    pub relay_pool: Option<String>,
}

impl Target {
    /// Reason this target cannot serve the request, or None when it can.
    /// Image input requires an explicitly vision-capable target, so the
    /// gateway can fail over to one that accepts images instead of paying
    /// for an upstream round trip that will be rejected.
    pub fn rejection_reason(&self, request: &ChatRequest) -> Option<String> {
        if request.has_images() && !self.supports_vision {
            return Some(format!(
                "model '{}' does not support vision input",
                self.upstream_model
            ));
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemPromptMode {
    Off,
    Prepend,
    Replace,
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // id and name are surfaced by admin endpoints and logging in later phases
pub struct ResolvedRoute {
    pub id: i64,
    pub name: String,
    pub system_prompt: String,
    pub system_prompt_mode: SystemPromptMode,
    /// Exact-match response cache TTL in seconds (D5 later phase); 0 opts out.
    pub cache_ttl_seconds: i64,
    /// Jev pre-generation routing policy; None disables Jev for this route.
    pub jev_mode: Option<crate::jev::JevMode>,
    /// Jev switch threshold in (0, 1]; 0 means the default (0.8).
    pub jev_confidence: f64,
    /// Default provider-specific extra fields (JSON object) merged into every
    /// request of this route. Client-provided fields always win.
    pub default_extra: Option<serde_json::Map<String, serde_json::Value>>,
    pub targets: Vec<Target>,
}

impl ResolvedRoute {
    /// Targets in failover order: priority ascending; within the same priority,
    /// targets are shuffled with probability proportional to their weight (D11).
    pub fn ordered_targets(&self) -> Vec<Target> {
        let mut groups: BTreeMap<i64, Vec<Target>> = BTreeMap::new();
        for target in &self.targets {
            groups
                .entry(target.priority)
                .or_default()
                .push(target.clone());
        }
        let mut ordered = Vec::with_capacity(self.targets.len());
        for (_, mut group) in groups {
            while !group.is_empty() {
                let total: i64 = group.iter().map(|t| t.weight.max(1)).sum();
                let mut pick = rand::thread_rng().gen_range(0..total.max(1));
                let mut index = group.len() - 1;
                for (i, target) in group.iter().enumerate() {
                    pick -= target.weight.max(1);
                    if pick < 0 {
                        index = i;
                        break;
                    }
                }
                ordered.push(group.remove(index));
            }
        }
        ordered
    }

    /// Merges the route's default extra fields into the request before
    /// dispatch. Client-provided fields always win over route defaults, so a
    /// client can override or suppress any default per request.
    pub fn apply_default_extra(&self, request: &mut ChatRequest) {
        if let Some(defaults) = &self.default_extra {
            for (key, value) in defaults {
                request
                    .extra
                    .entry(key.clone())
                    .or_insert_with(|| value.clone());
            }
        }
    }

    /// Applies the route's system prompt to the canonical request (D7).
    pub fn apply_system_prompt(&self, request: &mut ChatRequest) {
        let route_prompt = self.system_prompt.trim();
        if self.system_prompt_mode == SystemPromptMode::Off || route_prompt.is_empty() {
            return;
        }
        let client_system: String = request
            .messages
            .iter()
            .filter(|m| m.role == "system")
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        request.messages.retain(|m| m.role != "system");

        let combined = match self.system_prompt_mode {
            SystemPromptMode::Off => unreachable!("checked above"),
            SystemPromptMode::Replace => route_prompt.to_string(),
            SystemPromptMode::Prepend => {
                if client_system.is_empty() {
                    route_prompt.to_string()
                } else {
                    format!("{route_prompt}\n\n{client_system}")
                }
            }
        };
        request.messages.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: combined,
                images: Vec::new(),
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        );
    }
}

/// Resolves a model alias to its enabled route with all enabled targets.
pub async fn resolve(pool: &SqlitePool, alias: &str) -> Result<Option<ResolvedRoute>, ApiError> {
    let route = sqlx::query(
        "SELECT id, name, system_prompt, system_prompt_mode, COALESCE(cache_ttl_seconds, 0) AS cache_ttl_seconds, \
                jev_mode, COALESCE(jev_confidence, 0.0) AS jev_confidence, default_extra \
         FROM routes WHERE name = ? AND enabled = 1",
    )
    .bind(alias)
    .fetch_optional(pool)
    .await
    .map_err(|e| ApiError::internal(format!("database error: {e}")))?
    .ok_or_else(|| ApiError::not_found(format!("model '{alias}' not found")))?;

    let id: i64 = route.get("id");
    let mode: String = route.get("system_prompt_mode");
    let system_prompt_mode = match mode.as_str() {
        "prepend" => SystemPromptMode::Prepend,
        "replace" => SystemPromptMode::Replace,
        _ => SystemPromptMode::Off,
    };

    let targets = sqlx::query_as::<_, TargetRow>(
        "SELECT p.id AS provider_id, p.name AS provider_name, p.adapter_type, p.base_url, p.rotation, \
                rt.upstream_model, rt.priority, rt.weight, rt.supports_vision, p.relay_pool \
         FROM route_targets rt \
         JOIN providers p ON p.id = rt.provider_id \
         WHERE rt.route_id = ? AND p.enabled = 1 \
         ORDER BY rt.priority ASC, rt.weight DESC",
    )
    .bind(id)
    .fetch_all(pool)
    .await
    .map_err(|e| ApiError::internal(format!("database error: {e}")))?
    .into_iter()
    .map(|row| Target {
        provider_id: row.provider_id,
        provider_name: row.provider_name,
        adapter_type: row.adapter_type,
        base_url: row.base_url,
        rotation: row.rotation,
        upstream_model: row.upstream_model,
        priority: row.priority,
        weight: row.weight,
        supports_vision: row.supports_vision,
        relay_pool: row.relay_pool,
    })
    .collect();

    Ok(Some(ResolvedRoute {
        id,
        name: route.get("name"),
        system_prompt: route.get("system_prompt"),
        system_prompt_mode,
        cache_ttl_seconds: route.get("cache_ttl_seconds"),
        jev_mode: route
            .get::<Option<String>, _>("jev_mode")
            .and_then(|mode| crate::jev::JevMode::parse(&mode)),
        jev_confidence: route.get("jev_confidence"),
        default_extra: route
            .get::<Option<String>, _>("default_extra")
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .and_then(|value| value.as_object().cloned()),
        targets,
    }))
}

#[derive(Debug, sqlx::FromRow)]
struct TargetRow {
    provider_id: i64,
    provider_name: String,
    adapter_type: String,
    base_url: String,
    rotation: String,
    upstream_model: String,
    priority: i64,
    weight: i64,
    supports_vision: bool,
    relay_pool: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(provider_id: i64, priority: i64, weight: i64) -> Target {
        Target {
            provider_id,
            provider_name: format!("provider-{provider_id}"),
            adapter_type: "openai_compat".to_string(),
            base_url: "https://example.test/v1".to_string(),
            rotation: "round_robin".to_string(),
            upstream_model: format!("model-{provider_id}"),
            priority,
            weight,
            supports_vision: false,
            relay_pool: None,
        }
    }

    fn route(mode: SystemPromptMode, prompt: &str) -> ResolvedRoute {
        ResolvedRoute {
            id: 1,
            name: "test".to_string(),
            system_prompt: prompt.to_string(),
            system_prompt_mode: mode,
            cache_ttl_seconds: 0,
            jev_mode: None,
            jev_confidence: 0.0,
            default_extra: None,
            targets: vec![],
        }
    }

    fn request(messages: Vec<(&str, &str)>) -> ChatRequest {
        ChatRequest {
            model: "test".to_string(),
            messages: messages
                .into_iter()
                .map(|(role, content)| ChatMessage {
                    role: role.to_string(),
                    content: content.to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                })
                .collect(),
            stream: false,
            max_tokens: None,
            temperature: None,
            stop: None,
            top_p: None,
            top_k: None,
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            ..Default::default()
        }
    }

    #[test]
    fn ordered_targets_respects_priority() {
        let r = ResolvedRoute {
            targets: vec![target(1, 2, 1), target(2, 1, 1), target(3, 2, 1)],
            ..route(SystemPromptMode::Off, "")
        };
        let ordered = r.ordered_targets();
        assert_eq!(ordered[0].provider_id, 2);
        let rest: Vec<i64> = ordered[1..].iter().map(|t| t.provider_id).collect();
        assert!(rest.contains(&1) && rest.contains(&3));
    }

    #[test]
    fn ordered_targets_is_a_permutation_within_priority() {
        let r = ResolvedRoute {
            targets: (0..6).map(|i| target(i, 1, 1)).collect(),
            ..route(SystemPromptMode::Off, "")
        };
        let mut ordered = r.ordered_targets();
        ordered.sort_by_key(|t| t.provider_id);
        assert_eq!(
            ordered.iter().map(|t| t.provider_id).collect::<Vec<_>>(),
            (0..6).collect::<Vec<_>>()
        );
    }

    #[test]
    fn system_prompt_off_keeps_request() {
        let mut req = request(vec![("system", "client rules"), ("user", "hi")]);
        route(SystemPromptMode::Off, "route prompt").apply_system_prompt(&mut req);
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].content, "client rules");
    }

    #[test]
    fn system_prompt_replace_swaps_system_message() {
        let mut req = request(vec![("system", "client rules"), ("user", "hi")]);
        route(SystemPromptMode::Replace, "route prompt").apply_system_prompt(&mut req);
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, "route prompt");
        assert_eq!(req.messages[1].role, "user");
    }

    #[test]
    fn system_prompt_prepend_keeps_client_rules_after_route_prompt() {
        let mut req = request(vec![("system", "client rules"), ("user", "hi")]);
        route(SystemPromptMode::Prepend, "route prompt").apply_system_prompt(&mut req);
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].content, "route prompt\n\nclient rules");
    }

    #[test]
    fn system_prompt_prepend_inserts_when_client_has_none() {
        let mut req = request(vec![("user", "hi")]);
        route(SystemPromptMode::Prepend, "route prompt").apply_system_prompt(&mut req);
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].content, "route prompt");
        assert_eq!(req.messages[1].role, "user");
    }

    #[test]
    fn system_prompt_empty_is_ignored_in_every_mode() {
        for mode in [
            SystemPromptMode::Off,
            SystemPromptMode::Prepend,
            SystemPromptMode::Replace,
        ] {
            let mut req = request(vec![("system", "client rules"), ("user", "hi")]);
            route(mode, "   ").apply_system_prompt(&mut req);
            assert_eq!(req.messages.len(), 2);
            assert_eq!(req.messages[0].content, "client rules");
        }
    }

    #[test]
    fn vision_gating_rejects_image_input_for_non_vision_target() {
        let req = request(vec![("user", "describe this")]);
        assert!(!req.has_images());

        let mut with_image = request(vec![("user", "describe this")]);
        with_image.messages[0]
            .images
            .push(crate::providers::ImagePart {
                media_type: "image/png".to_string(),
                data: "aGk=".to_string(),
                url: None,
            });
        assert!(with_image.has_images());

        let plain = target(1, 1, 1);
        assert_eq!(
            plain.rejection_reason(&with_image),
            Some("model 'model-1' does not support vision input".to_string())
        );
        assert_eq!(plain.rejection_reason(&req), None);

        let mut vision = target(2, 1, 1);
        vision.supports_vision = true;
        assert_eq!(vision.rejection_reason(&with_image), None);
    }

    #[test]
    fn default_extra_fills_missing_fields_and_client_wins() {
        let mut r = route(SystemPromptMode::Off, "");
        r.default_extra = Some(
            serde_json::json!({
                "chat_template_kwargs": {"enable_thinking": false},
                "top_k": 40
            })
            .as_object()
            .unwrap()
            .clone(),
        );

        let mut req = request(vec![("user", "hi")]);
        req.extra.insert("top_k".to_string(), serde_json::json!(7));
        r.apply_default_extra(&mut req);

        // The client's own value is kept; the missing default is inserted.
        assert_eq!(req.extra["top_k"], serde_json::json!(7));
        assert_eq!(
            req.extra["chat_template_kwargs"],
            serde_json::json!({"enable_thinking": false})
        );

        // A route without defaults leaves the request untouched.
        let plain = route(SystemPromptMode::Off, "");
        let mut other = request(vec![("user", "hi")]);
        plain.apply_default_extra(&mut other);
        assert!(other.extra.is_empty());
    }
}
