use serde_json::{json, Value};

use crate::error::ApiError;
use crate::providers::{ChatMessage, ChatRequest, ChatResponse, ImagePart};

/// Parses an Anthropic `/v1/messages` request body into the canonical form.
pub fn parse_request(body: &Value) -> Result<ChatRequest, ApiError> {
    let model = body["model"]
        .as_str()
        .ok_or_else(|| ApiError::bad_request("model is required"))?
        .to_string();
    let max_tokens = body["max_tokens"]
        .as_u64()
        .ok_or_else(|| ApiError::bad_request("max_tokens is required"))?
        as u32;
    let temperature = body["temperature"].as_f64().map(|t| t as f32);
    let stream = body["stream"].as_bool().unwrap_or(false);

    let mut messages = Vec::new();
    match &body["system"] {
        Value::Null => {}
        Value::String(text) => messages.push(system_message(text.clone(), None)),
        Value::Array(blocks) => {
            let (text, images) = content_blocks(blocks)?;
            if !images.is_empty() {
                return Err(ApiError::bad_request("system prompt cannot contain images"));
            }
            messages.push(system_message(text, cache_marker(blocks)))
        }
        _ => {
            return Err(ApiError::bad_request(
                "system must be a string or a block array",
            ))
        }
    }

    let raw_messages = body["messages"]
        .as_array()
        .ok_or_else(|| ApiError::bad_request("messages must be an array"))?;
    for message in raw_messages {
        let role = message["role"]
            .as_str()
            .ok_or_else(|| ApiError::bad_request("each message needs a role"))?
            .to_string();
        match &message["content"] {
            Value::String(text) => messages.push(ChatMessage {
                role,
                content: text.clone(),
                images: Vec::new(),
                cache_control: None,
            }),
            Value::Array(blocks) => {
                let (content, images) = content_blocks(blocks)?;
                messages.push(ChatMessage {
                    role,
                    content,
                    images,
                    cache_control: cache_marker(blocks),
                })
            }
            _ => {
                return Err(ApiError::bad_request(
                    "message content must be a string or a block array",
                ))
            }
        }
    }

    Ok(ChatRequest {
        model,
        messages,
        stream,
        max_tokens: Some(max_tokens),
        temperature,
        // The Anthropic-format endpoint has its own fixed payload shape; no
        // OpenAI-style extras are captured here.
        extra: serde_json::Map::new(),
    })
}

fn system_message(text: String, cache_control: Option<Value>) -> ChatMessage {
    ChatMessage {
        role: "system".to_string(),
        content: text,
        images: Vec::new(),
        cache_control,
    }
}

/// Returns the first `cache_control` marker found on the blocks, if any (D5).
fn cache_marker(blocks: &[Value]) -> Option<Value> {
    blocks.iter().find_map(|block| {
        block["cache_control"]
            .as_object()
            .map(|_| block["cache_control"].clone())
    })
}

/// Splits content blocks into joined text plus collected images. Model-internal
/// reasoning blocks (`thinking`, `redacted_thinking`) are skipped silently:
/// clients echo them back in follow-up turns, and reasoning never belongs in a
/// regenerated request to a different model.
fn content_blocks(blocks: &[Value]) -> Result<(String, Vec<ImagePart>), ApiError> {
    let mut parts = Vec::new();
    let mut images = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => parts.push(block["text"].as_str().unwrap_or_default().to_string()),
            Some("image") => {
                let source = &block["source"];
                match source["type"].as_str() {
                    Some("base64") => images.push(ImagePart {
                        media_type: source["media_type"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                        data: source["data"].as_str().unwrap_or_default().to_string(),
                        url: None,
                    }),
                    Some("url") => images.push(ImagePart {
                        media_type: String::new(),
                        data: String::new(),
                        url: Some(source["url"].as_str().unwrap_or_default().to_string()),
                    }),
                    _ => return Err(ApiError::bad_request("image source must be base64 or url")),
                }
            }
            Some("thinking") | Some("redacted_thinking") => {}
            Some(other) => {
                return Err(ApiError::bad_request(format!(
                    "content block '{other}' is not supported yet"
                )))
            }
            None => return Err(ApiError::bad_request("content block is missing a type")),
        }
    }
    Ok((parts.join("\n"), images))
}

pub(crate) fn map_stop_reason(finish_reason: &str) -> &'static str {
    match finish_reason {
        "length" => "max_tokens",
        "tool_calls" | "function_call" => "tool_use",
        _ => "end_turn",
    }
}

/// Renders a canonical response in the Anthropic `/v1/messages` shape.
pub fn render_response(model: &str, request_id: &str, response: &ChatResponse) -> Value {
    json!({
        "id": request_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": response.content}],
        "stop_reason": map_stop_reason(&response.finish_reason),
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": response.usage.prompt_tokens.saturating_sub(response.usage.cache_read_tokens),
            "output_tokens": response.usage.completion_tokens,
            "cache_read_input_tokens": response.usage.cache_read_tokens,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::Usage;
    use serde_json::json;

    #[test]
    fn parses_string_content_and_system() {
        let body = json!({
            "model": "my-alias",
            "max_tokens": 100,
            "system": "be nice",
            "messages": [
                {"role": "user", "content": "hello"}
            ]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(request.model, "my-alias");
        assert_eq!(request.max_tokens, Some(100));
        assert!(!request.stream);
        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[0].role, "system");
        assert_eq!(request.messages[0].content, "be nice");
        assert_eq!(request.messages[1].content, "hello");
    }

    #[test]
    fn parses_block_content_and_block_system() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "system": [{"type": "text", "text": "sys"}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"}
                ]}
            ]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(request.messages[0].content, "sys");
        assert_eq!(request.messages[1].content, "part one\npart two");
    }

    #[test]
    fn captures_cache_control_marker() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "system": [{"type": "text", "text": "long doc", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
                ]}
            ]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(
            request.messages[0].cache_control.as_ref().unwrap()["type"],
            "ephemeral"
        );
        assert_eq!(
            request.messages[1].cache_control.as_ref().unwrap()["type"],
            "ephemeral"
        );
    }

    #[test]
    fn rejects_missing_max_tokens() {
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        assert!(parse_request(&body).is_err());
    }

    #[test]
    fn rejects_image_without_source_type() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": [{"type": "image", "source": {}}]}
            ]
        });
        let err = parse_request(&body).unwrap_err();
        assert!(err.to_string().contains("image source"));
    }

    #[test]
    fn skips_thinking_blocks_and_collects_images() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": [
                    {"type": "thinking", "thinking": "internal reasoning"},
                    {"type": "redacted_thinking", "data": "xxx"},
                    {"type": "text", "text": "what is in the picture?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}}
                ]}
            ]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(request.messages[0].content, "what is in the picture?");
        assert_eq!(request.messages[0].images.len(), 1);
        assert_eq!(request.messages[0].images[0].media_type, "image/png");
        assert!(request.has_images());
    }

    #[test]
    fn renders_anthropic_response_shape() {
        let response = ChatResponse {
            content: "answer".to_string(),
            finish_reason: "stop".to_string(),
            usage: Usage {
                prompt_tokens: 7,
                completion_tokens: 3,
                cache_read_tokens: 0,
            },
        };
        let rendered = render_response("my-alias", "msg_1", &response);
        assert_eq!(rendered["type"], "message");
        assert_eq!(rendered["stop_reason"], "end_turn");
        assert_eq!(rendered["usage"]["input_tokens"], 7);
        assert_eq!(rendered["usage"]["output_tokens"], 3);
        assert_eq!(rendered["content"][0]["text"], "answer");
    }

    #[test]
    fn renders_anthropic_usage_excluding_cached_tokens() {
        let response = ChatResponse {
            content: "answer".to_string(),
            finish_reason: "stop".to_string(),
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 3,
                cache_read_tokens: 60,
            },
        };
        let rendered = render_response("m", "msg_2", &response);
        assert_eq!(rendered["usage"]["input_tokens"], 40);
        assert_eq!(rendered["usage"]["cache_read_input_tokens"], 60);
    }

    #[test]
    fn maps_stop_reasons() {
        assert_eq!(map_stop_reason("stop"), "end_turn");
        assert_eq!(map_stop_reason("length"), "max_tokens");
        assert_eq!(map_stop_reason("tool_calls"), "tool_use");
        assert_eq!(map_stop_reason("whatever"), "end_turn");
    }
}
