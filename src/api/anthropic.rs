use serde_json::{json, Value};

use crate::error::ApiError;
use crate::providers::{ChatMessage, ChatRequest, ChatResponse, ImagePart, ToolCall};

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
                tool_calls: Vec::new(),
                tool_call_id: None,
            }),
            Value::Array(blocks) => {
                messages.extend(block_messages(role, blocks)?);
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
        extra: serde_json::Map::new(),
        tools: parse_tools(&body["tools"]),
        tool_choice: parse_tool_choice(&body["tool_choice"]),
        stop: body["stop_sequences"].as_array().map(|seqs| {
            json!(seqs
                .iter()
                .map(|s| s.as_str().unwrap_or_default())
                .collect::<Vec<_>>())
        }),
        top_p: body["top_p"].as_f64(),
        top_k: body["top_k"].as_u64().map(|k| k as u32),
        // Effort and other output shaping travel in output_config; dropping
        // it here silently voids the client's /effort setting.
        output_config: body
            .get("output_config")
            .and_then(|v| v.as_object())
            .map(|_| body["output_config"].clone()),
    })
}

/// Converts Anthropic tool definitions to the OpenAI wire format the canonical
/// request carries. Tools already in OpenAI shape pass through untouched.
fn parse_tools(tools: &Value) -> Vec<Value> {
    tools
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .map(|tool| {
                    if tool.get("function").is_some() {
                        tool.clone()
                    } else {
                        json!({
                            "type": "function",
                            "function": {
                                "name": tool["name"],
                                "description": tool["description"].as_str().unwrap_or(""),
                                "parameters": if tool["input_schema"].is_object() {
                                    tool["input_schema"].clone()
                                } else {
                                    json!({})
                                },
                            }
                        })
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Maps the Anthropic tool_choice shape to the OpenAI wire format.
fn parse_tool_choice(choice: &Value) -> Option<Value> {
    match choice {
        Value::String(s) => match s.as_str() {
            "auto" => Some(json!("auto")),
            "none" => Some(json!("none")),
            "any" => Some(json!("required")),
            _ => None,
        },
        Value::Object(_) => match choice["type"].as_str() {
            Some("auto") => Some(json!("auto")),
            Some("none") => Some(json!("none")),
            Some("any") => Some(json!("required")),
            Some("tool") => Some(json!({
                "type": "function",
                "function": {"name": choice["name"]}
            })),
            _ => None,
        },
        _ => None,
    }
}

/// Converts one message's content blocks into canonical messages. Assistant
/// turns keep text, images and tool invocations in a single message; a user
/// turn becomes one user message per text run plus one tool message per
/// tool_result block, in encounter order.
fn block_messages(role: String, blocks: &[Value]) -> Result<Vec<ChatMessage>, ApiError> {
    if role == "assistant" {
        return Ok(vec![assistant_blocks(blocks)?]);
    }
    user_blocks(blocks)
}

fn assistant_blocks(blocks: &[Value]) -> Result<ChatMessage, ApiError> {
    let mut text_parts = Vec::new();
    let mut images = Vec::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => text_parts.push(block["text"].as_str().unwrap_or_default().to_string()),
            Some("image") => images.push(parse_image(block)?),
            Some("thinking") | Some("redacted_thinking") => {}
            Some("tool_use") => tool_calls.push(ToolCall {
                id: block["id"].as_str().unwrap_or_default().to_string(),
                name: block["name"].as_str().unwrap_or_default().to_string(),
                arguments: if block["input"].is_object() {
                    block["input"].to_string()
                } else {
                    "{}".to_string()
                },
            }),
            Some(other) => {
                return Err(ApiError::bad_request(format!(
                    "content block '{other}' is not supported yet"
                )))
            }
            None => return Err(ApiError::bad_request("content block is missing a type")),
        }
    }
    Ok(ChatMessage {
        role: "assistant".to_string(),
        content: text_parts.join("\n"),
        images,
        cache_control: cache_marker(blocks),
        tool_calls,
        tool_call_id: None,
    })
}

fn user_blocks(blocks: &[Value]) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::new();
    let mut text_parts = Vec::new();
    let mut images = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("tool_result") => {
                if !text_parts.is_empty() || !images.is_empty() {
                    out.push(ChatMessage {
                        role: "user".to_string(),
                        content: text_parts.join("\n"),
                        images: std::mem::take(&mut images),
                        cache_control: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                    });
                    text_parts.clear();
                }
                out.push(ChatMessage {
                    role: "tool".to_string(),
                    content: tool_result_text(&block["content"]),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(
                        block["tool_use_id"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                    ),
                });
            }
            Some("text") => text_parts.push(block["text"].as_str().unwrap_or_default().to_string()),
            Some("image") => images.push(parse_image(block)?),
            Some("thinking") | Some("redacted_thinking") => {}
            Some(other) => {
                return Err(ApiError::bad_request(format!(
                    "content block '{other}' is not supported yet"
                )))
            }
            None => return Err(ApiError::bad_request("content block is missing a type")),
        }
    }
    if !text_parts.is_empty() || !images.is_empty() {
        out.push(ChatMessage {
            role: "user".to_string(),
            content: text_parts.join("\n"),
            images,
            cache_control: cache_marker(blocks),
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }
    Ok(out)
}

/// Extracts a tool result's text: the content field is a plain string or an
/// array of text blocks.
fn tool_result_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn parse_image(block: &Value) -> Result<ImagePart, ApiError> {
    let source = &block["source"];
    match source["type"].as_str() {
        Some("base64") => Ok(ImagePart {
            media_type: source["media_type"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            data: source["data"].as_str().unwrap_or_default().to_string(),
            url: None,
        }),
        Some("url") => Ok(ImagePart {
            media_type: String::new(),
            data: String::new(),
            url: Some(source["url"].as_str().unwrap_or_default().to_string()),
        }),
        _ => Err(ApiError::bad_request("image source must be base64 or url")),
    }
}

fn system_message(text: String, cache_control: Option<Value>) -> ChatMessage {
    ChatMessage {
        role: "system".to_string(),
        content: text,
        images: Vec::new(),
        cache_control,
        tool_calls: Vec::new(),
        tool_call_id: None,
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
    let mut content = Vec::new();
    if !response.content.is_empty() {
        content.push(json!({"type": "text", "text": response.content}));
    }
    for call in &response.tool_calls {
        content.push(json!({
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": serde_json::from_str::<Value>(&call.arguments).unwrap_or(json!({})),
        }));
    }
    let stop_reason = if response.tool_calls.is_empty() {
        map_stop_reason(&response.finish_reason)
    } else {
        "tool_use"
    };
    json!({
        "id": request_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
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
            tool_calls: Vec::new(),
            logprobs: None,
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
            tool_calls: Vec::new(),
            logprobs: None,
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

    #[test]
    fn parses_anthropic_tools_to_openai_format() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "tools": [
                {
                    "name": "get_weather",
                    "description": "weather lookup",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            ],
            "messages": [{"role": "user", "content": "cuaca?"}]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(request.tools.len(), 1);
        assert_eq!(request.tools[0]["type"], "function");
        assert_eq!(request.tools[0]["function"]["name"], "get_weather");
        assert_eq!(
            request.tools[0]["function"]["parameters"]["properties"]["city"]["type"],
            "string"
        );
        assert_eq!(
            request.tool_choice.as_ref().unwrap()["function"]["name"],
            "get_weather"
        );
    }

    #[test]
    fn parses_tool_use_and_tool_result_blocks() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "cuaca di Jayapura?"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "cek dulu"},
                    {"type": "tool_use", "id": "call_9", "name": "get_weather",
                     "input": {"city": "Jayapura"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_9", "content": "28 celcius"},
                    {"type": "text", "text": "terima kasih"}
                ]}
            ]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(request.messages.len(), 4);

        // assistant: text + tool call kept in one canonical message
        let assistant = &request.messages[1];
        assert_eq!(assistant.role, "assistant");
        assert_eq!(assistant.content, "cek dulu");
        assert_eq!(assistant.tool_calls.len(), 1);
        assert_eq!(assistant.tool_calls[0].id, "call_9");
        assert_eq!(assistant.tool_calls[0].name, "get_weather");
        assert_eq!(assistant.tool_calls[0].arguments, "{\"city\":\"Jayapura\"}");

        // tool_result becomes an OpenAI-style tool message; trailing user text
        // stays a user message
        let tool = &request.messages[2];
        assert_eq!(tool.role, "tool");
        assert_eq!(tool.content, "28 celcius");
        assert_eq!(tool.tool_call_id.as_deref(), Some("call_9"));
        let user = &request.messages[3];
        assert_eq!(user.role, "user");
        assert_eq!(user.content, "terima kasih");
    }

    #[test]
    fn parses_sampling_and_stop_fields() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "top_p": 0.85,
            "top_k": 40,
            "stop_sequences": ["SELESAI", "BERHENTI"],
            "messages": [{"role": "user", "content": "halo"}]
        });
        let request = parse_request(&body).unwrap();
        assert_eq!(request.top_p, Some(0.85));
        assert_eq!(request.top_k, Some(40));
        assert_eq!(request.stop, Some(json!(["SELESAI", "BERHENTI"])));

        // Absent fields stay None so upstreams get no null sampling fields.
        let minimal = json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "halo"}]
        });
        let request = parse_request(&minimal).unwrap();
        assert!(request.top_p.is_none());
        assert!(request.top_k.is_none());
        assert!(request.stop.is_none());
    }

    #[test]
    fn renders_tool_use_response() {
        let response = ChatResponse {
            content: "cek cuaca".to_string(),
            logprobs: None,
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
                arguments: "{\"city\":\"Jayapura\"}".to_string(),
            }],
            finish_reason: "tool_calls".to_string(),
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                cache_read_tokens: 0,
            },
        };
        let rendered = render_response("m", "msg_3", &response);
        assert_eq!(rendered["stop_reason"], "tool_use");
        assert_eq!(rendered["content"][0]["type"], "text");
        assert_eq!(rendered["content"][0]["text"], "cek cuaca");
        assert_eq!(rendered["content"][1]["type"], "tool_use");
        assert_eq!(rendered["content"][1]["id"], "call_1");
        assert_eq!(rendered["content"][1]["name"], "get_weather");
        assert_eq!(rendered["content"][1]["input"]["city"], "Jayapura");
    }

    #[test]
    fn parses_output_config_effort() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let request = parse_request(&body).unwrap();
        let config = request
            .output_config
            .expect("output_config must be preserved");
        assert_eq!(config["effort"], "high");
    }

    #[test]
    fn parses_output_config_absent_as_none() {
        let body = json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let request = parse_request(&body).unwrap();
        assert!(request.output_config.is_none());
    }
}
