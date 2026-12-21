use futures_util::Stream;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::pin::Pin;

use super::sse::SseDecoder;
use super::{CanonicalEvent, ChatRequest, ChatResponse, ProviderError, Usage};

const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Calls the Anthropic Messages API (non-streaming). `base_url` must point to
/// the API root, e.g. `https://api.anthropic.com`.
pub async fn chat(
    http: &reqwest::Client,
    relay_pool: Option<&str>,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    attempt: usize,
) -> Result<ChatResponse, ProviderError> {
    let call = super::upstream_call(relay_pool, base_url, "/v1/messages", attempt);
    let builder = super::apply_relay_headers(
        http.post(&call.url)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01"),
        &call.relay_headers,
    );
    let response = builder
        .json(&build_body(request, false))
        .send()
        .await
        .map_err(map_reqwest_error)?;

    let status = response.status().as_u16();
    let text = response
        .text()
        .await
        .map_err(|e| ProviderError::Network(e.to_string()))?;
    if !(200..300).contains(&status) {
        return Err(ProviderError::Http {
            status,
            message: summarize_error(&text),
        });
    }
    parse_response(&text)
}

/// Opens a streaming Anthropic Messages call and returns canonical events.
/// Dropping the returned stream drops the upstream request.
pub async fn chat_stream(
    http: &reqwest::Client,
    relay_pool: Option<&str>,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    attempt: usize,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    let call = super::upstream_call(relay_pool, base_url, "/v1/messages", attempt);
    let builder = super::apply_relay_headers(
        http.post(&call.url)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01"),
        &call.relay_headers,
    );
    let response = builder
        .json(&build_body(request, true))
        .send()
        .await
        .map_err(map_reqwest_error)?;

    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        let text = response.text().await.unwrap_or_default();
        return Err(ProviderError::Http {
            status,
            message: summarize_error(&text),
        });
    }
    Ok(Box::pin(event_stream(response)))
}

/// Builds an Anthropic request body from the canonical form. System messages
/// move to the top-level `system` field; a message carrying `cache_control`
/// is emitted as a text block with the marker attached (prompt caching, D5).
/// Images become `image` source blocks ahead of the text block.
pub fn build_body(request: &ChatRequest, stream: bool) -> Value {
    let system_messages: Vec<&super::ChatMessage> = request
        .messages
        .iter()
        .filter(|m| m.role == "system")
        .collect();
    let messages: Vec<Value> = request
        .messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| {
            let mut blocks = Vec::new();
            for image in &m.images {
                if let Some(url) = &image.url {
                    blocks.push(json!({
                        "type": "image",
                        "source": {"type": "url", "url": url}
                    }));
                } else {
                    blocks.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image.media_type,
                            "data": image.data
                        }
                    }));
                }
            }
            let text_block = match &m.cache_control {
                Some(marker) => json!({"type": "text", "text": m.content, "cache_control": marker}),
                None => json!({"type": "text", "text": m.content}),
            };
            blocks.push(text_block);
            let content = if m.images.is_empty() && m.cache_control.is_none() {
                json!(m.content)
            } else {
                json!(blocks)
            };
            json!({"role": m.role, "content": content})
        })
        .collect();

    let mut body = json!({
        "model": request.model,
        "max_tokens": request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        "messages": messages,
        "stream": stream,
    });

    let system_text = system_messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    if !system_text.is_empty() {
        body["system"] = match system_messages
            .iter()
            .find_map(|m| m.cache_control.as_ref())
        {
            Some(marker) => json!([{"type": "text", "text": system_text, "cache_control": marker}]),
            None => json!(system_text),
        };
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(stop) = &request.stop {
        // Canonical stop is an array (from Anthropic stop_sequences or an
        // OpenAI stop value normalized by the client endpoint).
        body["stop_sequences"] = match stop {
            Value::Array(seq) => json!(seq),
            Value::String(s) => json!([s]),
            other => json!([other]),
        };
    }
    if let Some(top_p) = request.top_p {
        body["top_p"] = json!(top_p);
    }
    if let Some(top_k) = request.top_k {
        body["top_k"] = json!(top_k);
    }
    // Anthropic upstreams receive the client's output_config (effort) as-is.
    if let Some(output_config) = &request.output_config {
        body["output_config"] = output_config.clone();
    }
    body
}

pub fn parse_response(text: &str) -> Result<ChatResponse, ProviderError> {
    let value: Value = serde_json::from_str(text)
        .map_err(|e| ProviderError::Network(format!("invalid JSON from upstream: {e}")))?;
    if value["type"] == "error" {
        return Err(ProviderError::Http {
            status: 502,
            message: summarize_error(text),
        });
    }
    let content = value["content"]
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .filter_map(|b| b["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    let finish_reason = map_stop_reason(value["stop_reason"].as_str().unwrap_or("end_turn"));
    Ok(ChatResponse {
        content,
        tool_calls: Vec::new(),
        logprobs: None,
        finish_reason: finish_reason.to_string(),
        usage: parse_usage(&value["usage"]),
    })
}

fn parse_usage(value: &Value) -> Usage {
    let cache_read_tokens = value["cache_read_input_tokens"].as_u64().unwrap_or(0);
    Usage {
        // Anthropic reports input_tokens excluding cached reads; the gateway's
        // canonical semantics include them (like OpenAI), so add them back.
        prompt_tokens: value["input_tokens"].as_u64().unwrap_or(0) + cache_read_tokens,
        completion_tokens: value["output_tokens"].as_u64().unwrap_or(0),
        cache_read_tokens,
    }
}

pub(crate) fn map_stop_reason(reason: &str) -> &'static str {
    match reason {
        "max_tokens" => "length",
        "tool_use" => "tool_calls",
        _ => "stop",
    }
}

fn event_stream(
    response: reqwest::Response,
) -> impl Stream<Item = Result<CanonicalEvent, ProviderError>> {
    let mut bytes = response.bytes_stream();
    let mut decoder = SseDecoder::new();
    let mut input_tokens: u64 = 0;
    let mut completion_tokens: u64 = 0;
    let mut cache_read_tokens: u64 = 0;
    let mut stop_reason = "stop".to_string();

    async_stream::stream! {
        loop {
            if let Some(data) = decoder.next_data() {
                let Ok(value) = serde_json::from_str::<Value>(&data) else {
                    yield Err(ProviderError::Network("invalid JSON from upstream".to_string()));
                    break;
                };
                match value["type"].as_str() {
                    Some("content_block_delta") => {
                        if let Some(text) = value["delta"]["text"].as_str() {
                            if !text.is_empty() {
                                yield Ok(CanonicalEvent::Delta { content: text.to_string() });
                            }
                        }
                        if let Some(thinking) = value["delta"]["thinking"].as_str() {
                            if !thinking.is_empty() {
                                yield Ok(CanonicalEvent::Reasoning { content: thinking.to_string() });
                            }
                        }
                    }
                    Some("message_start") => {
                        let usage = &value["message"]["usage"];
                        input_tokens = usage["input_tokens"].as_u64().unwrap_or(0);
                        cache_read_tokens = usage["cache_read_input_tokens"].as_u64().unwrap_or(0);
                    }
                    Some("message_delta") => {
                        if let Some(reason) = value["delta"]["stop_reason"].as_str() {
                            stop_reason = map_stop_reason(reason).to_string();
                        }
                        completion_tokens = value["usage"]["output_tokens"].as_u64().unwrap_or(completion_tokens);
                        cache_read_tokens = value["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(cache_read_tokens);
                    }
                    Some("message_stop") => {
                        yield Ok(CanonicalEvent::Finish {
                            finish_reason: stop_reason.clone(),
                            usage: Some(Usage {
                                prompt_tokens: input_tokens + cache_read_tokens,
                                completion_tokens,
                                cache_read_tokens,
                            }),
                         logprobs: None,
                    });
                        break;
                    }
                    Some("error") => {
                        yield Err(ProviderError::Http {
                            status: 502,
                            message: value["error"]["message"].as_str().unwrap_or("upstream error").to_string(),
                        });
                        break;
                    }
                    _ => {}
                }
                continue;
            }

            match bytes.next().await {
                Some(Ok(chunk)) => decoder.push(&chunk),
                Some(Err(e)) => {
                    yield Err(ProviderError::Network(e.to_string()));
                    break;
                }
                None => {
                    yield Ok(CanonicalEvent::Finish {
                        finish_reason: stop_reason.clone(),
                        usage: Some(Usage {
                            prompt_tokens: input_tokens + cache_read_tokens,
                            completion_tokens,
                            cache_read_tokens,
                        }),
                     logprobs: None,
                    });
                    break;
                }
            }
        }
    }
}

fn map_reqwest_error(error: reqwest::Error) -> ProviderError {
    if error.is_timeout() {
        ProviderError::Timeout
    } else {
        ProviderError::Network(error.to_string())
    }
}

fn summarize_error(text: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        if let Some(message) = value["error"]["message"].as_str() {
            return message.to_string();
        }
    }
    text.chars().take(300).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn build_body_forwards_stop_top_p_top_k() {
        let request = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                images: Vec::new(),
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: Some(64),
            temperature: None,
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            stop: Some(serde_json::json!(["SELESAI"])),
            top_p: Some(0.9),
            top_k: Some(40),
            ..Default::default()
        };
        let body = build_body(&request, false);
        assert_eq!(body["stop_sequences"], serde_json::json!(["SELESAI"]));
        assert_eq!(body["top_p"], 0.9);
        assert_eq!(body["top_k"], 40);
    }

    use super::*;
    use crate::providers::ChatMessage;

    fn request() -> ChatRequest {
        ChatRequest {
            model: "claude-sonnet".to_string(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: "be nice".to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: "hello".to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ],
            stream: false,
            max_tokens: None,
            temperature: Some(0.5),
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
    fn body_moves_system_to_top_level() {
        let body = build_body(&request(), false);
        assert_eq!(body["system"], "be nice");
        assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
        assert_eq!(body["stream"], false);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "hello");
        assert_eq!(body["temperature"], 0.5);
    }

    #[test]
    fn body_ignores_openai_style_extras() {
        let mut request = request();
        request.extra.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"enable_thinking": true}),
        );
        let body = build_body(&request, false);
        assert!(body.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn body_uses_explicit_max_tokens() {
        let mut req = request();
        req.max_tokens = Some(128);
        assert_eq!(build_body(&req, false)["max_tokens"], 128);
    }

    #[test]
    fn parses_response_with_block_content() {
        let text = json!({
            "content": [
                {"type": "text", "text": "par"},
                {"type": "text", "text": "tial"}
            ],
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 11, "output_tokens": 4}
        })
        .to_string();
        let response = parse_response(&text).unwrap();
        assert_eq!(response.content, "partial");
        assert_eq!(response.finish_reason, "length");
        assert_eq!(response.usage.prompt_tokens, 11);
        assert_eq!(response.usage.completion_tokens, 4);
    }

    #[test]
    fn parse_usage_includes_cached_tokens_in_prompt() {
        let usage = parse_usage(&json!({
            "input_tokens": 40,
            "output_tokens": 4,
            "cache_read_input_tokens": 60
        }));
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.cache_read_tokens, 60);
        assert_eq!(usage.completion_tokens, 4);
    }

    #[test]
    fn error_payload_maps_to_http_error() {
        let text = json!({"type": "error", "error": {"message": "overloaded"}}).to_string();
        match parse_response(&text) {
            Err(ProviderError::Http { status, message }) => {
                assert_eq!(status, 502);
                assert_eq!(message, "overloaded");
            }
            other => panic!("expected Http error, got {other:?}"),
        }
    }

    #[test]
    fn build_body_renders_images_as_source_blocks() {
        let request = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "describe".to_string(),
                images: vec![
                    super::super::ImagePart {
                        media_type: "image/png".to_string(),
                        data: "aGk=".to_string(),
                        url: None,
                    },
                    super::super::ImagePart {
                        media_type: String::new(),
                        data: String::new(),
                        url: Some("https://example.test/cat.png".to_string()),
                    },
                ],
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: Some(64),
            temperature: None,
            stop: None,
            top_p: None,
            top_k: None,
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            ..Default::default()
        };

        let body = build_body(&request, false);
        let content = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "image");
        assert_eq!(content[0]["source"]["type"], "base64");
        assert_eq!(content[0]["source"]["media_type"], "image/png");
        assert_eq!(content[1]["source"]["type"], "url");
        assert_eq!(content[2]["type"], "text");
        assert_eq!(content[2]["text"], "describe");
    }

    #[test]
    fn build_body_keeps_plain_text_shape_without_images() {
        let request = ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                images: Vec::new(),
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: Some(64),
            temperature: None,
            stop: None,
            top_p: None,
            top_k: None,
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            ..Default::default()
        };
        let body = build_body(&request, false);
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    async fn collect_events(chunks: &[&[u8]]) -> Vec<CanonicalEvent> {
        let mut body = Vec::new();
        for chunk in chunks {
            body.extend_from_slice(chunk);
        }
        let response = http::Response::builder().status(200).body(body).unwrap();
        let mut stream = Box::pin(event_stream(reqwest::Response::from(response)));
        let mut events = Vec::new();
        while let Some(item) = stream.next().await {
            events.push(item.expect("no provider error expected"));
        }
        events
    }

    #[tokio::test]
    async fn streams_deltas_and_finish_with_usage() {
        let events = collect_events(&[
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9}}}\n\n",
            b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" there\"}}\n\n",
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n",
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        ])
        .await;

        let contents: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                CanonicalEvent::Delta { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(contents, vec!["Hi", " there"]);

        match &events[events.len() - 1] {
            CanonicalEvent::Finish {
                finish_reason,
                usage,
                ..
            } => {
                assert_eq!(finish_reason, "stop");
                let usage = usage.as_ref().unwrap();
                assert_eq!(usage.prompt_tokens, 9);
                assert_eq!(usage.completion_tokens, 3);
            }
            other => panic!("expected Finish, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn thinking_deltas_become_reasoning_events() {
        let events = collect_events(&[
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"pondering\"}}\n\n",
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        ])
        .await;

        let reasoning: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                CanonicalEvent::Reasoning { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, vec!["pondering"]);
        assert!(events
            .iter()
            .any(|e| matches!(e, CanonicalEvent::Delta { content } if content == "Hi")));
    }

    #[test]
    fn build_body_emits_output_config_verbatim() {
        let mut request = request();
        request.output_config = Some(json!({"effort": "high"}));
        let body = build_body(&request, false);
        assert_eq!(body["output_config"]["effort"], "high");
    }

    #[test]
    fn build_body_without_output_config_omits_the_field() {
        let request = request();
        let body = build_body(&request, false);
        assert!(body.get("output_config").is_none());
    }
}
