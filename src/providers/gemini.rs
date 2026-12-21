use futures_util::Stream;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::pin::Pin;

use super::sse::SseDecoder;
use super::{CanonicalEvent, ChatRequest, ChatResponse, ProviderError, Usage};

/// Calls the Gemini `generateContent` API (non-streaming). `base_url` must
/// point to the API root, e.g. `https://generativelanguage.googleapis.com/v1beta`.
pub async fn chat(
    http: &reqwest::Client,
    relay_pool: Option<&str>,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    attempt: usize,
) -> Result<ChatResponse, ProviderError> {
    let call = super::upstream_call(
        relay_pool,
        base_url,
        &format!("/models/{}:generateContent", request.model),
        attempt,
    );
    let builder = super::apply_relay_headers(
        http.post(&call.url).header("x-goog-api-key", api_key),
        &call.relay_headers,
    );
    let response = builder
        .json(&build_body(request))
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

/// Opens a Gemini `streamGenerateContent` SSE call and returns canonical events.
pub async fn chat_stream(
    http: &reqwest::Client,
    relay_pool: Option<&str>,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    attempt: usize,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    let call = super::upstream_call(
        relay_pool,
        base_url,
        &format!("/models/{}:streamGenerateContent?alt=sse", request.model),
        attempt,
    );
    let builder = super::apply_relay_headers(
        http.post(&call.url).header("x-goog-api-key", api_key),
        &call.relay_headers,
    );
    let response = builder
        .json(&build_body(request))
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

/// Builds a Gemini request body from the canonical form. Assistant messages
/// map to the `model` role and system messages move to `systemInstruction`.
pub fn build_body(request: &ChatRequest) -> Value {
    let system: String = request
        .messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let contents: Vec<Value> = request
        .messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| {
            let role = if m.role == "assistant" {
                "model"
            } else {
                &m.role
            };
            let mut parts = Vec::new();
            for image in &m.images {
                if let Some(url) = &image.url {
                    parts.push(json!({"file_data": {"file_uri": url}}));
                } else {
                    parts.push(json!({
                        "inline_data": {"mime_type": image.media_type, "data": image.data}
                    }));
                }
            }
            parts.push(json!({"text": m.content}));
            json!({"role": role, "parts": parts})
        })
        .collect();

    let mut body = json!({"contents": contents});
    if !system.is_empty() {
        body["systemInstruction"] = json!({"parts": [{"text": system}]});
    }

    let mut generation_config = json!({});
    if let Some(max_tokens) = request.max_tokens {
        generation_config["maxOutputTokens"] = json!(max_tokens);
    }
    if let Some(temperature) = request.temperature {
        generation_config["temperature"] = json!(temperature);
    }
    if let Some(top_p) = request.top_p {
        generation_config["topP"] = json!(top_p);
    }
    if let Some(top_k) = request.top_k {
        generation_config["topK"] = json!(top_k);
    }
    if let Some(stop) = &request.stop {
        generation_config["stopSequences"] = match stop {
            Value::Array(seq) => json!(seq),
            Value::String(s) => json!([s]),
            other => json!([other]),
        };
    }
    if generation_config
        .as_object()
        .map(|o| !o.is_empty())
        .unwrap_or(false)
    {
        body["generationConfig"] = generation_config;
    }
    body
}

pub fn parse_response(text: &str) -> Result<ChatResponse, ProviderError> {
    let value: Value = serde_json::from_str(text)
        .map_err(|e| ProviderError::Network(format!("invalid JSON from upstream: {e}")))?;
    if value["error"].is_object() {
        return Err(ProviderError::Http {
            status: 502,
            message: summarize_error(text),
        });
    }
    let content = value["candidates"][0]["content"]["parts"]
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    let finish_reason = map_finish_reason(
        value["candidates"][0]["finishReason"]
            .as_str()
            .unwrap_or("STOP"),
    );
    Ok(ChatResponse {
        content,
        tool_calls: Vec::new(),
        logprobs: None,
        finish_reason: finish_reason.to_string(),
        usage: parse_usage(&value["usageMetadata"]),
    })
}

fn parse_usage(value: &Value) -> Usage {
    Usage {
        prompt_tokens: value["promptTokenCount"].as_u64().unwrap_or(0),
        completion_tokens: value["candidatesTokenCount"].as_u64().unwrap_or(0),
        cache_read_tokens: value["cachedContentTokenCount"].as_u64().unwrap_or(0),
    }
}

pub(crate) fn map_finish_reason(reason: &str) -> &'static str {
    match reason {
        "MAX_TOKENS" => "length",
        "SAFETY" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" => "content_filter",
        _ => "stop",
    }
}

fn event_stream(
    response: reqwest::Response,
) -> impl Stream<Item = Result<CanonicalEvent, ProviderError>> {
    let mut bytes = response.bytes_stream();
    let mut decoder = SseDecoder::new();
    let mut prompt_tokens: u64 = 0;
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
                if let Some(parts) = value["candidates"][0]["content"]["parts"].as_array() {
                    for part in parts {
                        if let Some(text) = part["text"].as_str() {
                            if !text.is_empty() {
                                yield Ok(CanonicalEvent::Delta { content: text.to_string() });
                            }
                        }
                    }
                }
                if let Some(reason) = value["candidates"][0]["finishReason"].as_str() {
                    stop_reason = map_finish_reason(reason).to_string();
                }
                if value["usageMetadata"].is_object() {
                    prompt_tokens = value["usageMetadata"]["promptTokenCount"].as_u64().unwrap_or(prompt_tokens);
                    completion_tokens = value["usageMetadata"]["candidatesTokenCount"].as_u64().unwrap_or(completion_tokens);
                    cache_read_tokens = value["usageMetadata"]["cachedContentTokenCount"].as_u64().unwrap_or(cache_read_tokens);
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
                            prompt_tokens,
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
    fn build_body_forwards_top_p_top_k_stop() {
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
        let body = build_body(&request);
        assert_eq!(body["generationConfig"]["topP"], 0.9);
        assert_eq!(body["generationConfig"]["topK"], 40);
        assert_eq!(
            body["generationConfig"]["stopSequences"],
            serde_json::json!(["SELESAI"])
        );
    }

    use super::*;
    use crate::providers::ChatMessage;

    fn request() -> ChatRequest {
        ChatRequest {
            model: "gemini-2.0-flash".to_string(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: "be terse".to_string(),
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
                ChatMessage {
                    role: "assistant".to_string(),
                    content: "hi".to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: "bye".to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ],
            stream: false,
            max_tokens: Some(256),
            temperature: Some(0.2),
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
    fn body_maps_roles_and_system() {
        let body = build_body(&request());
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be terse");
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[2]["role"], "user");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 256);
        let temperature = body["generationConfig"]["temperature"].as_f64().unwrap();
        assert!((temperature - 0.2).abs() < 1e-6);
    }

    #[test]
    fn body_omits_empty_generation_config() {
        let mut req = request();
        req.max_tokens = None;
        req.temperature = None;
        assert!(build_body(&req)["generationConfig"].is_null());
    }

    #[test]
    fn body_renders_images_as_parts() {
        let mut req = request();
        req.messages[1].images.push(super::super::ImagePart {
            media_type: "image/png".to_string(),
            data: "aGk=".to_string(),
            url: None,
        });
        let body = build_body(&req);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["inline_data"]["mime_type"], "image/png");
        assert_eq!(parts[0]["inline_data"]["data"], "aGk=");
        assert_eq!(parts[1]["text"], "hello");

        req.messages[1].images[0] = super::super::ImagePart {
            media_type: String::new(),
            data: String::new(),
            url: Some("https://example.test/cat.png".to_string()),
        };
        let body = build_body(&req);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(
            parts[0]["file_data"]["file_uri"],
            "https://example.test/cat.png"
        );
    }

    #[test]
    fn parses_response_with_parts() {
        let text = json!({
            "candidates": [{
                "content": {"parts": [{"text": "par"}, {"text": "tial"}]},
                "finishReason": "MAX_TOKENS"
            }],
            "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 5}
        })
        .to_string();
        let response = parse_response(&text).unwrap();
        assert_eq!(response.content, "partial");
        assert_eq!(response.finish_reason, "length");
        assert_eq!(response.usage.prompt_tokens, 8);
        assert_eq!(response.usage.completion_tokens, 5);
    }

    #[test]
    fn maps_finish_reasons() {
        assert_eq!(map_finish_reason("STOP"), "stop");
        assert_eq!(map_finish_reason("MAX_TOKENS"), "length");
        assert_eq!(map_finish_reason("SAFETY"), "content_filter");
        assert_eq!(map_finish_reason("OTHER"), "stop");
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
    async fn streams_deltas_and_finish_with_last_usage() {
        let events = collect_events(&[
            b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"He\"}]}}],\"usageMetadata\":{\"promptTokenCount\":4,\"candidatesTokenCount\":1}}\n\n",
            b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"llo\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":4,\"candidatesTokenCount\":3}}\n\n",
        ])
        .await;

        let contents: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                CanonicalEvent::Delta { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(contents, vec!["He", "llo"]);

        match &events[events.len() - 1] {
            CanonicalEvent::Finish {
                finish_reason,
                usage,
                ..
            } => {
                assert_eq!(finish_reason, "stop");
                let usage = usage.as_ref().unwrap();
                assert_eq!(usage.prompt_tokens, 4);
                assert_eq!(usage.completion_tokens, 3);
            }
            other => panic!("expected Finish, got {other:?}"),
        }
    }
}
