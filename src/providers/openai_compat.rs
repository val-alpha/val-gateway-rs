use futures_util::Stream;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::pin::Pin;

use super::sse::SseDecoder;
use super::{CanonicalEvent, ChatRequest, ChatResponse, ProviderError, ToolCall, Usage};

/// Calls an OpenAI-compatible upstream (`POST {base_url}/chat/completions`, non-streaming).
pub async fn chat(
    http: &reqwest::Client,
    relay_pool: Option<&str>,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    attempt: usize,
) -> Result<ChatResponse, ProviderError> {
    let call = super::upstream_call(relay_pool, base_url, "/chat/completions", attempt);
    let body = build_body(request, false);

    let request = super::apply_relay_headers(
        http.post(&call.url).bearer_auth(api_key),
        &call.relay_headers,
    );
    let response = request
        .json(&body)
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

/// Builds an OpenAI-shaped body. Cache markers are deliberately dropped:
/// OpenAI prompt caching is automatic and prefix-based (D5). Provider-specific
/// `extra` fields detected in the client request are forwarded verbatim;
/// managed fields always win because extras never contain them by construction.
/// Messages with images get a multimodal content-part array; text-only
/// messages keep the plain string shape.
pub fn build_body(request: &ChatRequest, stream: bool) -> Value {
    let messages: Vec<Value> = request
        .messages
        .iter()
        .map(|m| {
            let content = if m.images.is_empty() {
                json!(m.content)
            } else {
                let mut parts = vec![json!({"type": "text", "text": m.content})];
                for image in &m.images {
                    parts.push(json!({"type": "image_url", "image_url": {"url": image.uri()}}));
                }
                json!(parts)
            };
            let mut message = json!({"role": m.role, "content": content});
            let object = message.as_object_mut().expect("message is a json object");
            if !m.tool_calls.is_empty() {
                object.insert(
                    "tool_calls".to_string(),
                    json!(m
                        .tool_calls
                        .iter()
                        .map(|call| json!({
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments}
                        }))
                        .collect::<Vec<_>>()),
                );
            }
            if let Some(id) = &m.tool_call_id {
                object.insert("tool_call_id".to_string(), json!(id));
            }
            message
        })
        .collect();
    let mut body = json!({
        "model": request.model,
        "messages": messages,
        "stream": stream,
    });
    let object = body.as_object_mut().expect("body is a json object");
    // Optional sampling fields are sent only when the client provided them;
    // explicit nulls confuse some OpenAI-compatible upstreams.
    if let Some(max_tokens) = request.max_tokens {
        object.insert("max_tokens".to_string(), json!(max_tokens));
    }
    if let Some(temperature) = request.temperature {
        object.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(stop) = &request.stop {
        object.insert("stop".to_string(), stop.clone());
    }
    if let Some(top_p) = request.top_p {
        object.insert("top_p".to_string(), json!(top_p));
    }
    if !request.tools.is_empty() {
        object.insert("tools".to_string(), json!(request.tools));
    }
    if let Some(choice) = &request.tool_choice {
        object.insert("tool_choice".to_string(), choice.clone());
    }
    // Anthropic clients send effort as output_config.effort; OpenAI-shaped
    // upstreams expect the same level under `reasoning_effort`. Other
    // output_config keys are Anthropic-specific and dropped here.
    if let Some(effort) = request
        .output_config
        .as_ref()
        .and_then(|c| c.get("effort"))
        .and_then(|e| e.as_str())
    {
        object.insert("reasoning_effort".to_string(), json!(effort));
    }
    // Streaming upstreams omit usage unless explicitly asked (OpenAI wire
    // format), which would leave stream request logs without token counts.
    // A client-provided stream_options in extra wins, as for every extra
    // field.
    if stream && !request.extra.contains_key("stream_options") {
        object.insert("stream_options".to_string(), json!({"include_usage": true}));
    }
    for (key, value) in &request.extra {
        object.insert(key.clone(), value.clone());
    }
    body
}

pub fn parse_response(text: &str) -> Result<ChatResponse, ProviderError> {
    let value: Value = serde_json::from_str(text)
        .map_err(|e| ProviderError::Network(format!("invalid JSON from upstream: {e}")))?;

    let content = value["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let finish_reason = value["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or("stop")
        .to_string();
    let usage = Usage {
        prompt_tokens: value["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
        completion_tokens: value["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        cache_read_tokens: value["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0),
    };

    let tool_calls: Vec<ToolCall> = value["choices"][0]["message"]["tool_calls"]
        .as_array()
        .map(|calls| {
            calls
                .iter()
                .map(|call| ToolCall {
                    id: call["id"].as_str().unwrap_or_default().to_string(),
                    name: call["function"]["name"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                    arguments: call["function"]["arguments"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(ChatResponse {
        content,
        tool_calls,
        logprobs: value["choices"][0]["logprobs"]
            .as_object()
            .map(|_| value["choices"][0]["logprobs"].clone()),
        finish_reason,
        usage,
    })
}

/// Opens a streaming call to an OpenAI-compatible upstream and returns a
/// canonical event stream. Dropping the returned stream drops the upstream
/// request, which is how client disconnects propagate (D14a).
pub async fn chat_stream(
    http: &reqwest::Client,
    relay_pool: Option<&str>,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    attempt: usize,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    let call = super::upstream_call(relay_pool, base_url, "/chat/completions", attempt);
    let body = build_body(request, true);

    let request = super::apply_relay_headers(
        http.post(&call.url).bearer_auth(api_key),
        &call.relay_headers,
    );
    let response = request
        .json(&body)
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

fn event_stream(
    response: reqwest::Response,
) -> impl Stream<Item = Result<CanonicalEvent, ProviderError>> {
    let mut bytes = response.bytes_stream();
    let mut decoder = SseDecoder::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Usage> = None;
    // Last non-null choice logprobs object, for clients that requested
    // `logprobs`; attached to Finish and passed through verbatim.
    let mut logprobs: Option<Value> = None;

    async_stream::stream! {
        loop {
            if let Some(data) = decoder.next_data() {
                if data == "[DONE]" {
                    yield Ok(CanonicalEvent::Finish {
                        finish_reason: finish_reason.take().unwrap_or_else(|| "stop".to_string()),
                        usage: usage.take(),
                        logprobs: logprobs.take(),
                    });
                    break;
                }
                match serde_json::from_str::<Value>(&data) {
                    Ok(value) => {
                        if let Some(content) = value["choices"][0]["delta"]["content"].as_str() {
                            if !content.is_empty() {
                                yield Ok(CanonicalEvent::Delta { content: content.to_string() });
                            }
                        }
                        if let Some(reasoning) =
                            value["choices"][0]["delta"]["reasoning_content"].as_str()
                        {
                            if !reasoning.is_empty() {
                                yield Ok(CanonicalEvent::Reasoning { content: reasoning.to_string() });
                            }
                        }
                        if let Some(deltas) =
                            value["choices"][0]["delta"]["tool_calls"].as_array()
                        {
                            for delta in deltas {
                                yield Ok(CanonicalEvent::ToolCallDelta {
                                    index: delta["index"].as_u64().unwrap_or(0) as usize,
                                    id: delta["id"].as_str().map(|s| s.to_string()),
                                    name: delta["function"]["name"]
                                        .as_str()
                                        .map(|s| s.to_string()),
                                    arguments: delta["function"]["arguments"]
                                        .as_str()
                                        .unwrap_or_default()
                                        .to_string(),
                                });
                            }
                        }
                        if let Some(reason) = value["choices"][0]["finish_reason"].as_str() {
                            finish_reason.get_or_insert_with(|| reason.to_string());
                        }
                        if value["choices"][0]["logprobs"].is_object() {
                            logprobs = Some(value["choices"][0]["logprobs"].clone());
                        }
                        if value["usage"].is_object() {
                            usage = Some(Usage {
                                prompt_tokens: value["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
                                completion_tokens: value["usage"]["completion_tokens"].as_u64().unwrap_or(0),
                                cache_read_tokens: value["usage"]["prompt_tokens_details"]["cached_tokens"]
                                    .as_u64()
                                    .unwrap_or(0),
                            });
                        }
                    }
                    Err(e) => {
                        yield Err(ProviderError::Network(format!("invalid JSON from upstream: {e}")));
                        break;
                    }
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
                        finish_reason: finish_reason.take().unwrap_or_else(|| "stop".to_string()),
                        usage: usage.take(),
                        logprobs: logprobs.take(),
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
    use super::*;
    use serde_json::json;

    fn sample_request(stream: bool, extra: serde_json::Map<String, Value>) -> ChatRequest {
        ChatRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                images: Vec::new(),
                cache_control: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            stream,
            max_tokens: None,
            temperature: None,
            stop: None,
            top_p: None,
            top_k: None,
            extra,
            tools: Vec::new(),
            tool_choice: None,
            ..Default::default()
        }
    }

    #[test]
    fn stream_body_asks_upstream_for_usage() {
        let request = sample_request(true, serde_json::Map::new());
        let body = build_body(&request, true);
        assert_eq!(body["stream_options"]["include_usage"], json!(true));
    }

    #[test]
    fn non_stream_body_has_no_stream_options() {
        let request = sample_request(false, serde_json::Map::new());
        let body = build_body(&request, false);
        assert!(body.get("stream_options").is_none());
    }

    #[test]
    fn client_stream_options_wins_over_include_usage() {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "stream_options".to_string(),
            json!({"include_usage": false}),
        );
        let request = sample_request(true, extra);
        let body = build_body(&request, true);
        assert_eq!(body["stream_options"]["include_usage"], json!(false));
    }
    use crate::providers::ChatMessage;
    use futures_util::StreamExt;

    #[test]
    fn parses_standard_response() {
        let text = json!({
            "choices": [{
                "message": {"role": "assistant", "content": "hello there"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        })
        .to_string();

        let response = parse_response(&text).unwrap();
        assert_eq!(response.content, "hello there");
        assert_eq!(response.finish_reason, "stop");
        assert_eq!(response.usage.prompt_tokens, 10);
        assert_eq!(response.usage.completion_tokens, 5);
    }

    #[test]
    fn missing_usage_defaults_to_zero() {
        let text = json!({"choices": [{"message": {"content": "x"}}]}).to_string();
        let response = parse_response(&text).unwrap();
        assert_eq!(response.usage.prompt_tokens, 0);
        assert_eq!(response.usage.completion_tokens, 0);
        assert_eq!(response.finish_reason, "stop");
    }

    #[test]
    fn invalid_json_is_a_network_error() {
        assert!(matches!(
            parse_response("not json"),
            Err(ProviderError::Network(_))
        ));
    }

    #[test]
    fn summarize_extracts_provider_error_message() {
        let text = json!({"error": {"message": "quota exceeded", "type": "quota"}}).to_string();
        assert_eq!(summarize_error(&text), "quota exceeded");
    }

    #[test]
    fn summarize_falls_back_to_raw_text() {
        assert_eq!(summarize_error("plain failure"), "plain failure");
    }

    #[test]
    fn build_body_forwards_extra_fields() {
        let mut request = ChatRequest {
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
            temperature: Some(1.0),
            stop: None,
            top_p: None,
            top_k: None,
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            ..Default::default()
        };
        request.extra.insert(
            "chat_template_kwargs".to_string(),
            json!({"enable_thinking": true}),
        );
        request.extra.insert("top_p".to_string(), json!(0.95));

        let body = build_body(&request, false);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(body["top_p"], 0.95);
        // managed fields are untouched
        assert_eq!(body["model"], "m");
        assert_eq!(body["max_tokens"], 64);
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn build_body_without_extra_has_no_extra_keys() {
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
            max_tokens: None,
            temperature: None,
            stop: None,
            top_p: None,
            top_k: None,
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            ..Default::default()
        };

        let body = build_body(&request, true);
        // max_tokens and temperature are omitted when the client sent none;
        // streaming bodies ask the upstream for usage via stream_options.
        let mut expected: Vec<&str> = vec!["model", "messages", "stream", "stream_options"];
        expected.sort_unstable();
        let mut keys: Vec<String> = body.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(keys, expected);
    }

    #[test]
    fn build_body_renders_images_as_content_parts() {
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
            max_tokens: None,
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
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,aGk=");
        assert_eq!(parts[2]["image_url"]["url"], "https://example.test/cat.png");
    }

    #[test]
    fn image_part_from_uri_splits_data_uris() {
        let inline = super::super::ImagePart::from_uri("data:image/jpeg;base64,aGVsbG8=");
        assert_eq!(inline.media_type, "image/jpeg");
        assert_eq!(inline.data, "aGVsbG8=");
        assert_eq!(inline.url, None);
        assert_eq!(inline.uri(), "data:image/jpeg;base64,aGVsbG8=");

        let remote = super::super::ImagePart::from_uri("https://example.test/x.png");
        assert_eq!(remote.url.as_deref(), Some("https://example.test/x.png"));
        assert_eq!(remote.uri(), "https://example.test/x.png");
    }

    async fn collect_events(chunks: &[&[u8]]) -> Vec<CanonicalEvent> {
        let mut body = Vec::new();
        for chunk in chunks {
            body.extend_from_slice(chunk);
        }
        let response = http::Response::builder().status(200).body(body).unwrap();
        let response = reqwest::Response::from(response);
        let mut stream = Box::pin(event_stream(response));
        let mut events = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(event) => events.push(event),
                Err(e) => panic!("unexpected provider error: {e}"),
            }
        }
        events
    }

    #[tokio::test]
    async fn streams_deltas_and_single_finish() {
        let events = collect_events(&[
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
            b"data: [DONE]\n\n",
        ])
        .await;

        let contents: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                CanonicalEvent::Delta { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(contents, vec!["Hel", "lo"]);

        let finishes: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, CanonicalEvent::Finish { .. }))
            .collect();
        assert_eq!(finishes.len(), 1);
        match &finishes[0] {
            CanonicalEvent::Finish {
                finish_reason,
                usage,
                ..
            } => {
                assert_eq!(finish_reason, "stop");
                let usage = usage.as_ref().unwrap();
                assert_eq!(usage.prompt_tokens, 3);
                assert_eq!(usage.completion_tokens, 2);
            }
            _ => unreachable!(),
        }
    }

    #[tokio::test]
    async fn upstream_close_without_done_still_finishes() {
        let events =
            collect_events(&[b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"]).await;
        assert_eq!(events.len(), 2);
        assert!(matches!(events[1], CanonicalEvent::Finish { .. }));
    }

    #[tokio::test]
    async fn reasoning_content_becomes_reasoning_events() {
        let events = collect_events(&[
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking hard\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n",
            b"data: [DONE]\n\n",
        ])
        .await;

        let reasoning: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                CanonicalEvent::Reasoning { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, vec!["thinking hard"]);
        assert!(events
            .iter()
            .any(|e| matches!(e, CanonicalEvent::Delta { content } if content == "answer")));
    }

    #[test]
    fn build_body_forwards_tools_and_tool_history() {
        let request = ChatRequest {
            model: "m".to_string(),
            messages: vec![
                ChatMessage {
                    role: "user".to_string(),
                    content: "cuaca?".to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "assistant".to_string(),
                    content: String::new(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: "{\"city\":\"Jayapura\"}".to_string(),
                    }],
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "tool".to_string(),
                    content: "28 celcius".to_string(),
                    images: Vec::new(),
                    cache_control: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_1".to_string()),
                },
            ],
            stream: false,
            max_tokens: Some(64),
            temperature: None,
            stop: None,
            top_p: None,
            top_k: None,
            extra: serde_json::Map::new(),
            tools: vec![json!({
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}}
            })],
            tool_choice: Some(json!("auto")),
            ..Default::default()
        };
        let body = build_body(&request, false);
        assert_eq!(body["tools"].as_array().unwrap().len(), 1);
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(
            body["messages"][1]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(body["messages"][2]["role"], "tool");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_1");
    }

    #[test]
    fn parses_tool_calls_in_response() {
        let text = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_7",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Jayapura\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        })
        .to_string();
        let response = parse_response(&text).unwrap();
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_calls[0].id, "call_7");
        assert_eq!(response.tool_calls[0].name, "get_weather");
        assert_eq!(response.finish_reason, "tool_calls");
    }

    #[test]
    fn build_body_forwards_stop_and_top_p_omits_top_k() {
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
            temperature: Some(0.7),
            extra: serde_json::Map::new(),
            tools: Vec::new(),
            tool_choice: None,
            stop: Some(json!(["SELESAI", "STOP"])),
            top_p: Some(0.9),
            top_k: Some(40),
            ..Default::default()
        };
        let body = build_body(&request, false);
        assert_eq!(body["stop"], json!(["SELESAI", "STOP"]));
        assert_eq!(body["top_p"], 0.9);
        assert_eq!(body["max_tokens"], 64);
        let temperature = body["temperature"].as_f64().unwrap();
        assert!((temperature - 0.7).abs() < 1e-6);
        // top_k has no OpenAI wire equivalent; the adapter omits it.
        assert!(body.get("top_k").is_none());
    }

    #[test]
    fn parses_logprobs_from_response() {
        let text = json!({
            "choices": [{
                "message": {"role": "assistant", "content": "halo"},
                "logprobs": {
                    "content": [
                        {"token": "halo", "logprob": -0.08, "top_logprobs": []}
                    ]
                },
                "finish_reason": "stop"
            }]
        })
        .to_string();
        let response = parse_response(&text).unwrap();
        let logprobs = response.logprobs.expect("logprobs present");
        assert_eq!(logprobs["content"][0]["token"], "halo");
        assert_eq!(logprobs["content"][0]["logprob"], -0.08);

        // No logprobs in the response -> None.
        let plain = json!({
            "choices": [{"message": {"role": "assistant", "content": "halo"}, "finish_reason": "stop"}]
        })
        .to_string();
        assert!(parse_response(&plain).unwrap().logprobs.is_none());
    }

    #[tokio::test]
    async fn streaming_finish_carries_last_logprobs() {
        let events = collect_events(&[
            b"data: {\"choices\":[{\"delta\":{\"content\":\"ha\"},\"logprobs\":{\"content\":[{\"token\":\"ha\",\"logprob\":-0.1}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"logprobs\":{\"content\":[{\"token\":\"lo\",\"logprob\":-0.2}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            b"data: [DONE]\n\n",
        ])
        .await;
        match events.last().expect("finish event") {
            CanonicalEvent::Finish { logprobs, .. } => {
                let logprobs = logprobs.as_ref().expect("logprobs attached");
                // The last chunk's logprobs win.
                assert_eq!(logprobs["content"][0]["token"], "lo");
            }
            other => panic!("expected Finish, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn streaming_tool_call_deltas_pass_through_incrementally() {
        let events = collect_events(&[
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_w\"}}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Jayapura\\\"}\"}}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            b"data: [DONE]\n\n",
        ])
        .await;
        let fragments: Vec<&CanonicalEvent> = events
            .iter()
            .filter(|e| matches!(e, CanonicalEvent::ToolCallDelta { .. }))
            .collect();
        assert_eq!(fragments.len(), 3);
        assert!(matches!(
            fragments[0],
            CanonicalEvent::ToolCallDelta { index: 0, id: Some(ref id), name: Some(ref name), .. }
                if id == "call_1" && name == "get_w"
        ));
        // Fragments land before Finish.
        let first_fragment = events
            .iter()
            .position(|e| matches!(e, CanonicalEvent::ToolCallDelta { .. }))
            .unwrap();
        let finish_pos = events
            .iter()
            .position(|e| matches!(e, CanonicalEvent::Finish { .. }))
            .unwrap();
        assert!(first_fragment < finish_pos);
    }

    #[test]
    fn build_body_maps_output_config_effort_to_reasoning_effort() {
        let mut request = sample_request(true, Default::default());
        request.output_config = Some(json!({"effort": "high"}));
        let body = build_body(&request, true);
        assert_eq!(body["reasoning_effort"], "high");
        // The Anthropic-shaped container itself must not leak to an
        // OpenAI-shaped upstream.
        assert!(body.get("output_config").is_none());
    }

    #[test]
    fn build_body_without_output_config_has_no_reasoning_effort() {
        let body = build_body(&sample_request(true, Default::default()), true);
        assert!(body.get("reasoning_effort").is_none());
    }
}
