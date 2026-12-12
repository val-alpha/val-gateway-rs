use futures_util::Stream;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::pin::Pin;

use super::sse::SseDecoder;
use super::{CanonicalEvent, ChatRequest, ChatResponse, ProviderError, Usage};

/// Calls an OpenAI-compatible upstream (`POST {base_url}/chat/completions`, non-streaming).
pub async fn chat(
    http: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<ChatResponse, ProviderError> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = build_body(request, false);

    let response = http
        .post(&url)
        .bearer_auth(api_key)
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
            json!({"role": m.role, "content": content})
        })
        .collect();
    let mut body = json!({
        "model": request.model,
        "messages": messages,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "stream": stream,
    });
    let object = body.as_object_mut().expect("body is a json object");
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

    Ok(ChatResponse {
        content,
        finish_reason,
        usage,
    })
}

/// Opens a streaming call to an OpenAI-compatible upstream and returns a
/// canonical event stream. Dropping the returned stream drops the upstream
/// request, which is how client disconnects propagate (D14a).
pub async fn chat_stream(
    http: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = build_body(request, true);

    let response = http
        .post(&url)
        .bearer_auth(api_key)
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

    async_stream::stream! {
        loop {
            if let Some(data) = decoder.next_data() {
                if data == "[DONE]" {
                    yield Ok(CanonicalEvent::Finish {
                        finish_reason: finish_reason.take().unwrap_or_else(|| "stop".to_string()),
                        usage: usage.take(),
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
                        if let Some(reason) = value["choices"][0]["finish_reason"].as_str() {
                            finish_reason.get_or_insert_with(|| reason.to_string());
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
            }],
            stream: false,
            max_tokens: Some(64),
            temperature: Some(1.0),
            extra: serde_json::Map::new(),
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
            }],
            stream: false,
            max_tokens: None,
            temperature: None,
            extra: serde_json::Map::new(),
        };

        let body = build_body(&request, true);
        let mut expected: Vec<&str> =
            vec!["model", "messages", "max_tokens", "temperature", "stream"];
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
            }],
            stream: false,
            max_tokens: None,
            temperature: None,
            extra: serde_json::Map::new(),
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
}
