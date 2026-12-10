use serde_json::{json, Value};

use super::{ChatRequest, ChatResponse, ProviderError, Usage};

/// Calls an OpenAI-compatible upstream (`POST {base_url}/chat/completions`, non-streaming).
pub async fn chat(
    http: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<ChatResponse, ProviderError> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": request.model,
        "messages": request.messages,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "stream": false,
    });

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
    };

    Ok(ChatResponse {
        content,
        finish_reason,
        usage,
    })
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
}
