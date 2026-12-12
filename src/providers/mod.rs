pub mod anthropic;
pub mod gemini;
pub mod openai_compat;
pub mod sse;

use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::pin::Pin;

/// One image attached to a message. Inline base64 payloads carry `media_type`
/// and `data`; URL references (OpenAI `image_url`) carry `url` instead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImagePart {
    /// MIME type such as `image/png`; empty for URL references.
    #[serde(default)]
    pub media_type: String,
    /// Base64 payload; empty when the image is referenced by URL.
    #[serde(default)]
    pub data: String,
    /// Remote or data URI reference; None for inline base64 images.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

impl ImagePart {
    /// The reference a client sent: a data URI built from the inline payload,
    /// or the URL verbatim.
    pub fn uri(&self) -> String {
        match &self.url {
            Some(url) => url.clone(),
            None => format!("data:{};base64,{}", self.media_type, self.data),
        }
    }

    /// Parses an OpenAI-style image reference, which may be a data URI
    /// (`data:image/png;base64,....`) or a remote URL.
    pub fn from_uri(uri: &str) -> ImagePart {
        const PREFIX: &str = "data:";
        if let Some(rest) = uri.strip_prefix(PREFIX) {
            if let Some((media_type, data)) = rest.split_once(";base64,") {
                return ImagePart {
                    media_type: media_type.to_string(),
                    data: data.to_string(),
                    url: None,
                };
            }
        }
        ImagePart {
            media_type: String::new(),
            data: String::new(),
            url: Some(uri.to_string()),
        }
    }
}

/// Canonical chat message, normalized from either the OpenAI or Anthropic API shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Images attached to the message (vision input). Empty for text-only
    /// messages, which keeps every existing payload shape unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImagePart>,
    /// Prompt-cache marker from Anthropic-style clients, passed through to
    /// adapters that support it (D5). Serialized only when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
}

/// Canonical chat request used internally by the router and adapters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    /// Provider-specific fields detected in the client request (anything
    /// outside the managed fields above, e.g. NVIDIA's
    /// `chat_template_kwargs`). Forwarded verbatim by the openai_compat
    /// adapter; the anthropic and gemini adapters ignore them because their
    /// upstream payload shapes differ.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, Value>,
}

impl ChatRequest {
    /// True when any message carries image input; used for vision gating.
    pub fn has_images(&self) -> bool {
        self.messages.iter().any(|m| !m.images.is_empty())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Tokens served from the provider-side prompt cache (D5).
    #[serde(default)]
    pub cache_read_tokens: u64,
}

/// Canonical chat response returned by every adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub content: String,
    pub finish_reason: String,
    pub usage: Usage,
}

/// Canonical streaming event emitted by every adapter's stream.
#[derive(Debug, Clone)]
pub enum CanonicalEvent {
    Delta {
        content: String,
    },
    /// Model reasoning trace (OpenAI `reasoning_content`, Anthropic
    /// `thinking_delta`). Forwarded to clients that support it; never part
    /// of the final text content.
    Reasoning {
        content: String,
    },
    Finish {
        finish_reason: String,
        usage: Option<Usage>,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("upstream returned HTTP {status}: {message}")]
    Http { status: u16, message: String },
    #[error("upstream request timed out")]
    Timeout,
    #[error("upstream request failed: {0}")]
    Network(String),
    #[error("adapter configuration error: {0}")]
    #[allow(dead_code)] // reserved for adapter validation in later phases
    Config(String),
}

impl ProviderError {
    /// HTTP status the gateway should surface for this provider failure.
    #[allow(dead_code)] // used once phase 3 maps upstream errors per format
    pub fn status_code(&self) -> u16 {
        match self {
            ProviderError::Http { status, .. } => *status,
            ProviderError::Timeout => 504,
            _ => 502,
        }
    }
}

/// Long-dash characters the house style forbids in assistant output. Models
/// reintroduce them despite prompt rules, so the dispatch boundary strips
/// them deterministically.
const LONG_DASHES: [char; 3] = ['\u{2014}', '\u{2E3A}', '\u{2E3B}'];

/// Removes long-dash characters from assistant output. A spaced long dash
/// acting as a clause join becomes ", "; any remaining long dash becomes "-".
/// No-op for text without long dashes.
fn sanitize_output(text: &str) -> String {
    if !text.chars().any(|c| LONG_DASHES.contains(&c)) {
        return text.to_string();
    }
    let mut out = text.to_string();
    for dash in LONG_DASHES {
        out = out.replace(&format!(" {dash} "), ", ");
        out = out.replace(dash, "-");
    }
    out
}

/// Sends a non-streaming chat request through the adapter matching the
/// provider's `adapter_type`. Unknown types fall back to openai_compat.
/// Assistant text is sanitized at this single boundary (see sanitize_output).
pub async fn dispatch_chat(
    http: &reqwest::Client,
    adapter_type: &str,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<ChatResponse, ProviderError> {
    let mut response = match adapter_type {
        "anthropic" => anthropic::chat(http, base_url, api_key, request).await?,
        "gemini" => gemini::chat(http, base_url, api_key, request).await?,
        _ => openai_compat::chat(http, base_url, api_key, request).await?,
    };
    response.content = sanitize_output(&response.content);
    Ok(response)
}

/// Opens a streaming chat request through the adapter matching the provider's
/// `adapter_type`. Unknown types fall back to openai_compat. Each streamed
/// delta is sanitized at this single boundary (see sanitize_output); a
/// multi-byte dash never spans two deltas because every SSE chunk is a
/// complete JSON string.
pub async fn dispatch_chat_stream(
    http: &reqwest::Client,
    adapter_type: &str,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    let stream = match adapter_type {
        "anthropic" => anthropic::chat_stream(http, base_url, api_key, request).await?,
        "gemini" => gemini::chat_stream(http, base_url, api_key, request).await?,
        _ => openai_compat::chat_stream(http, base_url, api_key, request).await?,
    };
    Ok(Box::pin(stream.map(|event| {
        event.map(|e| match e {
            CanonicalEvent::Delta { content } => CanonicalEvent::Delta {
                content: sanitize_output(&content),
            },
            CanonicalEvent::Reasoning { content } => CanonicalEvent::Reasoning {
                content: sanitize_output(&content),
            },
            other => other,
        })
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_output_replaces_spaced_and_bare_long_dashes() {
        assert_eq!(sanitize_output("a \u{2014} b"), "a, b");
        assert_eq!(sanitize_output("a\u{2014}b"), "a-b");
        assert_eq!(sanitize_output("x \u{2E3A} y"), "x, y");
        assert_eq!(sanitize_output("angka 5\u{2013}10"), "angka 5\u{2013}10");
        assert_eq!(sanitize_output("tanpa dash"), "tanpa dash");
    }
}
