pub mod anthropic;
pub mod gemini;
pub mod openai_compat;
pub mod sse;

use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::pin::Pin;

/// Canonical chat message, normalized from either the OpenAI or Anthropic API shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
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

/// Sends a non-streaming chat request through the adapter matching the
/// provider's `adapter_type`. Unknown types fall back to openai_compat.
pub async fn dispatch_chat(
    http: &reqwest::Client,
    adapter_type: &str,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<ChatResponse, ProviderError> {
    match adapter_type {
        "anthropic" => anthropic::chat(http, base_url, api_key, request).await,
        "gemini" => gemini::chat(http, base_url, api_key, request).await,
        _ => openai_compat::chat(http, base_url, api_key, request).await,
    }
}

/// Opens a streaming chat request through the adapter matching the provider's
/// `adapter_type`. Unknown types fall back to openai_compat.
pub async fn dispatch_chat_stream(
    http: &reqwest::Client,
    adapter_type: &str,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    match adapter_type {
        "anthropic" => anthropic::chat_stream(http, base_url, api_key, request).await,
        "gemini" => gemini::chat_stream(http, base_url, api_key, request).await,
        _ => openai_compat::chat_stream(http, base_url, api_key, request).await,
    }
}
