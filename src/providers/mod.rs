pub mod openai_compat;
pub mod sse;

use serde::{Deserialize, Serialize};

/// Canonical chat message, normalized from either the OpenAI or Anthropic API shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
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
