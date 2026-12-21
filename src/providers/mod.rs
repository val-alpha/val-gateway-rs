pub mod anthropic;
pub mod gemini;
pub mod openai_compat;
pub mod sse;

use futures_util::stream::unfold;
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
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

/// One tool invocation requested by the model. `arguments` is a JSON object
/// serialized as a string (the OpenAI wire shape).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: String,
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
    /// Tool invocations requested by the assistant in this turn (history
    /// replay). Empty except for assistant messages that called tools.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Tool result linkage: the `tool_call_id` this message answers
    /// (OpenAI role "tool" / Anthropic tool_result blocks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Canonical chat request used internally by the router and adapters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
    /// Tool definitions in OpenAI wire format
    /// (`[{"type":"function","function":{...}}]`). Both client formats are
    /// normalized into this shape before dispatch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
    /// Tool choice policy (OpenAI wire format: "auto", "none", "required", or
    /// a `{"type":"function","function":{"name":...}}` object).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    /// Stop sequences (OpenAI `stop`; Anthropic `stop_sequences`). Rendered
    /// per upstream format by each adapter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Value>,
    /// Nucleus sampling cutoff shared by all three wire formats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Top-K sampling: Anthropic and Gemini only; openai_compat upstreams
    /// have no such field, so the adapter omits it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Anthropic `output_config` object (carries `effort`). Parsed verbatim
    /// from /v1/messages; the anthropic adapter re-emits it as-is and the
    /// openai_compat adapter maps its `effort` level to `reasoning_effort`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_config: Option<Value>,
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
    /// Tool invocations requested by the model, in model order. Empty unless
    /// the model chose to call tools.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// OpenAI-format token log probabilities, passed through when the client
    /// requested `logprobs` and the upstream reports them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
    pub finish_reason: String,
    pub usage: Usage,
}

/// Canonical streaming event emitted by every adapter's stream. Serializing a
/// finished event sequence lets the response cache replay a stream through the
/// original render path (D5 later phase).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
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
    /// One incremental tool-call fragment from a streaming upstream (OpenAI
    /// `delta.tool_calls`). `id` and `name` usually arrive on the first
    /// fragment of a call; `arguments` carries the JSON fragment to append.
    /// Renderers open the client-side tool block on the first fragment of
    /// each `index` and stream argument fragments into it.
    ToolCallDelta {
        index: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        arguments: String,
    },
    Finish {
        finish_reason: String,
        usage: Option<Usage>,
        /// OpenAI-format token log probabilities from the last upstream
        /// choice, passed through for clients that requested `logprobs`.
        /// None for upstreams that do not report them (Anthropic, Gemini).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        logprobs: Option<Value>,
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

/// Residue words nemotron's chat template leaves between control tokens when
/// a native tool call or role switch leaks into plain content. Removed only
/// when a stripped `<|token|>` is directly followed by one of these words and
/// another token (e.g. `<|close|>argument<|sep|>`), never in general prose.
const TEMPLATE_RESIDUE_WORDS: [&str; 6] = [
    "tool_calls",
    "argument",
    "calls",
    "tools",
    "message",
    "call",
];

/// Streaming-safe filter that drops native tool-call blocks and chat template
/// control tokens from assistant content. Nemotron-style models sometimes emit
/// their internal tool-call format (`<|invoke name="...">` ... `</invoke>`) and
/// template tokens (`<|sep|>`, `<|close|>`, ...) as plain text because the
/// gateway does not negotiate upstream tool calls; without this filter the raw
/// syntax reaches the client. Fragments that could still complete into a
/// pattern (`<`, `<|inv`) are held back until the next delta settles them.
pub struct ContentFilter {
    buf: String,
    in_invoke: bool,
}

impl Default for ContentFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ContentFilter {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            in_invoke: false,
        }
    }

    /// Consumes one content delta and returns the text safe to emit now.
    pub fn feed(&mut self, delta: &str) -> String {
        self.buf.push_str(delta);
        self.drain(false)
    }

    /// Ends the stream: unterminated tool-call blocks and control tokens are
    /// dropped, everything else is released.
    pub fn flush(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, eos: bool) -> String {
        let mut out = String::new();
        loop {
            if self.in_invoke {
                match self.buf.find("</invoke>") {
                    Some(idx) => {
                        let end = idx + "</invoke>".len();
                        self.buf.replace_range(..end, "");
                        self.in_invoke = false;
                    }
                    None => {
                        if eos {
                            self.buf.clear();
                            self.in_invoke = false;
                        }
                        return out;
                    }
                }
                continue;
            }
            let Some(i) = self.buf.find('<') else {
                out.push_str(&self.buf);
                self.buf.clear();
                return out;
            };
            let rest = &self.buf[i..];
            let undecided = rest == "<"
                || ("<|invoke".starts_with(rest) && rest != "<|invoke")
                || (rest.starts_with("<|")
                    && !rest.starts_with("<|invoke")
                    && !rest.contains("|>"));
            if undecided && !eos {
                out.push_str(&self.buf[..i]);
                self.buf.drain(..i);
                return out;
            }
            if rest.starts_with("<|invoke") {
                out.push_str(&self.buf[..i]);
                self.buf.drain(..i);
                self.in_invoke = true;
                continue;
            }
            if rest.starts_with("<|") {
                match rest.find("|>") {
                    Some(j) => {
                        let end = i + j + 2;
                        self.buf.replace_range(i..end, "");
                        self.drop_residue_word(i);
                    }
                    None => self.buf.replace_range(i.., ""),
                }
                continue;
            }
            // Regular markup: emit the text before the '<' plus the '<'
            // itself, then keep scanning.
            out.push_str(&self.buf[..i]);
            out.push('<');
            self.buf.drain(..i + 1);
        }
    }

    /// Removes a bare template residue word sitting directly at `i` in front
    /// of another control token (with one optional leading space).
    fn drop_residue_word(&mut self, i: usize) {
        for word in TEMPLATE_RESIDUE_WORDS {
            let plain = format!("{word}<|");
            let spaced = format!(" {word}<|");
            let (len, matched) = if self.buf[i..].starts_with(&plain) {
                (word.len(), true)
            } else if self.buf[i..].starts_with(&spaced) {
                (word.len() + 1, true)
            } else {
                (0, false)
            };
            if matched {
                self.buf.replace_range(i..i + len, "");
                return;
            }
        }
    }
}

/// One-shot variant of ContentFilter for non-streaming responses.
fn sanitize_content(text: &str) -> String {
    let mut filter = ContentFilter::new();
    format!("{}{}", filter.feed(text), filter.flush())
}

/// Sends a non-streaming chat request through the adapter matching the
/// provider's `adapter_type`. Unknown types fall back to openai_compat.
/// Assistant text is sanitized at this single boundary (see sanitize_output).
/// One upstream attempt's destination: direct, or through an edge relay.
pub struct UpstreamCall {
    /// URL to POST to: the upstream endpoint itself, or the relay root.
    pub url: String,
    /// `(x-relay-target, x-relay-path)` forwarding headers; None when the
    /// call goes directly to the upstream.
    pub relay_headers: Option<(String, String)>,
}

/// Resolves where an upstream POST goes. Without a relay pool the request
/// goes straight to `{base_url}{path}`. With a pool (JSON array of relay
/// URLs), attempt N routes through `pool[N % pool.len()]`: the request
/// targets the relay root with `x-relay-target` (full upstream URL) and
/// `x-relay-path` (upstream path), which the edge relay forwards verbatim
/// together with auth and body headers.
pub fn upstream_call(
    relay_pool: Option<&str>,
    base_url: &str,
    path: &str,
    attempt: usize,
) -> UpstreamCall {
    let target = format!("{}{}", base_url.trim_end_matches('/'), path);
    let pool = relay_pool
        .and_then(|pool| serde_json::from_str::<Vec<String>>(pool).ok())
        .unwrap_or_default();
    if pool.is_empty() {
        return UpstreamCall {
            url: target,
            relay_headers: None,
        };
    }
    let relay = &pool[attempt % pool.len()];
    UpstreamCall {
        url: format!("{}/", relay.trim_end_matches('/')),
        // The relay concatenates x-relay-target + x-relay-path, so the target
        // must stay the bare base URL; the path carries the endpoint.
        relay_headers: Some((base_url.trim_end_matches('/').to_string(), path.to_string())),
    }
}

/// Applies the relay forwarding headers to a request under construction.
pub fn apply_relay_headers(
    request: reqwest::RequestBuilder,
    relay_headers: &Option<(String, String)>,
) -> reqwest::RequestBuilder {
    match relay_headers {
        Some((target, path)) => request
            .header("x-relay-target", target)
            .header("x-relay-path", path),
        None => request,
    }
}

pub async fn dispatch_chat(
    http: &reqwest::Client,
    adapter_type: &str,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    relay_pool: Option<&str>,
    attempt: usize,
) -> Result<ChatResponse, ProviderError> {
    let mut response = match adapter_type {
        "anthropic" => {
            anthropic::chat(http, relay_pool, base_url, api_key, request, attempt).await?
        }
        "gemini" => gemini::chat(http, relay_pool, base_url, api_key, request, attempt).await?,
        _ => openai_compat::chat(http, relay_pool, base_url, api_key, request, attempt).await?,
    };
    response.content = sanitize_content(&response.content);
    response.content = sanitize_output(&response.content);
    Ok(response)
}

/// Opens a streaming chat request through the adapter matching the provider's
/// `adapter_type`. Unknown types fall back to openai_compat. Each streamed
/// delta passes through ContentFilter (tool-call blocks and template tokens,
/// streaming-safe across chunk boundaries) and sanitize_output (long dashes)
/// at this single boundary.
pub async fn dispatch_chat_stream(
    http: &reqwest::Client,
    adapter_type: &str,
    base_url: &str,
    api_key: &str,
    request: &ChatRequest,
    relay_pool: Option<&str>,
    attempt: usize,
) -> Result<Pin<Box<dyn Stream<Item = Result<CanonicalEvent, ProviderError>> + Send>>, ProviderError>
{
    let stream = match adapter_type {
        "anthropic" => {
            anthropic::chat_stream(http, relay_pool, base_url, api_key, request, attempt).await?
        }
        "gemini" => {
            gemini::chat_stream(http, relay_pool, base_url, api_key, request, attempt).await?
        }
        _ => {
            openai_compat::chat_stream(http, relay_pool, base_url, api_key, request, attempt)
                .await?
        }
    };
    Ok(Box::pin(unfold(
        (stream, ContentFilter::new(), VecDeque::new()),
        |(mut stream, mut filter, mut queue)| async move {
            loop {
                if let Some(event) = queue.pop_front() {
                    return Some((event, (stream, filter, queue)));
                }
                match stream.next().await {
                    None => {
                        let rest = sanitize_output(&filter.flush());
                        if rest.is_empty() {
                            return None;
                        }
                        queue.push_back(Ok(CanonicalEvent::Delta { content: rest }));
                    }
                    Some(Ok(CanonicalEvent::Delta { content })) => {
                        let out = sanitize_output(&filter.feed(&content));
                        if !out.is_empty() {
                            queue.push_back(Ok(CanonicalEvent::Delta { content: out }));
                        }
                    }
                    Some(Ok(CanonicalEvent::Reasoning { content })) => {
                        queue.push_back(Ok(CanonicalEvent::Reasoning {
                            content: sanitize_output(&content),
                        }));
                    }
                    Some(other) => queue.push_back(other),
                }
            }
        },
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_call_direct_without_pool() {
        let call = upstream_call(None, "https://api.test/v1", "/chat/completions", 0);
        assert_eq!(call.url, "https://api.test/v1/chat/completions");
        assert!(call.relay_headers.is_none());

        // A malformed pool falls back to direct instead of failing the call.
        let call = upstream_call(
            Some("not-json"),
            "https://api.test/v1",
            "/chat/completions",
            0,
        );
        assert_eq!(call.url, "https://api.test/v1/chat/completions");
        assert!(call.relay_headers.is_none());
    }

    #[test]
    fn upstream_call_rotates_the_relay_pool_per_attempt() {
        let pool = r#"["https://relay-a.test", "https://relay-b.test"]"#;
        for (attempt, expected) in [
            (0usize, "relay-a"),
            (1, "relay-b"),
            (2, "relay-a"),
            (3, "relay-b"),
        ] {
            let call = upstream_call(
                Some(pool),
                "https://api.test/v1",
                "/chat/completions",
                attempt,
            );
            assert!(
                call.url.starts_with(&format!("https://{expected}.test/")),
                "attempt {attempt} -> {}",
                call.url
            );
            let (target, path) = call.relay_headers.expect("relay headers set");
            // The relay concatenates target + path, so the target stays the
            // bare base URL without the endpoint path.
            assert_eq!(target, "https://api.test/v1");
            assert_eq!(path, "/chat/completions");
        }
    }

    #[test]
    fn sanitize_output_replaces_spaced_and_bare_long_dashes() {
        assert_eq!(sanitize_output("a \u{2014} b"), "a, b");
        assert_eq!(sanitize_output("a\u{2014}b"), "a-b");
        assert_eq!(sanitize_output("x \u{2E3A} y"), "x, y");
        assert_eq!(sanitize_output("angka 5\u{2013}10"), "angka 5\u{2013}10");
        assert_eq!(sanitize_output("tanpa dash"), "tanpa dash");
    }

    #[test]
    fn content_filter_drops_native_tool_call_block() {
        assert_eq!(
            sanitize_content(
                "sebelum <|invoke name=\"tool:BashTool::run_in_terminal\">>\n\
                 <parameter name=\"command\">Get-ChildItem</parameter>\n\
                 <parameter name=\"description\">list</parameter>\n\
                 </invoke> sesudah"
            ),
            "sebelum  sesudah"
        );
    }

    #[test]
    fn content_filter_strips_control_tokens_and_residue_words() {
        assert_eq!(
            sanitize_content("<|close|>argument<|sep|><|close|>call<|sep|>hai"),
            "hai"
        );
    }

    #[test]
    fn content_filter_handles_tool_block_split_across_deltas() {
        let mut filter = ContentFilter::new();
        let mut out = filter.feed("sebelum <|invoke name=\"tool:Bash");
        out.push_str(&filter.feed("Tool::run_in_terminal\">><parameter>ls"));
        out.push_str(&filter.feed("</parameter></invoke> ok"));
        out.push_str(&filter.flush());
        assert_eq!(out, "sebelum  ok");
        assert!(!out.contains("invoke"));
    }

    #[test]
    fn content_filter_handles_token_split_across_deltas() {
        let mut filter = ContentFilter::new();
        let mut out = filter.feed("teks <|se");
        out.push_str(&filter.feed("p|> lanjut"));
        assert_eq!(out, "teks  lanjut");
    }

    #[test]
    fn content_filter_preserves_regular_markup_and_text() {
        assert_eq!(
            sanitize_content("<div>halo</div> a<b dan c"),
            "<div>halo</div> a<b dan c"
        );
        assert_eq!(
            sanitize_content("tanpa pola sama sekali"),
            "tanpa pola sama sekali"
        );
    }

    #[test]
    fn content_filter_flush_drops_unterminated_invoke_block() {
        let mut filter = ContentFilter::new();
        let out = filter.feed("teks <|invoke name=\"x\">>potongan");
        assert_eq!(out, "teks ");
        assert_eq!(filter.flush(), "");
    }

    #[test]
    fn content_filter_flush_drops_unterminated_control_token() {
        let mut filter = ContentFilter::new();
        let out = filter.feed("teks <|sep");
        assert_eq!(out, "teks ");
        assert_eq!(filter.flush(), "");
    }

    #[test]
    fn content_filter_preserves_markdown_with_special_looking_text() {
        // A `<` followed by non-`|` text is regular markup and survives,
        // even when it is the last character of a delta.
        let mut filter = ContentFilter::new();
        let mut out = filter.feed("nilai < 10 dan");
        out.push_str(&filter.feed(" x > 5"));
        assert_eq!(out, "nilai < 10 dan x > 5");
    }
}
