use std::collections::VecDeque;

/// Minimal server-sent-events decoder for upstream responses.
///
/// It only extracts `data:` payloads, which is all OpenAI-compatible upstreams
/// need. Multi-line data fields are not produced by these upstreams and are
/// therefore not joined.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buffer: String,
    ready: VecDeque<String>,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes; complete `data:` lines become queued payloads.
    pub fn push(&mut self, chunk: &[u8]) {
        self.buffer.push_str(&String::from_utf8_lossy(chunk));
        while let Some(pos) = self.buffer.find('\n') {
            let line: String = self.buffer.drain(..=pos).collect();
            let line = line.trim_end_matches(['\n', '\r']);
            if let Some(data) = line.strip_prefix("data:") {
                self.ready.push_back(data.trim_start().to_string());
            }
        }
    }

    pub fn next_data(&mut self) -> Option<String> {
        self.ready.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_data_lines() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"data: {\"a\":1}\n\ndata: {\"b\":2}\n\n");
        assert_eq!(decoder.next_data().as_deref(), Some("{\"a\":1}"));
        assert_eq!(decoder.next_data().as_deref(), Some("{\"b\":2}"));
        assert_eq!(decoder.next_data(), None);
    }

    #[test]
    fn handles_chunks_split_mid_line() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"data: {\"par");
        assert_eq!(decoder.next_data(), None);
        decoder.push(b"tial\":true}\n\n");
        assert_eq!(decoder.next_data().as_deref(), Some("{\"partial\":true}"));
    }

    #[test]
    fn ignores_other_fields_and_comments() {
        let mut decoder = SseDecoder::new();
        decoder.push(b": ping\nid: 42\nevent: delta\ndata: [DONE]\n\n");
        assert_eq!(decoder.next_data().as_deref(), Some("[DONE]"));
        assert_eq!(decoder.next_data(), None);
    }

    #[test]
    fn handles_crlf_line_endings() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"data: {\"x\":1}\r\n\r\ndata: {\"y\":2}\r\n");
        assert_eq!(decoder.next_data().as_deref(), Some("{\"x\":1}"));
        assert_eq!(decoder.next_data().as_deref(), Some("{\"y\":2}"));
    }
}
