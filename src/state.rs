use std::sync::Arc;
use std::time::Duration;

use sqlx::SqlitePool;

use crate::config::Config;
use crate::keys::pool::KeyPool;
use crate::limits::RateLimiter;

/// Shared application state handed to every handler.
pub struct AppState {
    pub db: SqlitePool,
    pub config: Config,
    pub http: reqwest::Client,
    pub pool: KeyPool,
    pub limiter: RateLimiter,
    /// Sticky session store for Jev strict/smart routing modes.
    pub sticky: crate::jev::StickyStore,
}

impl AppState {
    pub fn new(db: SqlitePool, config: Config) -> anyhow::Result<Arc<Self>> {
        let http = build_http_client(config.connect_timeout_secs, config.read_timeout_secs)?;
        let pool = KeyPool::new(db.clone());
        Ok(Arc::new(Self {
            db,
            config,
            http,
            pool,
            limiter: RateLimiter::new(),
            sticky: crate::jev::StickyStore::new(),
        }))
    }
}

/// Builds the upstream HTTP client. The configured read limit is applied
/// per read (idle gap between chunks), not to the whole request: streaming
/// generations from large reasoning models legitimately run for minutes,
/// and a total cap aborted healthy streams mid-turn.
pub fn build_http_client(
    connect_timeout_secs: u64,
    read_timeout_secs: u64,
) -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(connect_timeout_secs))
        .read_timeout(Duration::from_secs(read_timeout_secs))
        .build()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[tokio::test]
    async fn http_client_allows_slow_streams_past_the_read_limit() {
        // Regression: a total-request timeout killed streaming responses
        // that ran longer than read_timeout_secs even though the upstream
        // was sending data. Chunks arrive every second for six seconds with
        // a 3 s idle limit: a total cap would abort at 3 s, an idle limit
        // must let the body finish.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 6\r\nconnection: close\r\n\r\n")
                .unwrap();
            for byte in b"abcdef" {
                stream.write_all(&[*byte]).unwrap();
                stream.flush().unwrap();
                std::thread::sleep(Duration::from_secs(1));
            }
        });

        let client = build_http_client(5, 3).expect("client builds with idle read timeout");
        let body = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect("stream must not be aborted while chunks keep arriving")
            .text()
            .await
            .expect("full body must be readable");
        assert_eq!(body, "abcdef");
        server.join().unwrap();
    }
}
