use anyhow::{bail, Context, Result};

/// Runtime configuration loaded from the environment (or a local .env file).
#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub database_url: String,
    pub encryption_key: [u8; 32],
    pub admin_token: String,
    pub connect_timeout_secs: u64,
    pub read_timeout_secs: u64,
}

impl Config {
    pub fn load() -> Result<Self> {
        dotenvy::dotenv().ok();

        let host = std::env::var("GATEWAY_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = std::env::var("GATEWAY_PORT")
            .unwrap_or_else(|_| "8000".to_string())
            .parse::<u16>()
            .context("GATEWAY_PORT must be a valid port number")?;
        let database_url = std::env::var("DATABASE_URL")
            .unwrap_or_else(|_| "sqlite://gateway.db?mode=rwc".to_string());

        let key_hex = std::env::var("ENCRYPTION_KEY").context("ENCRYPTION_KEY is required")?;
        let encryption_key = Self::parse_encryption_key(&key_hex)?;

        let admin_token = std::env::var("ADMIN_TOKEN").context("ADMIN_TOKEN is required")?;

        let connect_timeout_secs = std::env::var("UPSTREAM_CONNECT_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let read_timeout_secs = std::env::var("UPSTREAM_READ_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300);

        let config = Self {
            host,
            port,
            database_url,
            encryption_key,
            admin_token,
            connect_timeout_secs,
            read_timeout_secs,
        };
        config.validate()?;
        Ok(config)
    }

    fn parse_encryption_key(value: &str) -> Result<[u8; 32]> {
        let bytes = hex::decode(value.trim()).context("ENCRYPTION_KEY must be hex-encoded")?;
        bytes.try_into().map_err(|_| {
            anyhow::anyhow!("ENCRYPTION_KEY must be exactly 64 hex characters (32 bytes)")
        })
    }

    /// Fails fast on clearly broken configuration before the server starts.
    pub fn validate(&self) -> Result<()> {
        let sqlite = self.database_url.starts_with("sqlite:");
        let postgres = self.database_url.starts_with("postgres://")
            || self.database_url.starts_with("postgresql://");
        if !sqlite && !postgres {
            bail!("DATABASE_URL must use sqlite:, postgres://, or postgresql://");
        }
        if self.admin_token.trim().len() < 16 {
            bail!("ADMIN_TOKEN must be at least 16 characters");
        }
        if self.connect_timeout_secs == 0 || self.read_timeout_secs == 0 {
            bail!("upstream timeouts must be greater than zero");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config(admin_token: &str) -> Config {
        Config {
            host: "127.0.0.1".to_string(),
            port: 8000,
            database_url: "sqlite://gateway.db?mode=rwc".to_string(),
            encryption_key: [0u8; 32],
            admin_token: admin_token.to_string(),
            connect_timeout_secs: 10,
            read_timeout_secs: 300,
        }
    }

    #[test]
    fn parses_valid_encryption_key() {
        let key = Config::parse_encryption_key(&"ab".repeat(32)).unwrap();
        assert_eq!(key, [0xab; 32]);
    }

    #[test]
    fn rejects_short_encryption_key() {
        assert!(Config::parse_encryption_key("abcd").is_err());
    }

    #[test]
    fn rejects_non_hex_encryption_key() {
        assert!(Config::parse_encryption_key(&"zz".repeat(32)).is_err());
    }

    #[test]
    fn validate_accepts_strong_admin_token() {
        assert!(base_config("a-very-long-admin-token").validate().is_ok());
    }

    #[test]
    fn validate_rejects_weak_admin_token() {
        assert!(base_config("short").validate().is_err());
    }

    #[test]
    fn validate_accepts_sqlite_and_postgres_urls() {
        let mut config = base_config("a-very-long-admin-token");
        config.database_url = "postgres://localhost/db".to_string();
        assert!(config.validate().is_ok());
        config.database_url = "postgresql://localhost/db".to_string();
        assert!(config.validate().is_ok());
        config.database_url = "sqlite::memory:".to_string();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn validate_rejects_unsupported_url() {
        let mut config = base_config("a-very-long-admin-token");
        config.database_url = "mysql://localhost/db".to_string();
        assert!(config.validate().is_err());
    }
}
