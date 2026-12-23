use anyhow::{Context, Result};
use sqlx::any::AnyPoolOptions;
use sqlx::AnyPool;

/// Returns true for Postgres connection URLs, including Supabase and Neon.
pub fn is_postgres_url(database_url: &str) -> bool {
    database_url.starts_with("postgres://") || database_url.starts_with("postgresql://")
}

/// Installs the compiled-in SQLx drivers. This is idempotent and is required
/// before using `AnyPool`.
pub fn install_drivers() {
    sqlx::any::install_default_drivers();
}

/// Opens the configured database pool and runs the migrations for its backend.
/// SQLite keeps its original migration directory and connection settings.
pub async fn init(database_url: &str) -> Result<AnyPool> {
    install_drivers();
    let postgres = is_postgres_url(database_url);
    let max_connections = if database_url.contains("memory") {
        1
    } else {
        5
    };
    let mut options = AnyPoolOptions::new().max_connections(max_connections);

    if !postgres {
        options = options.after_connect(|connection, _| {
            Box::pin(async move {
                sqlx::query("PRAGMA foreign_keys = ON")
                    .execute(&mut *connection)
                    .await?;
                sqlx::query("PRAGMA journal_mode = WAL")
                    .fetch_optional(&mut *connection)
                    .await?;
                sqlx::query("PRAGMA synchronous = NORMAL")
                    .execute(&mut *connection)
                    .await?;
                Ok(())
            })
        });
    }

    let pool = options
        .connect(database_url)
        .await
        .context("failed to open database")?;

    if postgres {
        sqlx::migrate!("./migrations_postgres")
            .run(&pool)
            .await
            .context("Postgres database migration failed")?;
    } else {
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .context("SQLite database migration failed")?;
    }

    Ok(pool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_postgres_urls() {
        assert!(is_postgres_url("postgres://localhost/gateway"));
        assert!(is_postgres_url("postgresql://localhost/gateway"));
        assert!(!is_postgres_url("sqlite://gateway.db"));
        assert!(!is_postgres_url("sqlite::memory:"));
    }

    #[test]
    fn postgres_migrations_cover_the_full_schema() {
        let migrator = sqlx::migrate!("./migrations_postgres");
        assert_eq!(migrator.migrations.len(), 9);
    }

    #[tokio::test]
    async fn sqlite_file_url_reopens_existing_database() {
        use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
        use std::str::FromStr;

        let file = format!("sqlite-reopen-{}.db", std::process::id());
        let url = format!("sqlite://{file}?mode=rwc");
        {
            let options = SqliteConnectOptions::from_str(&url).unwrap();
            let native = SqlitePoolOptions::new()
                .max_connections(1)
                .connect_with(options)
                .await
                .unwrap();
            sqlx::migrate!("./migrations").run(&native).await.unwrap();
            sqlx::query("INSERT INTO providers (name, adapter_type, base_url) VALUES ('existing', 'openai_compat', 'https://example.test')")
                .execute(&native)
                .await
                .unwrap();
            native.close().await;
        }

        let pool = init(&url).await.unwrap();
        let name: String = sqlx::query_scalar("SELECT name FROM providers WHERE id = $1")
            .bind(1_i64)
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(name, "existing");
        pool.close().await;

        for suffix in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{file}{suffix}"));
        }
    }

    #[tokio::test]
    async fn sqlite_any_pool_runs_numbered_placeholders() {
        let pool = init("sqlite::memory:").await.unwrap();
        sqlx::query("CREATE TABLE probe (id INTEGER PRIMARY KEY, value TEXT)")
            .execute(&pool)
            .await
            .unwrap();
        let id: i64 = sqlx::query_scalar("INSERT INTO probe (value) VALUES ($1) RETURNING id")
            .bind("works")
            .fetch_one(&pool)
            .await
            .unwrap();
        let value: String = sqlx::query_scalar("SELECT value FROM probe WHERE id = $1")
            .bind(id)
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(value, "works");
    }
}
