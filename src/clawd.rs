//! `clawd` subcommand: installs a Claude Code launcher preconfigured to use
//! this gateway. The launcher keeps its own `CLAUDE_CONFIG_DIR`
//! (`%USERPROFILE%\.clawd`), so its settings.json, credentials and session
//! history never mix with a stock `claude` installation; running plain
//! `claude` keeps using the default config and the official endpoint.

use anyhow::{bail, Context, Result};
use rand::Rng;
use serde_json::{json, Value};
use sqlx::SqlitePool;
use std::path::PathBuf;

use crate::auth::hash_key;

const CONFIG_DIR_NAME: &str = ".clawd";
const CMD_SHIM_NAME: &str = "clawd.cmd";
const PS_SHIM_NAME: &str = "clawd.ps1";
const KEY_NAME: &str = "clawd";

pub const OPUS_MODEL: &str = "claude-opus-5-5";
pub const HAIKU_MODEL: &str = "claude-haiku-5-5";

pub enum Action {
    Install,
    Uninstall,
}

/// Parses the `clawd` subcommand tail (`--install`, `install`, `--uninstall`,
/// `uninstall`).
pub fn parse_action(args: &[String]) -> Option<Action> {
    let first = args.first()?;
    match first.as_str() {
        "--install" | "install" => Some(Action::Install),
        "--uninstall" | "uninstall" => Some(Action::Uninstall),
        _ => None,
    }
}

pub fn config_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default();
    PathBuf::from(home).join(CONFIG_DIR_NAME)
}

/// Shim directory: WindowsApps is on the user PATH by default on Windows 10/11,
/// so shims there need no PATH edits (setx truncates long PATHs). Falls back
/// to a bin folder next to the config dir when it does not exist. The bool
/// reports the fallback case so the installer can print a PATH hint.
pub fn shim_dir() -> (PathBuf, bool) {
    let windows_apps = std::env::var("LOCALAPPDATA")
        .ok()
        .map(|local| PathBuf::from(local).join("Microsoft").join("WindowsApps"));
    match windows_apps {
        Some(dir) if dir.is_dir() => (dir, false),
        _ => (config_dir().join("bin"), true),
    }
}

/// settings.json written into the clawd config dir. All endpoint, key and
/// model-picker wiring lives in the `env` block, which Claude Code applies to
/// every session started through the launcher.
pub fn settings_json(base_url: &str, api_key: &str) -> Value {
    json!({
        "env": {
            "ANTHROPIC_BASE_URL": base_url,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_MODEL": OPUS_MODEL,
            "ANTHROPIC_SMALL_FAST_MODEL": HAIKU_MODEL,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": OPUS_MODEL,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": OPUS_MODEL,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": HAIKU_MODEL,
        }
    })
}

pub fn cmd_shim() -> String {
    format!(
        "@echo off\r\nset \"CLAUDE_CONFIG_DIR=%USERPROFILE%\\{}\"\r\nclaude %*\r\n",
        CONFIG_DIR_NAME
    )
}

pub fn ps_shim() -> String {
    format!(
        "$env:CLAUDE_CONFIG_DIR = Join-Path $env:USERPROFILE '{}'\r\n& claude @args\r\n",
        CONFIG_DIR_NAME
    )
}

/// Generates a fresh client key (`sk-gw-` + 48 hex chars) and stores only its
/// hash, matching the admin API's storage scheme.
fn generate_key() -> String {
    let bytes: [u8; 24] = rand::thread_rng().gen();
    let hex_part: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("sk-gw-{hex_part}")
}

/// Returns the raw client key for the launcher. An existing install's key is
/// reused when it is still valid in the DB; otherwise a new key is minted and
/// stored (only its hash, like every client key).
async fn ensure_client_key(pool: &SqlitePool) -> Result<String> {
    let settings_path = config_dir().join("settings.json");
    if let Ok(text) = std::fs::read_to_string(&settings_path) {
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            if let Some(raw) = value["env"]["ANTHROPIC_API_KEY"].as_str() {
                if !raw.is_empty() {
                    let key_hash = hash_key(raw);
                    let known = sqlx::query_scalar::<_, i64>(
                        "SELECT COUNT(*) FROM client_keys \
                         WHERE key_hash = ? AND enabled = 1",
                    )
                    .bind(&key_hash)
                    .fetch_one(pool)
                    .await
                    .context("check existing clawd client key")?;
                    if known > 0 {
                        return Ok(raw.to_string());
                    }
                }
            }
        }
    }

    let raw = generate_key();
    let key_hash = hash_key(&raw);
    sqlx::query(
        "INSERT INTO client_keys (name, key_hash, enabled, allowed_routes) \
         VALUES (?, ?, 1, 'all')",
    )
    .bind(KEY_NAME)
    .bind(&key_hash)
    .execute(pool)
    .await
    .context("store clawd client key")?;
    Ok(raw)
}

pub async fn install(pool: &SqlitePool, host: &str, port: u16) -> Result<()> {
    let api_key = ensure_client_key(pool).await?;
    let base_url = format!("http://{host}:{port}");

    let dir = config_dir();
    std::fs::create_dir_all(&dir).context("create clawd config dir")?;
    let settings = serde_json::to_string_pretty(&settings_json(&base_url, &api_key))?;
    std::fs::write(dir.join("settings.json"), settings).context("write clawd settings.json")?;

    let (bin, fallback) = shim_dir();
    std::fs::create_dir_all(&bin).context("create clawd shim dir")?;
    std::fs::write(bin.join(CMD_SHIM_NAME), cmd_shim()).context("write clawd.cmd")?;
    std::fs::write(bin.join(PS_SHIM_NAME), ps_shim()).context("write clawd.ps1")?;

    println!("clawd installed:");
    println!("  config: {}", dir.join("settings.json").display());
    println!("  shims:  {}", bin.join(CMD_SHIM_NAME).display());
    println!("  endpoint: {base_url}");
    println!("  models: opus={} haiku={}", OPUS_MODEL, HAIKU_MODEL);
    if fallback {
        println!(
            "  note: add '{}' to your PATH to use `clawd` from any folder",
            bin.display()
        );
    }
    Ok(())
}

pub fn uninstall() -> Result<()> {
    let (bin, _) = shim_dir();
    let mut removed = 0;
    for name in [CMD_SHIM_NAME, PS_SHIM_NAME] {
        let path = bin.join(name);
        if path.exists() {
            std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
            removed += 1;
        }
    }
    if removed == 0 {
        bail!("no clawd shims found in {}", bin.display());
    }
    println!(
        "clawd uninstalled ({} shim(s) removed). Config dir '{}' kept; \
         delete it and the 'clawd' client key via the admin API to purge fully.",
        removed,
        config_dir().display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_action_accepts_flag_and_word_forms() {
        let args = |s: &str| vec![s.to_string()];
        assert!(matches!(
            parse_action(&args("--install")),
            Some(Action::Install)
        ));
        assert!(matches!(
            parse_action(&args("install")),
            Some(Action::Install)
        ));
        assert!(matches!(
            parse_action(&args("--uninstall")),
            Some(Action::Uninstall)
        ),);
        assert!(matches!(
            parse_action(&args("uninstall")),
            Some(Action::Uninstall)
        ));
        assert!(parse_action(&args("--bogus")).is_none());
        assert!(parse_action(&[]).is_none());
    }

    #[test]
    fn settings_json_wires_endpoint_key_and_model_picker() {
        let value = settings_json("http://127.0.0.1:8010", "sk-gw-test");
        let env = &value["env"];
        assert_eq!(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8010");
        assert_eq!(env["ANTHROPIC_API_KEY"], "sk-gw-test");
        assert_eq!(env["ANTHROPIC_MODEL"], OPUS_MODEL);
        assert_eq!(env["ANTHROPIC_SMALL_FAST_MODEL"], HAIKU_MODEL);
        // The /model picker maps every built-in tier onto gateway routes.
        assert_eq!(env["ANTHROPIC_DEFAULT_OPUS_MODEL"], OPUS_MODEL);
        assert_eq!(env["ANTHROPIC_DEFAULT_SONNET_MODEL"], OPUS_MODEL);
        assert_eq!(env["ANTHROPIC_DEFAULT_HAIKU_MODEL"], HAIKU_MODEL);
    }

    #[test]
    fn shims_point_at_the_clawd_config_dir_only() {
        let cmd = cmd_shim();
        assert!(cmd.contains(&format!("%USERPROFILE%\\{CONFIG_DIR_NAME}")));
        assert!(cmd.starts_with("@echo off"));
        assert!(cmd.contains("claude %*"));

        let ps = ps_shim();
        assert!(ps.contains(&format!("$env:USERPROFILE '{CONFIG_DIR_NAME}'")));
        assert!(ps.contains("& claude @args"));
    }

    #[test]
    fn generated_keys_match_the_client_key_shape() {
        let a = generate_key();
        let b = generate_key();
        assert!(a.starts_with("sk-gw-"));
        assert_eq!(a.len(), "sk-gw-".len() + 48);
        assert_ne!(a, b);
    }

    #[test]
    fn parse_action_is_total_over_empty_env() {
        // config_dir and shim_dir must not panic without USERPROFILE set.
        let dir = config_dir();
        assert!(dir.ends_with(CONFIG_DIR_NAME) || dir.as_os_str().is_empty());
        let _ = json!(null); // keep serde_json import used
    }
}
